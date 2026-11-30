import math

import numpy as np
import torch

from epiplexity import epiplexity
from regularizers import CANDIDATES, candidate_score
from .common import PROTOCOL, json_safe, save_json


class InvalidCalibration(Exception):
    pass


class Diverged(Exception):
    pass


def raw_score(adapter, z, x, ids, lr):
    m = adapter.spec.method
    if m in CANDIDATES:
        return candidate_score(m, z, ids, adapter.streams, lr)
    if m == "epi":
        scores = [epiplexity(view.float(), image.float(), adapter.reservoir) for view, image in zip(z,x)]
        s = (scores[0]+scores[1])/2 if adapter.spec.dataset == "cifar" else torch.stack(scores).mean()
        return s, {"view_scores":torch.stack(scores).detach()}
    if m == "sigreg":
        if adapter.spec.dataset == "cifar":
            return (adapter.sig(z[0])+adapter.sig(z[1]))/2, {}
        return adapter.sig(z), {}
    return z[0].new_zeros(()), {}


def calibration(adapter):
    spec = adapter.spec
    cfg = PROTOCOL["auxiliary"]
    a, scores, diagnostics, retry_inputs = [], [], [], []
    streams0 = adapter.streams.state_dict()
    default_lr = cfg["inner_lr_order"][0]
    # Each encoder forward runs in the dataset-specific context. Candidate autograd
    # is re-enabled locally and only sees detached representations.
    with torch.no_grad():
        for z, x, ids, align in adapter.calibration_batches():
            a.append(float(align))
            if spec.method != "align":
                score, diag = raw_score(adapter, z, x, ids, default_lr)
                scores.append(float(score.detach()))
                diagnostics.append(json_safe(diag))
                if spec.method in ("slice","cond"):
                    retry_inputs.append((z,ids))
    align_mean = float(np.mean(a)) if a else None
    a0 = align_mean if spec.dataset == "cifar" else 1.
    attempted = []
    tol = cfg["scale_tolerance"]
    lrs = cfg["inner_lr_order"] if retry_inputs else [default_lr]
    for i, lr in enumerate(lrs):
        if i:
            scores, diagnostics = [], []
            adapter.streams.load_state_dict(streams0)
            for z, ids in retry_inputs:
                score, diag = candidate_score(spec.method, z, ids, adapter.streams, lr)
                scores.append(float(score.detach()))
                diagnostics.append(json_safe(diag))
        s0 = float(np.mean(scores)) if scores else 1.
        valid = all(math.isfinite(v) and v > tol for v in (a0,s0))
        attempted.append(dict(lr=lr if spec.method in ("slice","cond") else None, raw_scores=scores,
                              mean=s0 if scores else None, sample_sd=float(np.std(scores,ddof=1)) if scores else None,
                              normalized=[v/s0 for v in scores] if valid else None, diagnostics=diagnostics, valid=valid))
        record = dict(A0=a0, S0=s0, alignment=a, alignment_mean=align_mean,
                      alignment_sample_sd=float(np.std(a,ddof=1)) if a else None,
                      alignment_normalized=[v/a0 for v in a] if valid else None,
                      inner_lr=lr, score_attempts=attempted)
        save_json(spec.folder / "calibration.json", record)
        if valid:
            return record
    raise InvalidCalibration(f"Calibration failed at tolerance {tol}. See calibration.json for every attempt.")


def terms(adapter, z, x, ids, align, cal):
    spec = adapter.spec
    score, diagnostics = raw_score(adapter, z, x, ids, cal["inner_lr"])
    normalized = score / cal["S0"]
    reg = normalized if spec.method == "sigreg" else -normalized
    if spec.only:
        align_term, reg_term = align.new_zeros(()), -normalized
    elif spec.dataset == "cifar":
        align_term, reg_term = align/cal["A0"], reg*spec.weight
    else:
        align_term, reg_term = align*(1-spec.weight), reg*spec.weight
    return align_term, reg_term, score, diagnostics
