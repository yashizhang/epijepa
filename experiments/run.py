"""Run or resume one resolved benchmark arm, or execute its four-update profile."""
import argparse
import dataclasses
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .common import (METHODS, OUT, ROOT, PROTOCOL, Run, Timer, json_safe, preserve_rng, provenance,
                     read_json, restore_rng, rng_state, save_checkpoint, save_json)
from .metrics import describe, term_gradients
from .objectives import Diverged, InvalidCalibration, calibration, terms


def build(spec, device):
    if spec.dataset == "cifar":
        from .cifar import Cifar
        return Cifar(spec, device)
    from .imagenette import Imagenette
    return Imagenette(spec, device)


def measure_features(adapter, timer, initial=None):
    with timer.measure("diagnostics"), preserve_rng(timer.cuda):
        features = adapter.fixed_features()
        for location,x in features.items():
            if not np.isfinite(x).all():
                save_json(adapter.spec.folder/"nonfinite-features.json",dict(location=location,nonfinite=int((~np.isfinite(x)).sum())))
                raise Diverged(f"nonfinite unaugmented evaluation features at {location}")
        return describe(features,initial)


def progress(spec, status, **extras):
    record = dict(run=dataclasses.asdict(spec),status=status,job=os.getenv("EAI_JOB_ID"),updated=time.time(),**extras)
    save_json(spec.folder/"status.json",record)
    return record


def run_epoch(adapter, epoch, cal, timer, monitor, limit):
    spec = adapter.spec
    adapter.net.train()
    if spec.dataset == "imagenette":
        adapter.probe.train()
    values, gradients, sampled = [], {}, {}
    with timer.measure("training"):
        for i, batch in enumerate(adapter.batches(epoch)):
            with adapter.autocast():
                z,x,ids,align,probe = adapter.training_forward(batch)
                a,r,s,aux = terms(adapter,z,x,ids,align,cal)
                core = a+r
                loss = core if probe is None else core+probe
            if not bool(torch.isfinite(loss)):
                save_json(spec.folder/"nonfinite.json",dict(epoch=epoch+1,step=i,score=s,alignment=align,
                                                            loss=loss,auxiliary=aux))
                raise Diverged(f"nonfinite objective in epoch {epoch+1}, step {i}")
            if i == 0 and monitor:
                gradients = term_gradients(a,r,adapter.net)
                sampled = json_safe(aux)
                if any(isinstance(v,float) and not math.isfinite(v) for v in gradients.values()):
                    save_json(spec.folder/"nonfinite.json",dict(epoch=epoch+1,step=i,gradients=gradients,score=s,auxiliary=aux))
                    raise Diverged(f"nonfinite parameter gradient in epoch {epoch+1}, step {i}")
            adapter.update(loss)
            row = {"loss":loss,"alignment":align,"score":s,"normalized_score":s/cal["S0"],
                   "alignment_term":a,"regularization_term":r}
            if probe is not None:
                row["online_probe_loss"] = probe
            row.update(aux)
            # Accumulate each available curve over every update, retaining its shape.
            values.append({k:v.detach().to(torch.float64) for k,v in row.items()})
            if i+1 == limit:
                break
    stats = {k:torch.stack([v[k] for v in values]).mean(0) for k in values[0]}
    return json_safe(dict(epoch=epoch+1,steps=len(values),**stats,**gradients,gradient_step_auxiliary=sampled))


def execute(spec, dev, *, stop_epoch=None):
    started = time.perf_counter()
    previous_wall = 0.
    f = spec.folder
    f.mkdir(parents=True,exist_ok=True)
    status = read_json(f/"status.json",{})
    cuda = dev.startswith("cuda")
    resolved = dict(run=dataclasses.asdict(spec),dataset_recipe=spec.recipe,auxiliary=PROTOCOL["auxiliary"],
                    reference_scores=PROTOCOL["reference_scores"],collapse=PROTOCOL["collapse"],
                    selection=PROTOCOL["selection"],upstream=PROTOCOL["upstream"],lejepa=PROTOCOL["lejepa_revision"],
                    device=dev,**provenance())
    identity = ("run","dataset_recipe","auxiliary","reference_scores","collapse","code_sha256","packages","device")
    # A documented diagnostics-only transition may resume a prior training trajectory.
    predecessors=read_json(ROOT/"configs/instrumentation_revisions.json",{}).get(resolved["code_sha256"],[])
    compatible={resolved["code_sha256"],*predecessors}
    if (f/"config.json").exists():
        old = read_json(f/"config.json")
        changed = [k for k in identity if old[k] != resolved[k]]
        if changed==["code_sha256"] and old["code_sha256"] in predecessors:
            save_json(f/("instrumentation-"+resolved["code_sha256"][:12]+".json"),resolved)
            changed=[]
        if changed:
            raise ValueError(f"existing run differs in {changed}: {f}")
    else:
        save_json(f/"config.json",resolved)
    if status.get("status") in ("completed","collapsed","diverged","invalid_calibration"):
        return status
    progress(spec,"running",phase="initializing")
    adapter = build(spec,dev)
    save_json(f/"split.json",adapter.split)
    path = f/"checkpoint.pt"
    timer = Timer(dev)
    history, epoch, cal = [], 0, None
    if path.exists():
        ck = torch.load(path,map_location="cpu",weights_only=False)
        if ck["run"] != resolved["run"] or ck["code_sha256"] not in compatible:
            raise ValueError(f"checkpoint identity mismatch: {path}")
        adapter.net.load_state_dict(ck["net"])
        adapter.opt.load_state_dict(ck["optimizer"])
        adapter.load_state_dict(ck["adapter"])
        adapter.streams.load_state_dict(ck["streams"])
        restore_rng(ck["rng"])
        epoch, cal, initial, history = ck["epoch"], ck["calibration"], ck["initial"], ck["history"]
        timer.values, timer.peaks = ck["seconds"], ck["peak_bytes"]
        previous_wall = ck.get("wall_seconds",sum(timer.values.values()))
        del ck
    else:
        initial = measure_features(adapter,timer)
        save_json(f/"initial.json",initial)
        adapter.net.train()
        try:
            with timer.measure("calibration"):
                cal = calibration(adapter)
        except InvalidCalibration as exc:
            return progress(spec,"invalid_calibration",reason=str(exc),seconds=timer.values,peak_bytes=timer.peaks)
        # The unit scale on uncalibrated Imagenette controls is recorded in calibration.json.
    epochs = 1 if spec.pilot else spec.recipe["epochs"]
    updates = PROTOCOL["pilot_updates"] if spec.pilot else adapter.updates
    for e in range(epoch,epochs):
        before = timer.values.get("training",0.)
        monitor = e == 0 or (e+1) % spec.recipe["diagnostic_every"] == 0 or e+1 == epochs
        try:
            log = run_epoch(adapter,e,cal,timer,monitor,updates)
        except Diverged as exc:
            with timer.measure("failure_checkpoint_io"):
                save_checkpoint(f/"failure-state.pt",dict(run=resolved["run"],code_sha256=resolved["code_sha256"],
                    epoch=e+1,last_complete_epoch=e,reason=str(exc),diagnostics=read_json(f/"nonfinite.json"),
                    net=adapter.net.state_dict(),optimizer=adapter.opt.state_dict(),adapter=adapter.state_dict(),
                    streams=adapter.streams.state_dict(),rng=rng_state(cuda),calibration=cal))
            wall=previous_wall+time.perf_counter()-started
            return progress(spec,"diverged",reason=str(exc),last_complete_epoch=e,seconds=timer.values,
                            peak_bytes=timer.peaks,total_wall_seconds=wall,total_gpu_hours=wall/3600 if cuda else 0.)
        elapsed = timer.values["training"]-before
        log.update(training_seconds=elapsed,examples_per_second=updates*adapter.batch/elapsed)
        if spec.dataset == "imagenette" and not spec.pilot:
            with timer.measure("online_probe"):
                log["online_validation_accuracy"] = adapter.online()
        if monitor:
            features = measure_features(adapter,timer,initial)
            log["fixed"] = features
        history.append(log)
        with timer.measure("checkpoint_io"):
            save_checkpoint(path,dict(run=resolved["run"],code_sha256=resolved["code_sha256"],net=adapter.net.state_dict(),
                                      optimizer=adapter.opt.state_dict(),adapter=adapter.state_dict(),rng=rng_state(cuda),
                                      streams=adapter.streams.state_dict(),epoch=e+1,history=history,initial=initial,
                                      calibration=cal,seconds=timer.values.copy(),peak_bytes=timer.peaks.copy(),
                                      wall_seconds=previous_wall+time.perf_counter()-started))
        save_json(f/"history.json",history)
        progress(spec,"running",phase="training",epoch=e+1,epochs=epochs,seconds=timer.values,peak_bytes=timer.peaks)
        print(f"{spec.key} epoch {e+1}/{epochs} loss={log['loss']:.6g} images/s={log['examples_per_second']:.1f}",flush=True)
        if stop_epoch and e+1 == stop_epoch and e+1 < epochs:
            return read_json(f/"status.json")
    metrics = {}
    if not spec.pilot:
        with timer.measure("frozen_probe"):
            metrics = adapter.probes()
    final = history[-1]
    status = "collapsed" if final["fixed"]["raw_head"]["collapsed"] else "completed"
    timings = dict(seconds=timer.values,peak_allocated_bytes=timer.peaks,
                   total_wall_seconds=previous_wall+time.perf_counter()-started,gpu_hours={k:v/3600 if cuda else 0 for k,v in timer.values.items()})
    timings["total_gpu_hours"] = timings["total_wall_seconds"]/3600 if cuda else 0.
    result = dict(run=resolved["run"],status=status,epochs=epochs,updates=updates*epochs,metrics=metrics,
                  calibration=cal,final_fixed=final["fixed"],cost=timings,code_revision=resolved["code_revision"])
    if spec.dataset == "imagenette" and not spec.pilot:
        result.update(online_final=final["online_validation_accuracy"],online_best=max(x["online_validation_accuracy"] for x in history))
    reason={}
    if not spec.pilot:
        from .health import final_health
        health=final_health(f)
        result["optimizer_health"]=health
        if not health["optimizer_finite"]:
            status="diverged"
            result["status"]=status
            reason["reason"]=f"Nonfinite AdamW state at full schedule: {health['nonfinite_optimizer_coordinates']}. Frozen probes retained."
    save_json(f/"result.json",result)
    return progress(spec,status,epochs=epochs,updates=updates*epochs,**reason,**timings)


def official(spec, device):
    lock = read_json(OUT/"cifar-selection.json")
    if not lock or spec.key not in lock["official_runs"] or spec.dataset != "cifar" or spec.pilot or spec.only:
        raise ValueError("Official evaluation requires this run to be listed in the global validation-selection lock")
    from .plan import Plan
    from .queue import locked
    with locked(OUT/"locks/manifest.lock"):
        if Plan().build().test_lock != lock:
            raise ValueError("Current validation-only eligibility differs from the saved selection lock")
    dest = spec.folder/"official.json"
    if dest.exists():
        return
    adapter = build(spec,device)
    ck = torch.load(spec.folder/"checkpoint.pt",map_location="cpu",weights_only=False)
    if ck["run"] != dataclasses.asdict(spec) or ck["epoch"] != spec.recipe["epochs"]:
        raise ValueError("Official evaluation requires the selected full-schedule checkpoint")
    adapter.net.load_state_dict(ck["net"])
    timer = Timer(device)
    with timer.measure("official_probe"):
        metrics = adapter.probes(official=True)
    save_json(dest,dict(run=spec.key,metrics=metrics,seconds=timer.values,peak_bytes=timer.peaks))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,choices=("cifar","imagenette"))
    p.add_argument("--method",required=True,choices=METHODS)
    p.add_argument("--norm",required=True,choices=("bn","raw"))
    p.add_argument("--weight",required=True,type=float)
    p.add_argument("--seed",required=True,type=int)
    p.add_argument("--only",action="store_true")
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--official",action="store_true")
    p.add_argument("--device",default="cuda")
    args = vars(p.parse_args())
    device, test = args.pop("device"), args.pop("official")
    spec = Run(**args)
    try:
        if test:
            official(spec,device)
        else:
            execute(spec,device)
    except Diverged as exc:
        if test:
            raise
        progress(spec,"diverged",reason=str(exc))
    except Exception as exc:
        if not test:
            progress(spec,"blocked",reason=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
