"""Independently check the specified trial budget, validation decisions and saved training state."""
import dataclasses
import datetime
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .common import OUT, ROOT, Run, read_json, save_json


CANDIDATES = ("local", "slice", "cond")
CIFAR_GRID = (.01, .03, .1, .3, 1.)
IMAGENETTE_GRID = (.01, .02, .05, .1, .2)
TERMINAL = {"completed", "collapsed", "diverged", "invalid_calibration"}


def expected_trials():
    expected, official, decisions = set(), set(), {}

    def trial(dataset, method, norm, weight, seed=0, only=False):
        spec = Run(dataset, method, norm, weight, seed, only)
        expected.add(spec.key)
        return spec

    def eligible(spec):
        return read_json(spec.folder / "status.json", {}).get("status") == "completed"

    def accuracy(spec):
        return read_json(spec.folder / "result.json")["metrics"]["backbone"]["validation_accuracy"]

    def ranked(specs):
        return sorted((s for s in specs if eligible(s)), key=lambda s: (-accuracy(s), s.weight))

    for method, norm, weight in (("align", "bn", 0), ("epi", "bn", .3), ("sigreg", "raw", 10), ("align", "raw", 0)):
        for seed in range(3):
            s = trial("cifar", method, norm, weight, seed)
            if read_json(s.folder / "status.json", {}).get("status") in ("completed", "collapsed"):
                official.add(s.key)

    for norm, method in [(n, m) for n in ("bn", "raw") for m in CANDIDATES] + [("raw", "epi")]:
        primary = ranked(trial("cifar", method, norm, w) for w in CIFAR_GRID)
        if primary and primary[0].weight in (.01, 1.):
            extension = .003 if primary[0].weight == .01 else 3.
            primary = ranked([*primary, trial("cifar", method, norm, extension)])
        shortlist = primary[:2]
        triples = [[first, *[trial("cifar", method, norm, first.weight, s) for s in (1, 2)]] for first in shortlist]
        means = {g[0].weight: statistics.mean(accuracy(s) for s in g) for g in triples if all(map(eligible, g))}
        weight = min(means, key=lambda w: (-means[w], w), default=None)
        decisions[f"cifar/{norm}/{method}"] = dict(weight=weight, shortlist=[s.weight for s in shortlist], eligible_means=means)
        if weight is not None:
            official.update(s.key for group in triples if group[0].weight == weight for s in group)
        if method in CANDIDATES:
            for seed in range(3):
                trial("cifar", method, norm, 1., seed, only=True)

    image_controls = [trial("imagenette", m, "raw", w) for m, w in (("align", 0.), ("epi", .1), ("epi", .2), ("sigreg", .02))]
    references = ranked(s for s in image_controls if s.method != "align")
    competitive = []
    for method in CANDIDATES:
        screen = ranked(trial("imagenette", method, "raw", w) for w in IMAGENETTE_GRID)
        winner = screen[0] if screen else None
        decisions[f"imagenette/raw/{method}"] = dict(weight=winner.weight if winner else None)
        trial("imagenette", method, "raw", 1., only=True)
        if winner and references and accuracy(winner) >= accuracy(references[0]) - .01:
            competitive.append(winner)
    if competitive:
        for method in ("epi", "sigreg"):
            strongest = next((s for s in references if s.method == method), None)
            if strongest:
                competitive.append(strongest)
        for selected in competitive:
            for seed in (1, 2):
                trial("imagenette", selected.method, "raw", selected.weight, seed)
    return expected, official, decisions


def inspect_artifacts(spec, errors):
    folder = spec.folder
    status = read_json(folder / "status.json")["status"]

    def check(condition, message):
        if not condition:
            errors.append(f"{spec.key}: {message}")

    check(any(folder.glob("train-*.log")), "missing training attempt log")
    result = read_json(folder / "result.json")
    calibration = read_json(folder / "calibration.json", {})
    split = read_json(folder / "split.json", {})
    check(len(set(split.get("diagnostic_ids", []))) == 2048, "fixed-example identity count")
    if status == "invalid_calibration":
        attempts = calibration.get("score_attempts", [])
        check(attempts and not any(a["valid"] for a in attempts), "calibration failure evidence")
        return "invalid_calibration"
    check(calibration["A0"] > 1e-8 and calibration["S0"] > 1e-8, "invalid stored scale")
    if spec.method in (*CANDIDATES, "epi") or (spec.dataset == "cifar" and spec.method == "sigreg"):
        attempt = calibration["score_attempts"][-1]
        check(attempt["valid"] and len(attempt["raw_scores"]) == len(attempt["normalized"]) == 4, "four calibrated scores")
    history = read_json(folder / "history.json", [])
    times = [(0, read_json(folder / "initial.json", {}))] + [(h["epoch"], h["fixed"]) for h in history if "fixed" in h]
    initial = times[0][1]
    for epoch, locations in times:
        for name, dim in (("backbone", 512), ("raw_head", spec.recipe["dim"]), ("loss_input", spec.recipe["dim"])):
            metrics = locations.get(name, {})
            check(len(metrics.get("spectrum", [])) == len(metrics.get("coordinate_sd", [])) == dim, f"{name} dimension at epoch {epoch}")
            check(len(metrics.get("sd_quantiles", [])) == 7 and len(metrics.get("sensitivity", {})) == 3, f"{name} scale diagnostics at epoch {epoch}")
            check(len(metrics.get("numerical_rank_relative", {})) == 3 and len(metrics.get("numerical_rank_absolute", {})) == 2, f"{name} numerical rank at epoch {epoch}")
            eigenvalues = np.asarray(metrics.get("spectrum", []), dtype=float)
            if len(eigenvalues) != dim:
                continue
            trace = eigenvalues.sum()
            positive = eigenvalues[eigenvalues > 0]
            probabilities = positive / trace if trace else positive
            rank = np.exp(-np.sum(probabilities * np.log(probabilities))) if trace else 0.
            pr = 1. / np.sum(probabilities**2) if trace else 0.
            summary = [metrics["trace"], metrics["effective_rank"], metrics["participation_ratio"]]
            check(np.allclose([trace, rank, pr], summary, rtol=1e-10, atol=1e-30), f"{name} covariance invariants at epoch {epoch}")
            coordinate_trace = np.square(metrics["coordinate_sd"]).sum()
            check(np.isclose(coordinate_trace, trace, rtol=1e-9, atol=1e-30), f"{name} covariance trace vs coordinate variance at epoch {epoch}")
            initial_trace = initial[name]["trace"]
            ratio = trace / initial_trace if initial_trace > 0 else None
            same_ratio = metrics["trace_ratio"] is None if ratio is None else np.isclose(ratio, metrics["trace_ratio"], rtol=1e-10, atol=1e-30)
            check(same_ratio, f"{name} trace ratio at epoch {epoch}")
            flags = {str(t): bool(trace == 0 or (ratio is not None and ratio < t)) for t in (1e-5, 1e-4, 1e-3)}
            check(metrics["sensitivity"] == flags and metrics["collapsed"] == flags["0.0001"], f"{name} collapse flags at epoch {epoch}")
    if result:
        path = folder / "checkpoint.pt"
        check(result["status"] == status, "full-probe status differs from terminal state")
        health = read_json(folder / "optimizer-final.json", {})
        check(health.get("optimizer_finite") == (status != "diverged"), "terminal AdamW classification mismatch")
        steps = 175 if spec.dataset == "cifar" else 36
        check(result["updates"] == sum(h["steps"] for h in history) == steps * spec.recipe["epochs"], "full encoder update budget")
        for h in history:
            if "fixed" in h:
                check("alignment_grad_norm" in h and "regularizer_grad_norm" in h, f"missing term gradients at epoch {h['epoch']}")
            if spec.method in ("cond", "slice"):
                check(len(h["fit_curve"]) == len(h["held_curve"]) == 5, f"four-step auxiliary curves at epoch {h['epoch']}")
        outcome = "full_schedule_" + status
    else:
        check(status == "diverged" and bool(read_json(folder / "nonfinite.json")), "missing original numerical failure")
        path = folder / "failure-state.pt"
        if not path.exists():
            path = folder / "checkpoint.pt"
        if not path.exists():
            replay = read_json(folder / "failure-replay.json", {})
            check(replay.get("replay_epoch") == replay.get("original_epoch") and replay.get("initial_scale_difference") == 0,
                  "unverified failure replay")
            path = Path(replay.get("diagnostic_checkpoint", "/nonexistent"))
        outcome = "early_divergence"
    check(path.is_file(), "missing saved state")
    if path.is_file():
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        check(ck.get("run") == dataclasses.asdict(spec), "checkpoint identity")
        check({"net", "optimizer", "adapter", "streams", "rng", "calibration"} <= ck.keys(), "missing model, optimizer or stochastic state")
        check(set(ck["streams"]) == {"init", "directions", "partitions", "split"}, "checkpointed auxiliary streams")
        check(ck["calibration"] == calibration, "checkpoint calibration differs from run calibration")
        adapter_keys = {"aug", "sig"} if spec.dataset == "cifar" else {"probe", "scheduler", "scaler", "workers"}
        check(adapter_keys <= ck["adapter"].keys(), "missing dataset-specific training state")
    return outcome


def main():
    manifest = read_json(OUT / "manifest.json")
    live = [r["key"] for r in manifest["jobs"] if r["status"] not in TERMINAL]
    if live or manifest["contingent"]:
        print(f"Completion audit awaits {len(live)} nonterminal tasks and {len(manifest['contingent'])} contingent groups.")
        return
    errors = []
    expected, official, decisions = expected_trials()
    training = {r["key"]: Run(**r["run"]) for r in manifest["jobs"] if not r["official"]}
    if set(training) != expected:
        errors.append(f"Training grid differs. Missing {sorted(expected-training.keys())}, extra {sorted(training.keys()-expected)}")
    lock = read_json(OUT / "cifar-selection.json")
    actual_official = {s.parent.name for s in (OUT / "runs").glob("*/official.json")}
    if actual_official != official or set(lock["official_runs"]) != official:
        errors.append("Independent official-test eligibility differs from saved evaluations or validation lock")
    for key, decision in decisions.items():
        recorded = manifest["selections"].get(key, {})
        if any(recorded.get(k) != v for k, v in decision.items() if k != "eligible_means"):
            errors.append("Independent validation selection differs for " + key)
    last_validation = max(read_json(s.folder / "status.json")["updated"] for s in training.values()
                          if s.dataset == "cifar" and not s.only)
    attempts = list((OUT / "runs").glob("*/official-*.log"))
    first_test = min(datetime.datetime.strptime(p.stem, "official-%Y%m%dT%H%M%S.%fZ")
                     .replace(tzinfo=datetime.timezone.utc).timestamp() for p in attempts)
    if first_test < last_validation:
        errors.append("Official evaluation attempt predates completed CIFAR selection training")
    pilot_arms = {(ds, norm, m) for ds, norms in (("cifar", ("bn", "raw")), ("imagenette", ("raw",)))
                  for norm in norms for m in ("align", "epi", "sigreg", *CANDIDATES) if (norm, m) != ("bn", "sigreg")}
    measured_pilots = set()
    for f in (OUT / "pilots").glob("*/result.json"):
        result = read_json(f)
        run = result["run"]
        m = run["method"]
        measured_pilots.add((run["dataset"], run["norm"], m))
        h = read_json(f.with_name("history.json"))[-1]
        if not (result["updates"] == h["steps"] == 4 and h["training_seconds"] > 0 and
                result["cost"]["peak_allocated_bytes"]["training"] > 0 and "regularizer_grad_norm" in h and
                "effective_rank" in result["final_fixed"]["raw_head"]):
            errors.append("Incomplete four-update profile " + f.parent.name)
    if measured_pilots != pilot_arms:
        errors.append("Dataset, normalization or method coverage missing from profiles")
    results = Counter(inspect_artifacts(spec, errors) for spec in training.values())
    evidence = dict(expected_training_trials=len(expected), observed_training_trials=len(training), official_test_runs=len(official),
                    training_outcomes=dict(results), measured_four_update_profiles=len(measured_pilots),
                    last_cifar_selection_training_timestamp=last_validation, first_official_attempt_timestamp=first_test,
                    seconds_from_last_selection_training_to_first_official_attempt=first_test-last_validation,
                    independently_recomputed_selections=decisions, errors=errors)
    save_json(ROOT / "evidence/completion.json", evidence)
    print(f"Verified {len(training)} training trials and {len(official)} official evaluations. Errors: {len(errors)}.")
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
