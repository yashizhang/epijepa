"""Verify exposure, split identity, calibration, artifacts and test-selection constraints."""
import collections
import hashlib
import math
import subprocess

from .common import OUT, PROTOCOL, ROOT, Run, read_json, save_json
from .plan import FINAL, SCIENTIFIC
from .queue import locked, refresh


def main():
    with locked(OUT/"locks/manifest.lock"):
        plan=refresh()
    errors,unfinished=[],[]
    counts=collections.Counter()
    splits=collections.defaultdict(set)
    goal_hash=hashlib.sha256((ROOT.parent/"GOAL.md").read_bytes()).hexdigest()
    if goal_hash!="0dced2081731c7dbd1fe5976fca189823127988a714596a3fd1148c1e550506a":
        errors.append("Original GOAL.md checksum differs")
    modified=subprocess.check_output(["git","diff","--name-only",PROTOCOL["upstream"],"--","cifar","imagenette","epiplexity.py"],cwd=ROOT,text=True)
    if modified:
        errors.append("Pinned files differ: "+modified)
    for row in plan.jobs.values():
        spec=Run(**row["run"])
        f=spec.folder
        state=row["status"]
        counts["official" if row["official"] else "training",state]+=1
        if state not in SCIENTIFIC:
            unfinished.append(dict(key=row["key"],status=state,reason=row.get("reason",row.get("depends_on"))))
            continue
        if row["official"]:
            if not plan.test_lock or spec.key not in plan.test_lock["official_runs"]:
                errors.append("Unauthorized official evaluation "+spec.key)
            if not (f/"official.json").is_file(): errors.append("Missing official result "+spec.key)
            continue
        if not (f/"calibration.json").is_file() or not (f/"initial.json").is_file():
            errors.append("Missing initial measurements "+spec.key)
        if state not in FINAL and not (f/"result.json").is_file():
            continue
        cfg=read_json(f/"config.json")
        hist=read_json(f/"history.json")
        res=read_json(f/"result.json")
        split=read_json(f/"split.json")
        if any(v is None for v in (cfg,hist,res,split)) or not (f/"checkpoint.pt").is_file():
            errors.append("Missing full-run artifacts "+spec.key)
            continue
        splits[spec.dataset].add((split["train_order_sha256"],split["validation_order_sha256"],tuple(split["diagnostic_ids"])))
        steps=spec.recipe["train"]//spec.recipe["batch"]
        epochs=spec.recipe["epochs"]
        if [h["epoch"] for h in hist]!=list(range(1,epochs+1)) or any(h["steps"]!=steps for h in hist) or res["updates"]!=steps*epochs:
            errors.append("Encoder update budget mismatch "+spec.key)
        if cfg["run"]!=row["run"] or res["run"]!=row["run"] or cfg["upstream"]!=PROTOCOL["upstream"]:
            errors.append("Run identity mismatch "+spec.key)
        if not (res["calibration"]["S0"]>PROTOCOL["auxiliary"]["scale_tolerance"] and math.isfinite(res["calibration"]["S0"])):
            errors.append("Invalid frozen denominator "+spec.key)
        for h in hist:
            if h["epoch"]==1 or h["epoch"]%spec.recipe["diagnostic_every"]==0 or h["epoch"]==epochs:
                if "fixed" not in h or not {"backbone","raw_head","loss_input"}<=h["fixed"].keys():
                    errors.append(f"Missing fixed diagnostics {spec.key} epoch {h['epoch']}")
        if state in FINAL and res["final_fixed"]["raw_head"]["collapsed"] != (state=="collapsed"):
            errors.append("Collapse flag mismatch "+spec.key)
        if spec.dataset=="imagenette" and not {"online_final","online_best"}<=res.keys():
            errors.append("Missing Imagenette online probe "+spec.key)
    for ds,keys in splits.items():
        if len(keys)!=1: errors.append("Fixed examples or data splits differ across "+ds+" arms")
    lock=read_json(OUT/"cifar-selection.json")
    for path in (OUT/"runs").glob("*/official.json"):
        if not lock or path.parent.name not in lock["official_runs"]:
            errors.append("Official file outside validation lock "+str(path))
    result=dict(goal_sha256=goal_hash,identical_upstream_files=not bool(modified),errors=errors,
                counts={f"{k[0]}/{k[1]}":v for k,v in sorted(counts.items())},
                unfinished=unfinished,contingent=plan.reservations)
    save_json(ROOT/"evidence/study-audit.json",result)
    print("Artifact errors:",len(errors),"unfinished resolved tasks:",len(unfinished),"contingent groups:",len(plan.reservations))
    if errors:
        raise RuntimeError(errors)


if __name__=="__main__":
    main()
