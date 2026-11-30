"""Maintain bounded single-GPU worker pools on the study account while the staged queue advances."""
import argparse
import subprocess
import time

from .common import DATA, OUT, read_json
from .plan import SCIENTIFIC
from .queue import locked, refresh
from .submit import ACCOUNT, submit


def alive():
    args=["eai","job","ls","--account",ACCOUNT,"--state","alive","--field","id","-n","8192"]
    return set(subprocess.check_output(args,text=True).split())


def tick(caps):
    with locked(OUT/"locks/manifest.lock"):
        plan=refresh()
    live=alive()
    records=[read_json(p) for p in (OUT/"submissions").glob("*.json")]
    made=0
    for dataset,limit in caps.items():
        pilots=[p for p in plan.pilots.values() if p["run"]["dataset"]==dataset]
        commands=[r["argv"][-2:] for r in records if r.get("job") in live]
        prior_profiles=[r for r in records if r["argv"][-2:]==["profile",dataset]]
        if any(p["status"] not in SCIENTIFIC for p in pilots):
            if not prior_profiles and (dataset!="cifar" or (DATA/"cifar-10-python.tar.gz").is_file()):
                submit("profile",dataset,ACCOUNT)
                made+=1
            continue
        # Transfer candidates start after real-data CIFAR checks at their fixed defaults.
        if dataset=="imagenette" and any(p["status"] not in SCIENTIFIC for p in plan.pilots.values() if p["run"]["dataset"]=="cifar"):
            continue
        relevant=[r for r in plan.jobs.values() if r["run"]["dataset"]==dataset and
                  r["status"] in ("running","pending") and "depends_on" not in r]
        current=commands.count(["worker",dataset])
        need=min(limit,len(relevant))-current
        for _ in range(max(0,need)):
            submit("worker",dataset,ACCOUNT)
            made+=1
    ongoing=any(r["status"] in ("running","pending") for r in plan.jobs.values())
    return ongoing or bool(made)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--account",required=True,choices=[ACCOUNT])
    p.add_argument("--cifar-workers",type=int,default=16)
    p.add_argument("--imagenette-workers",type=int,default=12)
    p.add_argument("--once",action="store_true")
    args=p.parse_args()
    with locked(OUT/"locks/supervisor.lock",blocking=False) as acquired:
        if not acquired:
            raise SystemExit("A study supervisor already holds the lock")
        while True:
            try:
                ongoing=tick({"cifar":args.cifar_workers,"imagenette":args.imagenette_workers})
            except subprocess.CalledProcessError as exc:
                print("EAI query or launch failed",str(exc),flush=True)
                if args.once: raise
                time.sleep(55)
                continue
            if not ongoing:
                from .report import report
                from .audit_results import main as audit_results
                report()
                audit_results()
                return
            if args.once:
                return
            time.sleep(55)


if __name__=="__main__":
    main()
