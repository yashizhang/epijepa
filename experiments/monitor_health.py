"""Record intermediate optimizer evidence when a score first reaches large magnitude."""
import argparse
import errno
import time

from .common import OUT, read_json, save_json
from .health import inspect_checkpoint
from .queue import locked, refresh


def snapshot():
    with locked(OUT/"locks/manifest.lock"):
        plan=refresh()
    for row in plan.jobs.values():
        if row["official"] or row["status"]!="running": continue
        folder=OUT/"runs"/row["key"]
        if not (folder/"checkpoint.pt").exists(): continue
        hist=read_json(folder/"history.json",[])
        if not hist: continue
        last=hist[-1]
        path=folder/"optimizer-observations.json"
        prior=read_json(path,[])
        epoch=last["epoch"]
        if prior and (not prior[-1]["optimizer_finite"] or epoch < prior[-1]["epoch"]+10): continue
        score=last["normalized_score"]
        if not isinstance(score,(float,int)) or abs(score)<1e8: continue
        try:
            health=inspect_checkpoint(folder)
        except OSError as exc:
            if exc.errno != errno.ESTALE:
                raise
            # The trainer atomically replaces the checkpoint at every epoch.
            # A network filesystem can invalidate an open mapping at replacement.
            print("Checkpoint replaced during observation, retrying at the next poll:", row["key"], flush=True)
            continue
        save_json(path,prior+[health])
        if not health["optimizer_finite"]:
            print(row["key"],health,flush=True)
    return any(r["status"] in ("running","pending") for r in plan.jobs.values())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--watch",action="store_true")
    args=p.parse_args()
    while snapshot() and args.watch:
        time.sleep(55)
