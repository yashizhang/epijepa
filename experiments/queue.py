"""One process per GPU. File locks release on process or node termination."""
import argparse
import contextlib
import fcntl
import os
import time

from .common import OUT, Run, read_json, save_json
from .plan import Plan
from .worker import perform


@contextlib.contextmanager
def locked(path, blocking=True):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f,fcntl.LOCK_UN)


def refresh():
    plan=Plan().build()
    save_json(OUT/"manifest.json",plan.document())
    if plan.test_lock is not None:
        path=OUT/"cifar-selection.json"
        existing=read_json(path)
        if existing is not None and existing!=plan.test_lock:
            raise RuntimeError("Validation selection changed after the global test lock")
        if existing is None:
            save_json(path,plan.test_lock)
    return plan


def one(dataset):
    with contextlib.ExitStack() as held:
        with locked(OUT/"locks/manifest.lock"):
            plan=refresh()
            for row in plan.jobs.values():
                if dataset!="all" and row["run"]["dataset"]!=dataset:
                    continue
                if row["status"] not in ("pending","running") or "depends_on" in row:
                    continue
                lock_path=OUT/"locks"/(row["key"].replace("/","_")+".lock")
                if not held.enter_context(locked(lock_path,blocking=False)):
                    continue
                spec=Run(**row["run"])
                status_path=spec.folder/("official-status.json" if row["official"] else "status.json")
                save_json(status_path,dict(status="running",run=row["run"],phase="claimed",job=os.getenv("EAI_JOB_ID"),updated=time.time()))
                break
            else:
                return False
        ok=perform(spec,row["official"])
        if not ok:
            status=read_json(status_path,{})
            if status.get("status")!="blocked":
                save_json(status_path,dict(status="blocked",run=row["run"],reason="worker subprocess exited unsuccessfully; see attempt log",updated=time.time()))
        elif row["official"]:
            save_json(status_path,dict(status="completed",run=row["run"],updated=time.time()))
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",choices=["cifar","imagenette","all","manifest"])
    a=p.parse_args()
    if a.dataset=="manifest":
        with locked(OUT/"locks/manifest.lock"):
            plan=refresh()
            print(len(plan.jobs),"resolved run tasks;",len(plan.reservations),"conditional task groups")
    else:
        while one(a.dataset):
            pass
        print("No unclaimed runnable work for",a.dataset,flush=True)
