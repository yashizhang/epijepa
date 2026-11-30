"""Export EAI resource accounting for this study's own verified submissions."""
import csv
import datetime as dt
import io
import json
import subprocess
from collections import Counter

from .common import OUT, ROOT, atomic, save_json
from .submit import ACCOUNT


def export():
    receipts={}
    for path in (OUT/"submissions").glob("*.json"):
        receipt=json.loads(path.read_text())
        args=receipt["argv"]
        assert args.count("--account")==1 and args[args.index("--account")+1]==receipt["account"]==ACCOUNT
        if receipt.get("job"):
            receipts[receipt["job"]]=args[-2:]
    now=dt.datetime.now(dt.timezone.utc)
    rows=[]
    for offset in range(0,len(receipts),12):
        batch=list(receipts)[offset:offset+12]
        data=subprocess.check_output(["eai","job","get",*batch,"--format","json"],text=True)
        for line in data.splitlines():
            raw=json.loads(line)
            assert raw["id"] in receipts and raw["account"]==ACCOUNT
            res=raw["resources"]
            assert (res["gpu"],res["cpu"],res["mem"])==(1,16,128)
            mode,dataset=receipts[raw["id"]]
            seconds=0.
            for run in raw["runs"]:
                if not run.get("startedOn"): continue
                start=dt.datetime.fromisoformat(run["startedOn"].replace("Z","+00:00"))
                end=dt.datetime.fromisoformat(run["endedOn"].replace("Z","+00:00")) if run.get("endedOn") else now
                seconds+=(end-start).total_seconds()
            rows.append(dict(job=raw["id"],name=raw["name"],account=raw["account"],mode=mode,dataset=dataset,
                             state=raw["state"],gpu=res["gpu"],cpu=res["cpu"],mem_GB=res["mem"],
                             gpu_model=res["gpuModel"],nodes=",".join(sorted({r.get("nodeName","") for r in raw["runs"]})),
                             attempts=len(raw["runs"]),allocated_gpu_hours=seconds*res["gpu"]/3600,as_of=now.isoformat()))
    if len(rows)!=len(receipts):
        raise RuntimeError("Missing scheduling records")
    rows.sort(key=lambda r:r["name"])
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(ROOT/"evidence/eai_jobs.csv",lambda f:f.write(buf.getvalue().encode()))
    by_phase=Counter()
    for r in rows: by_phase[r["mode"]]+=r["allocated_gpu_hours"]
    save_json(ROOT/"evidence/eai_cost.json",dict(as_of=now.isoformat(),verified_jobs=len(rows),
             account=ACCOUNT,started_to_end_gpu_hours=dict(by_phase),total_gpu_hours=sum(by_phase.values())))
    print(len(rows),"verified one-GPU study jobs;",round(sum(by_phase.values()),2),"allocated GPU-hours",flush=True)


if __name__=="__main__":
    export()
