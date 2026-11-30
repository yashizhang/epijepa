"""Per-run process isolation and durable logs on shared storage."""
import dataclasses
import datetime
import os
import subprocess
import sys

from .common import ROOT, read_json


def perform(spec, official=False):
    spec.folder.mkdir(parents=True,exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    log_path = spec.folder / (("official-" if official else "train-")+stamp+".log")
    args = [sys.executable,"-u","-m","experiments.run"]
    for k,v in dataclasses.asdict(spec).items():
        if isinstance(v,bool):
            if v:
                args.append("--"+k)
        else:
            args.extend(["--"+k,str(v)])
    if official:
        args.append("--official")
    with log_path.open("w", buffering=1) as log:
        log.write(" ".join(args)+"\n")
        result = subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    status = read_json(spec.folder/"status.json",{})
    print(f"{spec.key} exit={result.returncode} status={status.get('status')} log={log_path}",flush=True)
    return result.returncode==0
