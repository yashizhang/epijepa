"""Submit a one-GPU profile or sweep worker using the explicitly verified EAI account."""
import argparse
import datetime
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACCOUNT = "snow.research.er"


def submit(mode,dataset,account):
    if account != ACCOUNT:
        raise ValueError("The permitted EAI compute account is snow.research.er")
    record = subprocess.check_output(["eai","account","get",account,"--fields","fullName","--no-header"],text=True).strip()
    if record != ACCOUNT:
        raise RuntimeError(f"Unexpected account lookup: {record}")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%y%m%d_%H%M%S_%f")
    name = f"epijepa_{mode}_{dataset}_{stamp}"
    args = ["eai","job","new","--account","snow.research.er","--restartable","--gpu","1","--gpu-model-filter","H100",
            "--cpu","16","--mem","128","--image","docker.io/pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime",
            "--data","snow.home.yashi_zhang:/home/toolkit:rw","--workdir",str(ROOT),"--name",name]
    command = ["--","bash",str(ROOT/"experiments/job.sh"),mode,dataset]
    if args.count("--account")!=1 or args[args.index("--account")+1] != record:
        raise ValueError("Unverified effective job account")
    preflight = subprocess.check_output(args+["--dry-run"]+command,text=True)
    receipts = ROOT.parent/"artifacts"/"submissions"
    receipts.mkdir(parents=True,exist_ok=True)
    path = receipts/(name+".json")
    audit = dict(account=record,argv=args+command,dry_run=preflight)
    path.write_text(json.dumps(audit,indent=2))
    job = subprocess.check_output(args+["--field","id"]+command,text=True).strip()
    audit.update(job=job,verification=subprocess.check_output(["eai","job","get",job,"--fields","id,account,state,resources.cpu,resources.mem,resources.gpu"],text=True))
    path.write_text(json.dumps(audit,indent=2))
    print(audit["verification"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--account",required=True,choices=[ACCOUNT])
    p.add_argument("mode",choices=["profile","worker","verify","replay"])
    p.add_argument("dataset",choices=["cifar","imagenette","all"])
    p.add_argument("--count",type=int,default=1)
    a=p.parse_args()
    if a.mode in ("profile","replay") and a.dataset=="all":
        p.error("profile one dataset per job")
    if a.mode=="verify" and a.dataset!="imagenette":
        p.error("verify uses the real Imagenette CUDA loader")
    for _ in range(a.count):
        submit(a.mode,a.dataset,a.account)
