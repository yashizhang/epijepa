"""Reconstruct diagnostic state for legacy first-epoch failures without an original checkpoint."""
import argparse
import dataclasses
import json
import os
import subprocess
import sys

from .common import OUT, ROOT, Run, read_json, save_json


def batch(dataset):
    for folder in sorted((OUT/"runs").glob(dataset+"-*")):
        status=read_json(folder/"status.json",{})
        failure=read_json(folder/"nonfinite.json")
        if not failure or status.get("status")!="diverged" or any((folder/k).exists() for k in
                ("checkpoint.pt","failure-state.pt","failure-replay.json")):
            continue
        spec=Run(**status["run"])
        replay_out=OUT/"failure-replays"
        env={**os.environ,"EPI_OUT":str(replay_out)}
        cmd=[sys.executable,"-u","-m","experiments.replay_failures","--run",json.dumps(dataclasses.asdict(spec)),
             "--epoch-cap",str(failure["epoch"])]
        dest=replay_out/"runs"/spec.key
        dest.mkdir(parents=True,exist_ok=True)
        with (dest/"replay.log").open("a") as log:
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Replay process failed; see {dest/'replay.log'}")
        repeated=read_json(dest/"nonfinite.json",{})
        original_cal=read_json(folder/"calibration.json")
        replay_cal=read_json(dest/"calibration.json")
        snapshot=next((dest/k for k in ("failure-state.pt","checkpoint.pt") if (dest/k).exists()),None)
        if snapshot is None:
            raise RuntimeError(f"No replay state in {dest}")
        save_json(folder/"failure-replay.json",dict(original_epoch=failure["epoch"],original_step=failure["step"],
            replay_epoch=repeated.get("epoch"),replay_step=repeated.get("step"),epoch_cap=failure["epoch"],
            reproduced_at_same_step=(failure["epoch"],failure["step"])==(repeated.get("epoch"),repeated.get("step")),
            initial_scale_difference=replay_cal["S0"]-original_cal["S0"],diagnostic_checkpoint=str(snapshot),
            provenance="Independent replay of the original seed and configuration. Primary failure records are retained."))
        print(spec.key,"diagnostic replay",repeated.get("epoch"),repeated.get("step"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",nargs="?",choices=["cifar","imagenette"])
    p.add_argument("--run")
    p.add_argument("--epoch-cap",type=int)
    a=p.parse_args()
    if a.run:
        from .run import execute
        execute(Run(**json.loads(a.run)),"cuda",stop_epoch=a.epoch_cap)
    else:
        batch(a.dataset)
