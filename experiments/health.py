"""Inspect saved AdamW state without altering an encoder, loss, gradient or update."""
import torch

from .common import read_json, save_json


def inspect_checkpoint(folder):
    ck=torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=False,mmap=True)
    optimizer=ck["optimizer"]["state"]
    nonfinite={}
    steps=set()
    with torch.no_grad():
        for group in optimizer.values():
            steps.add(int(group["step"]))
            for name in ("exp_avg","exp_avg_sq"):
                count=int((~torch.isfinite(group[name])).sum())
                nonfinite[name]=nonfinite.get(name,0)+count
    attempted=sum(h["steps"] for h in ck["history"])
    return dict(epoch=ck["epoch"],attempted_updates=attempted,adam_steps=sorted(steps),
                skipped_updates=attempted-min(steps) if steps else attempted,
                nonfinite_optimizer_coordinates=nonfinite,optimizer_finite=not any(nonfinite.values()),
                scaler=ck["adapter"].get("scaler",{}))


def final_health(folder):
    cached=read_json(folder/"optimizer-final.json")
    if cached is not None:
        return cached
    health=inspect_checkpoint(folder)
    save_json(folder/"optimizer-final.json",health)
    return health


def reconcile_full_result(folder, status):
    if status.get("status") not in ("completed","collapsed"):
        return status
    health=final_health(folder)
    if health["optimizer_finite"]:
        return status
    reason=f"Nonfinite AdamW state at full schedule: {health['nonfinite_optimizer_coordinates']}. Frozen probes retained."
    result=read_json(folder/"result.json")
    if result is not None:
        result.update(status="diverged",optimizer_health=health)
        save_json(folder/"result.json",result)
    revised={**status,"status":"diverged","reason":reason}
    save_json(folder/"status.json",revised)
    return revised
