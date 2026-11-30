"""Live CUDA epoch-boundary replay of the actual worker, encoder, optimizer and scheduler path."""
import gc
import hashlib
import tempfile
from pathlib import Path

import torch

from .common import OUT, Run, restore_rng, rng_state, save_json
from .imagenette import Imagenette
from .objectives import terms


def step(adapter, batch, check_detach=False):
    with adapter.autocast():
        z,x,ids,align,online=adapter.training_forward(batch)
        a,r,s,_=terms(adapter,z,x,ids,align,{"S0":1.,"inner_lr":.01})
        loss=a+r+online
    if check_detach:
        grads=torch.autograd.grad(online,tuple(adapter.net.parameters()),allow_unused=True,retain_graph=True)
        assert all(g is None for g in grads)
    adapter.update(loss)
    return dict(score=float(s.detach()),alignment=float(align.detach()),online_loss=float(online.detach()),
                lr=adapter.sched.get_last_lr(),scale=adapter.scaler.get_scale(),
                image_sha256=hashlib.sha256(batch[0].numpy().tobytes()).hexdigest(),ids=ids.tolist())


def main():
    spec=Run("imagenette","cond","raw",.05,0,pilot=True)
    adapter=Imagenette(spec,"cuda")
    # Exercise live BN calibration and the persistent iterator's partial first pass.
    # Unit S0 below is solely for this replay check and never enters a study run.
    with torch.no_grad():
        for _ in adapter.calibration_batches():
            pass
    for batch in adapter.batches(0):
        step(adapter,batch)
    adapter.online()
    with tempfile.TemporaryDirectory() as tmp:
        ck=Path(tmp)/"replay.pt"
        torch.save(dict(net=adapter.net.state_dict(),opt=adapter.opt.state_dict(),extra=adapter.state_dict(),
                        streams=adapter.streams.state_dict(),rng=rng_state(True)),ck)
        adapter.net.train()
        adapter.probe.train()
        expected=step(adapter,next(iter(adapter.batches(1))),True)
        expected_net={k:v.detach().cpu() for k,v in adapter.net.state_dict().items()}
        del adapter,batch
        gc.collect()
        torch.cuda.empty_cache()
        adapter=Imagenette(spec,"cuda")
        state=torch.load(ck,map_location="cpu",weights_only=False)
        adapter.net.load_state_dict(state["net"])
        adapter.opt.load_state_dict(state["opt"])
        adapter.load_state_dict(state["extra"])
        adapter.streams.load_state_dict(state["streams"])
        restore_rng(state["rng"])
        observed=step(adapter,next(iter(adapter.batches(1))),True)
        max_abs=max(float((v.detach().cpu().float()-expected_net[k].float()).abs().max()) for k,v in adapter.net.state_dict().items())
        same_views=all(expected[k]==observed[k] for k in ("ids","image_sha256","lr","scale"))
        loss_delta=max(abs(expected[k]-observed[k]) for k in ("score","alignment","online_loss"))
        path=OUT/"verification"/"imagenette-resume.json"
        ok=same_views and loss_delta<1e-5 and max_abs<3e-5
        save_json(path,dict(passed=ok,identical_batch_lr_scaler=same_views,max_parameter_or_buffer_difference=max_abs,
                            max_loss_difference=loss_delta,expected=expected,observed=observed,source="real CUDA replay check"))
        print("replay passed",ok,"max parameter/buffer difference",max_abs,"max loss difference",loss_delta,flush=True)
        if not ok:
            raise RuntimeError(f"Replay discrepancy: {path}")


if __name__=="__main__":
    main()
