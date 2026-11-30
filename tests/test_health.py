import json

import torch

from experiments.common import save_json
from experiments.health import inspect_checkpoint, reconcile_full_result
from experiments.metrics import parameter_norm


def test_finite_gradient_norm_above_fp32_squaring_range():
    net=torch.nn.Linear(2,1,bias=False)
    term=net.weight.sum()*2e19
    measured=parameter_norm(term,net)
    assert measured.isfinite() and abs(float(measured)/(2e19*2**.5)-1)<1e-6


def test_nonfinite_second_moment_retains_measured_full_run(tmp_path):
    ck=dict(optimizer={"state":{0:{"step":torch.tensor(2),"exp_avg":torch.tensor([1.]),
                                "exp_avg_sq":torch.tensor([float("inf")])}}},
            history=[{"steps":3}],adapter={"scaler":{"scale":1.}},epoch=1)
    torch.save(ck,tmp_path/"checkpoint.pt")
    state=inspect_checkpoint(tmp_path)
    assert state["skipped_updates"]==1 and state["nonfinite_optimizer_coordinates"]["exp_avg_sq"]==1
    save_json(tmp_path/"result.json",{"status":"completed","metrics":{"validation":.1}})
    final=reconcile_full_result(tmp_path,{"status":"completed"})
    assert final["status"]=="diverged"
    measured=json.loads((tmp_path/"result.json").read_text())
    assert measured["metrics"]=={"validation":.1} and not measured["optimizer_health"]["optimizer_finite"]
