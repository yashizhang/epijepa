import json
from types import SimpleNamespace

import pytest
import torch

from experiments import common, objectives
from experiments.common import Run
from regularizers import Streams


@pytest.mark.parametrize("recover",[True,False])
def test_invalid_scales_retry_same_inputs_and_streams(tmp_path,monkeypatch,recover):
    monkeypatch.setattr(common,"OUT",tmp_path)
    spec=Run("cifar","slice","raw",.1,0)
    state=SimpleNamespace(spec=spec,streams=Streams(0,"cpu"),passes=0)
    def batches():
        for i in range(4):
            state.passes+=1
            yield torch.full((2,4,4),float(i)),(),torch.arange(4),torch.tensor(.25)
    state.calibration_batches=batches
    draws={}
    def score(method,z,ids,streams,lr):
        val=torch.rand((),generator=streams["init"])
        draws.setdefault(lr,[]).append((float(z[0,0,0]),float(val)))
        return (val+1 if recover and lr==.003 else -val),{}
    monkeypatch.setattr(objectives,"candidate_score",score)
    if recover:
        cal=objectives.calibration(state)
        assert cal["inner_lr"]==.003 and cal["S0"]>0
    else:
        with pytest.raises(objectives.InvalidCalibration):
            objectives.calibration(state)
    assert state.passes==4
    assert all(values==draws[.01] for values in draws.values())
    record=json.loads((spec.folder/"calibration.json").read_text())
    assert record["score_attempts"][0]["mean"]<0 and record["score_attempts"][0]["normalized"] is None
    assert len(record["score_attempts"])==(2 if recover else 3)
