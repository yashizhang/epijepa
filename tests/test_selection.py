import pytest

from experiments import common
from experiments.common import Run, save_json
from experiments.plan import CANDIDATES, Plan


def finish(row,accuracy=.7,status="completed"):
    spec=Run(**row["run"])
    save_json(spec.folder/"status.json",dict(status=status,run=row["run"]))
    if status in ("completed","collapsed"):
        save_json(spec.folder/"optimizer-final.json",{"optimizer_finite":True})
        save_json(spec.folder/"result.json",{"metrics":{"backbone":{"validation_accuracy":accuracy}}})


def test_stage_order_boundaries_failures_and_lock(tmp_path,monkeypatch):
    monkeypatch.setattr(common,"OUT",tmp_path)
    first=Plan().build()
    assert len(first.jobs)==66
    assert first.test_lock is None
    for r in first.jobs.values():
        if r["run"]["dataset"]!="cifar": continue
        c=r["run"]
        if c["method"]=="local" and c["norm"]=="raw":
            finish(r,status="diverged")
        elif c["method"]=="slice":
            finish(r,accuracy=.9 if c["weight"]==1. else .7)
        else:
            finish(r,accuracy=.9 if c["weight"]==.1 else .7)
    extended=Plan().build()
    assert extended.test_lock is None
    extra=[r for r in extended.jobs.values() if r["stage"]=="2-extension"]
    assert len(extra)==2
    for r in extra: finish(r,accuracy=.8)
    confirming=Plan().build()
    conf=[r for r in confirming.jobs.values() if r["stage"]=="2-confirm"]
    assert len(conf)==24
    for r in conf[:-1]: finish(r,accuracy=.8)
    assert Plan().build().test_lock is None
    finish(conf[-1],accuracy=.8)
    final=Plan().build()
    assert final.test_lock
    assert final.selections["cifar/raw/local"]["weight"] is None
    assert len([r for r in final.jobs.values() if r["stage"]==3])==18
    official=[r for r in final.jobs.values() if r["official"]]
    assert len(official)==30
    assert all(r["run"]["seed"] in (0,1,2) and not r["run"]["only"] for r in official)
    assert all("local" not in r["key"] or r["run"]["norm"]!="raw" for r in official)


def test_imagenette_selection_uses_frozen_and_requests_confirmation(tmp_path,monkeypatch):
    monkeypatch.setattr(common,"OUT",tmp_path)
    first=Plan().build()
    for r in first.jobs.values():
        c=r["run"]
        if c["dataset"]=="imagenette":
            score={"sigreg":.90,"epi":.86,"align":.30,"local":.40,"slice":.89,"cond":.6}[c["method"]]
            finish(r,accuracy=score+(.005 if c["weight"]==.1 else 0))
    plan=Plan().build()
    assert plan.selections["imagenette/raw/slice"]["weight"]==.1
    assert len([r for r in plan.jobs.values() if r["stage"]=="4-only"])==3
    rows=[r for r in plan.jobs.values() if r["stage"]=="4-confirm"]
    assert sorted(r["run"]["method"] for r in rows)==["epi","epi","sigreg","sigreg","slice","slice"]


def test_unavoidable_score_only_arm_is_independent_of_lambda_selection(tmp_path,monkeypatch):
    monkeypatch.setattr(common,"OUT",tmp_path)
    plan=Plan().build()
    trials=[r for r in plan.jobs.values() if r["run"]["dataset"]=="imagenette" and r["run"]["method"]=="slice"]
    for r in trials:
        spec=Run(**r["run"])
        save_json(spec.folder/"calibration.json",{"inner_lr":.01,"S0":.002,"score_attempts":[{"valid":True}]})
    plan=Plan().build()
    only=[r for r in plan.jobs.values() if r["stage"]=="4-only"]
    assert len(only)==1 and only[0]["run"]["method"]=="slice"
    assert "imagenette/raw/slice" not in plan.selections
