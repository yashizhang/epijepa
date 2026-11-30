import copy
import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from cifar import train as ref
from experiments import common
from experiments.cifar import Cifar
from experiments.common import Run, restore_rng, rng_state
from experiments.imagenette import collate_with_state, resume_worker
from experiments.metrics import cifar_probes, spectrum
from experiments.objectives import calibration, terms
from experiments.run import execute


@pytest.fixture
def tiny(monkeypatch,tmp_path):
    monkeypatch.setattr(common,"OUT",tmp_path/"first")
    monkeypatch.setitem(common.PROTOCOL["cifar"],"batch",4)
    monkeypatch.setitem(common.PROTOCOL["cifar"],"epochs",2)
    monkeypatch.setitem(common.PROTOCOL["collapse"],"fixed_examples",8)
    monkeypatch.setattr("experiments.cifar.DATA",tmp_path)
    (tmp_path/"cifar-10-python.tar.gz").touch()
    g = torch.Generator().manual_seed(9)
    source = torch.randint(256,(50000,3,8,8),generator=g,dtype=torch.uint8)
    labels = np.arange(50000)%10
    monkeypatch.setattr(ref,"load_data",lambda *args,**kwargs:(source,labels,None))
    return tmp_path


@pytest.mark.parametrize("method,weight,norm",[("align",0,"bn"),("epi",.3,"bn"),("sigreg",10,"raw")])
def test_reference_calibration_update_and_bn(tiny,method,weight,norm):
    spec = Run("cifar",method,norm,weight,0)
    spec.folder.mkdir(parents=True)
    run = Cifar(spec,"cpu")
    cfg = {"device":"cpu","width":64,"batch":4}
    net,res = ref.init(0,method,cfg)
    sig = ref.make_sigreg("cpu") if method=="sigreg" else None
    expected = ref.calibrate(net,method,res,sig,run.tx,cfg,0)
    original = copy.deepcopy(run.net.state_dict())
    cal = calibration(run)
    assert (cal["A0"],cal["S0"]) == expected
    for k,v in original.items():
        assert torch.equal(run.net.state_dict()[k],v)
    order = next(run.batches(0))
    g = torch.Generator().manual_seed(1000)
    raw = run.tx[order].float()/255
    a,b = ref.augment(raw,g),ref.augment(raw,g)
    za,zb = net(a),net(b)
    align = (za-zb).square().mean()/4/expected[0]
    if method=="epi":
        reg = -(ref.epiplexity(za,a,res)+ref.epiplexity(zb,b,res))/2/expected[1]
    elif method=="sigreg":
        reg = (sig(za)+sig(zb))/(2*expected[1])
    else:
        reg = align.new_zeros(())
    opt = torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-4)
    loss = align+weight*reg
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    z,x,ids,alignment,_ = run.training_forward(order)
    t,u,_,_ = terms(run,z,x,ids,alignment,cal)
    torch.testing.assert_close(t+u,loss,rtol=0,atol=0)
    run.update(t+u)
    for k,v in net.state_dict().items():
        torch.testing.assert_close(run.net.state_dict()[k],v,rtol=0,atol=0)


def test_probe_preprocessing_matches_reference(tiny):
    run = Cifar(Run("cifar","align","bn",0,0),"cpu")
    tx,ty = run.tx[:64],run.ty[:64]
    vx,vy = run.vx[:21],run.vy[:21]
    cfg = {"device":"cpu","probe_size":64}
    original = ref.evaluate(run.net,tx,ty,vx,vy,cfg)
    extended = cifar_probes(run.net,tx,ty,vx,vy,"cpu")
    for k,metrics in original.items():
        for key,value in metrics.items():
            assert extended[k][key] == value


def test_epoch_boundary_resume(tiny,monkeypatch):
    from experiments import run as runner
    spec = Run("cifar","cond","raw",.1,1)
    def build(s,dev):
        a = Cifar(s,dev)
        a.updates = 2
        a.probes = lambda: {}
        return a
    monkeypatch.setattr(runner,"build",build)
    execute(spec,"cpu")
    first = torch.load(spec.folder/"checkpoint.pt",weights_only=False)
    monkeypatch.setattr(common,"OUT",tiny/"resumed")
    execute(spec,"cpu",stop_epoch=1)
    execute(spec,"cpu")
    resumed = torch.load(spec.folder/"checkpoint.pt",weights_only=False)
    def same(x,y):
        if isinstance(x,torch.Tensor):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
        elif isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:
                same(x[k],y[k])
        elif isinstance(x,(list,tuple)):
            assert len(x)==len(y)
            for a,b in zip(x,y): same(a,b)
        elif isinstance(x,np.ndarray):
            np.testing.assert_array_equal(x,y)
        else:
            assert x==y
    for key in ("net","optimizer","streams","adapter","calibration","rng"):
        same(first[key],resumed[key])


class WorkerToy(Dataset):
    def __len__(self):
        return 48

    def __getitem__(self,i):
        return torch.tensor([torch.rand(()).item(),random.random(),np.random.rand()]), 0, i


def test_imagenette_persistent_worker_continuation():
    import functools
    torch.manual_seed(192)
    def loader():
        return DataLoader(WorkerToy(),batch_size=4,shuffle=True,num_workers=2,drop_last=True,
                          persistent_workers=True,collate_fn=collate_with_state)
    original=loader()
    for i,_ in enumerate(original):
        if i==3: break  # Partial calibration iterator with prefetch, as in the reference.
    states={}
    for _,_,_,worker,state in original:
        states[worker]=state
    main=rng_state(False)
    expected=[(v,ids) for v,_,ids,_,_ in original]
    restored=loader()
    restored.generator=torch.Generator().manual_seed(0)
    restored.worker_init_fn=functools.partial(resume_worker,states)
    restore_rng(main)
    observed=[(v,ids) for v,_,ids,_,_ in restored]
    for a,b in zip(expected,observed):
        assert torch.equal(a[0],b[0]) and torch.equal(a[1],b[1])


def test_variance_and_rank_flags():
    x=np.ones((8,4))
    m=spectrum(x)
    assert m["trace"]==m["effective_rank"]==m["participation_ratio"]==0 and m["collapsed"]
    full=np.eye(8)
    m0=spectrum(full)
    shrunk=spectrum(1e-4*full,m0["trace"])
    assert shrunk["collapsed"] and abs(shrunk["effective_rank"]-7)<1e-10
    assert spectrum(np.arange(8)[:,None]*x)["participation_ratio"]==pytest.approx(1)
