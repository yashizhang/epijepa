import functools
import hashlib
import pickle
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Subset, default_collate, get_worker_info

from imagenette import train as ref
from regularizers import Streams
from .common import DATA, PROTOCOL
from .metrics import imagenette_probes


class IndexedViews(ref.Views):
    def __getitem__(self, i):
        return (*super().__getitem__(i), i)


def collate_with_state(batch):
    vs, y, ids = default_collate(batch)
    state = (torch.get_rng_state().numpy().tobytes(), random.getstate(), np.random.get_state())
    return vs, y, ids, get_worker_info().id, pickle.dumps(state, protocol=5)


def resume_worker(states, worker_id):
    raw, py, np_state = pickle.loads(states[worker_id])
    torch.set_rng_state(torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()))
    random.setstate(py)
    np.random.set_state(np_state)


class Imagenette:
    def __init__(self, spec, dev):
        if not dev.startswith("cuda"):
            raise RuntimeError("The pinned Imagenette recipe requires CUDA BF16")
        self.spec, self.dev = spec, dev
        torch.manual_seed(spec.seed)
        path = DATA / "imagenette2-160"
        self.train_ds = IndexedViews(path,"train",V=4)
        self.val_ds = ref.Views(path,"val",V=1)
        if (len(self.train_ds), len(self.val_ds)) != (9469,3925):
            raise ValueError("Unexpected Imagenette split counts")
        self.batch = spec.recipe["batch"]
        self.train = DataLoader(self.train_ds,batch_size=self.batch,shuffle=True,drop_last=True,num_workers=8,
                                pin_memory=True,persistent_workers=True,collate_fn=collate_with_state)
        self.val = DataLoader(self.val_ds,batch_size=256,num_workers=4,pin_memory=True,persistent_workers=True)
        self.workers = {}
        self.updates = len(self.train)
        self.net = ref.ViTEncoder(proj_dim=16).to(dev)
        self.probe = torch.nn.Sequential(torch.nn.LayerNorm(512),torch.nn.Linear(512,10)).to(dev)
        self.sig = ref.SIGReg().to(dev)
        self.reservoir = ref.Reservoir(64,4000+spec.seed,ref.RESERVOIR_CHANNELS).to(dev).eval() if spec.method=="epi" else None
        self.opt = torch.optim.AdamW([{"params":self.net.parameters(),"lr":2e-3,"weight_decay":5e-2},
                                      {"params":self.probe.parameters(),"lr":1e-3,"weight_decay":1e-7}])
        warmup, total = len(self.train), len(self.train)*spec.recipe["epochs"]
        self.sched = SequentialLR(self.opt,[LinearLR(self.opt,start_factor=.01,total_iters=warmup),
                                  CosineAnnealingLR(self.opt,T_max=total-warmup,eta_min=1e-3)],milestones=[warmup])
        self.scaler = torch.amp.GradScaler()
        self.streams = Streams(spec.seed,dev)
        self.fixed_ids = np.random.default_rng(746).permutation(len(self.val_ds))[:PROTOCOL["collapse"]["fixed_examples"]].tolist()
        self.split = {"diagnostic_ids":self.fixed_ids, "classes":self.val_ds.ds.class_to_idx}
        for k, ds in (("train",self.train_ds),("validation",self.val_ds)):
            samples = [(str(f).removeprefix(str(path)+"/"),y) for f,y in ds.ds.samples]
            self.split[k+"_order_sha256"] = hashlib.sha256(repr(samples).encode()).hexdigest()

    def autocast(self):
        return torch.autocast("cuda",dtype=torch.bfloat16)

    def calibration_batches(self):
        if self.spec.method in ("align","sigreg"):
            return
        for i,(vs,_,ids,_,_) in enumerate(self.train):
            vs = vs.to(self.dev)
            with self.autocast():
                _, z = self.net(vs)
                align = (z.mean(0)-z).square().mean()
            yield z, vs.transpose(0,1), ids, align
            if i == 3:
                break

    def batches(self, epoch):
        return self.train

    def training_forward(self,batch):
        vs, y, ids, worker_id, rng = batch
        self.workers[worker_id] = rng
        vs, y = vs.to(self.dev,non_blocking=True), y.to(self.dev,non_blocking=True)
        emb, proj = self.net(vs)
        align = (proj.mean(0)-proj).square().mean()
        online = F.cross_entropy(self.probe(emb.detach()),y.repeat_interleave(4))
        return proj, vs.transpose(0,1), ids, align, online

    def update(self, loss):
        self.opt.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt)
        self.scaler.update()
        self.sched.step()

    @torch.inference_mode()
    def online(self):
        self.net.eval()
        self.probe.eval()
        correct = 0
        for vs,y in self.val:
            with self.autocast():
                logits = self.probe(self.net(vs.to(self.dev,non_blocking=True))[0])
                correct += (logits.argmax(1) == y.to(self.dev)).sum().item()
        return correct/len(self.val_ds)

    @torch.inference_mode()
    def fixed_features(self):
        self.net.eval()
        h, z = [], []
        loader = DataLoader(Subset(self.val_ds,self.fixed_ids),batch_size=64,num_workers=4)
        for vs,_ in loader:
            with self.autocast():
                emb, proj = self.net(vs.to(self.dev))
            h.append(emb.float().cpu().numpy())
            z.append(proj[0].float().cpu().numpy())
        raw = np.concatenate(z)
        return {"backbone":np.concatenate(h),"raw_head":raw,"loss_input":raw}

    def probes(self):
        self.net.eval()
        train = DataLoader(ref.Views(DATA/"imagenette2-160","train",V=1),batch_size=64,num_workers=4)
        val = DataLoader(self.val_ds,batch_size=64,num_workers=4)
        return imagenette_probes(self.net,train,val)

    def state_dict(self):
        return dict(probe=self.probe.state_dict(),scheduler=self.sched.state_dict(),scaler=self.scaler.state_dict(),
                    workers=self.workers)

    def load_state_dict(self,state):
        self.probe.load_state_dict(state["probe"])
        self.sched.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.workers = state["workers"]
        # The original persistent iterators consume a base seed only once. On
        # resume keep that extra iterator creation off the global CPU RNG. The
        # RandomSampler still draws its epoch seed from the usual global stream.
        self.train.generator = torch.Generator().manual_seed(0)
        self.val.generator = torch.Generator().manual_seed(0)
        self.train.worker_init_fn = functools.partial(resume_worker,self.workers.copy())
