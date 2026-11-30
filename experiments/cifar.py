import contextlib
import copy
import hashlib

import numpy as np
import torch
from torch import nn

from cifar import train as ref
from regularizers import Streams
from .common import DATA, PROTOCOL
from .metrics import cifar_probes


class Cifar:
    def __init__(self, spec, dev):
        self.spec, self.dev = spec, dev
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(spec.seed)
        self.net = ref.ResNet18(dim=64, bn=spec.norm == "bn").to(dev)
        self.reservoir = ref.Reservoir(64,4000+spec.seed).to(dev).eval()
        self.sig = ref.make_sigreg(dev) if spec.method == "sigreg" else None
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=spec.recipe["learning_rate"], weight_decay=1e-4)
        self.aug = torch.Generator(device=dev).manual_seed(1000+spec.seed)
        self.streams = Streams(spec.seed,dev)
        path = DATA / "cifar-10-python.tar.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
        images, labels, _ = ref.load_data(path, include_test=False)
        order = np.random.default_rng(746).permutation(50000)
        self.ids = torch.from_numpy(order[:45000].copy())
        self.tx, self.ty = images[self.ids], labels[order[:45000]]
        self.vx, self.vy = images[order[45000:]], labels[order[45000:]]
        self.split = dict(train_order_sha256=hashlib.sha256(order[:45000].astype("<i8").tobytes()).hexdigest(),
                          validation_order_sha256=hashlib.sha256(order[45000:].astype("<i8").tobytes()).hexdigest(),
                          diagnostic_ids=order[45000:45000+2048].tolist())
        self.batch = spec.recipe["batch"]
        self.updates = len(self.tx)//self.batch

    def autocast(self):
        return contextlib.nullcontext()

    def forward(self, idx, gen, model):
        raw = self.tx[idx].to(self.dev).float()/255
        a, b = ref.augment(raw,gen), ref.augment(raw,gen)
        za, zb = model(a), model(b)
        align = (za-zb).square().mean()/4
        return (za,zb), (a,b), self.ids[idx], align

    def calibration_batches(self):
        frozen = copy.deepcopy(self.net).requires_grad_(False).train()
        for m in frozen.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.momentum, m.track_running_stats = 0., False
        gen = torch.Generator(device=self.dev).manual_seed(2000+self.spec.seed)
        for i in range(4):
            idx = torch.randperm(len(self.tx), generator=torch.Generator().manual_seed(2900+i))[:self.batch]
            yield self.forward(idx,gen,frozen)

    def batches(self, epoch):
        order = torch.randperm(len(self.tx), generator=torch.Generator().manual_seed(self.spec.seed*10000+epoch))
        for row in order[:self.batch*self.updates].view(-1,self.batch):
            yield row

    def training_forward(self, idx):
        z, x, ids, align = self.forward(idx,self.aug,self.net)
        return z, x, ids, align, None

    def update(self, loss):
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()

    @torch.no_grad()
    def fixed_features(self):
        self.net.eval()
        values = {"backbone":[], "raw_head":[], "loss_input":[]}
        for x in self.vx[:PROTOCOL["collapse"]["fixed_examples"]].split(128):
            h = self.net.features((x.to(self.dev).float()/255-.5)/.5)
            raw = self.net.head(h)
            for k,v in zip(values,(h,raw,self.net.norm(raw))):
                values[k].append(v.cpu().numpy())
        return {k:np.concatenate(v) for k,v in values.items()}

    def probes(self, official=False):
        test = ref.load_data(DATA/"cifar-10-python.tar.gz",include_test=True)[2] if official else None
        return cifar_probes(self.net,self.tx,self.ty,self.vx,self.vy,self.dev,test)

    def state_dict(self):
        return dict(aug=self.aug.get_state(), sig=self.sig.state_dict() if self.sig is not None else None)

    def load_state_dict(self,state):
        self.aug.set_state(state["aug"].cpu())
        if self.sig is not None:
            self.sig.load_state_dict(state["sig"])
