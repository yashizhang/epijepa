import contextlib
import dataclasses
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import tempfile
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("EPI_DATA", ROOT.parent / "data"))
OUT = Path(os.environ.get("EPI_OUT", ROOT.parent / "artifacts"))
PROTOCOL = json.loads((ROOT / "configs/protocol.json").read_text())
METHODS = ("align", "sigreg", "epi", "local", "slice", "cond")


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def json_safe(x):
    if isinstance(x, torch.Tensor):
        return json_safe(x.detach().cpu().tolist())
    if isinstance(x, np.generic):
        return json_safe(x.item())
    if isinstance(x, np.ndarray):
        return json_safe(x.tolist())
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    return x


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + "-")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def save_json(path, value):
    data = (json.dumps(json_safe(value), indent=1, allow_nan=False) + "\n").encode()
    atomic(path, lambda f: f.write(data))


def save_checkpoint(path, value):
    atomic(path, lambda f: torch.save(value, f))


def rng_state(cuda):
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if cuda else None,
                numpy=np.random.get_state(), python=random.getstate())


def restore_rng(state):
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu())
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


@contextlib.contextmanager
def preserve_rng(cuda):
    state = rng_state(cuda)
    try:
        yield
    finally:
        restore_rng(state)


@dataclasses.dataclass(frozen=True)
class Run:
    dataset: str
    method: str
    norm: str
    weight: float
    seed: int
    only: bool = False
    pilot: bool = False

    def __post_init__(self):
        if self.dataset not in ("cifar", "imagenette") or self.method not in METHODS:
            raise ValueError(self)
        if self.norm not in ("bn", "raw") or ((self.dataset == "imagenette" or self.method == "sigreg") and self.norm != "raw"):
            raise ValueError(self)
        if self.only and (self.weight != 1 or self.method not in ("local", "slice", "cond", "epi")):
            raise ValueError(self)
        if self.method == "align" and self.weight != 0:
            raise ValueError(self)

    @property
    def key(self):
        return f"{self.dataset}-{self.norm}-{self.method}-w{self.weight:g}-s{self.seed}" + ("-only" if self.only else "")

    @property
    def folder(self):
        return OUT / ("pilots" if self.pilot else "runs") / self.key

    @property
    def recipe(self):
        return PROTOCOL[self.dataset]


def revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except FileNotFoundError:
        # The PyTorch runtime image mounts our checkout but does not ship Git.
        dotgit = ROOT / ".git"
        head = (dotgit / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            if (dotgit / ref).exists():
                return (dotgit / ref).read_text().strip()
            for line in (dotgit / "packed-refs").read_text().splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0]
            raise ValueError(f"Missing Git ref {ref}")
        return head


def provenance():
    names = ("torch", "torchvision", "timm", "numpy", "scipy", "scikit-learn", "pillow", "lejepa", "matplotlib")
    sources = [ROOT / x for x in ("configs/protocol.json", "cifar/train.py", "imagenette/train.py",
                                   "imagenette/probe.py", "epiplexity.py", "experiments/common.py",
                                   "experiments/metrics.py", "experiments/cifar.py", "experiments/imagenette.py",
                                   "experiments/objectives.py", "experiments/health.py", "experiments/run.py")]
    sources.extend(sorted((ROOT / "regularizers").glob("*.py")))
    digest = hashlib.sha256()
    for path in sources:
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return dict(code_revision=revision(),
                code_sha256=digest.hexdigest(), python=platform.python_version(), packages={p:metadata.version(p) for p in names},
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), host=platform.node(),
                gpu=gpu.name if gpu else None, gpu_bytes=gpu.total_memory if gpu else 0,
                cpu=platform.machine(), job=os.getenv("EAI_JOB_ID"), account=os.getenv("EAI_ACCOUNT_ID"))


class Timer:
    def __init__(self, dev, prior=None):
        self.cuda = str(dev).startswith("cuda")
        self.values = dict(prior or {})
        self.peaks = {}

    @contextlib.contextmanager
    def measure(self, key):
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.cuda:
                torch.cuda.synchronize()
                self.peaks[key] = max(self.peaks.get(key, 0), torch.cuda.max_memory_allocated())
            self.values[key] = self.values.get(key, 0.) + time.perf_counter() - start
