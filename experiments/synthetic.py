"""Run a fixed, small FP64 failure-mode check independently of training."""
import json
from pathlib import Path

import torch

from regularizers import CANDIDATES, Streams, candidate_score


def main():
    torch.set_num_threads(2)
    g = torch.Generator().manual_seed(79)
    full = torch.randn(32, 16, dtype=torch.float64, generator=g)
    ones = torch.ones_like(full)
    cases = {"zero": 0 * ones, "constant": 2 * ones, "near_constant": 2 * ones + 1e-4 * full,
             "rank_one": full[:, :1] @ full[:1], "full_rank": full}
    direction = torch.randn(full.shape, dtype=full.dtype, generator=g)
    direction /= direction.norm()
    rows = []
    for name, source in cases.items():
        for method in CANDIDATES:
            z = source.detach().requires_grad_()
            ids = torch.arange(len(z))
            def score(x):
                return candidate_score(method, x[None], ids, Streams(0, "cpu"))[0]
            s = score(z)
            grad, = torch.autograd.grad(s, z)
            h = 1e-3
            rows.append(dict(method=method, input=name, score=s.item(), grad_norm=grad.norm().item(),
                             directional_derivative=(grad*direction).sum().item(),
                             perturbation_delta=(score(z + h*direction) - s).item(), perturbation_size=h))
    path = Path("evidence/synthetic.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
