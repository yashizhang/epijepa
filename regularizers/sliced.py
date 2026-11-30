"""Held-out learning curves of independent univariate Gaussian mixtures."""
import math

import torch
import torch.nn.functional as F

from .functional_inner import finite_progress, scale_stats

FLOOR = 1e-3


def prepare(z, streams, m=64):
    d = z.shape[-1]
    directions = torch.randn((m, d), device=z.device, dtype=z.dtype, generator=streams["directions"])
    directions = directions / directions.norm(dim=-1, keepdim=True)
    means = torch.randn((m, 8), device=z.device, dtype=z.dtype, generator=streams["init"])
    params = (torch.zeros_like(means), means, torch.full_like(means, math.log(math.expm1(1 - FLOOR))))
    return directions, params


def score(views, task, fit, held, lr):
    directions, initial = task
    y = (views @ directions.T).transpose(1, 2).unsqueeze(-1)

    def evaluate(params):
        logits, mu, raw = params
        sd = F.softplus(raw) + FLOOR
        resid = (y - mu.unsqueeze(-2)) / sd.unsqueeze(-2)
        components = (logits.log_softmax(-1) - sd.log()).unsqueeze(-2) - 0.5 * resid.square()
        nll = math.log(2 * math.pi) / 2 - torch.logsumexp(components, dim=-1)
        return nll, scale_stats(sd.detach(), sd.detach() <= 1.01 * FLOOR)

    return finite_progress(initial, len(views), fit, held, evaluate, lr=lr)
