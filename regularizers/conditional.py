"""Symmetric conditional Gaussian density learning on random coordinate partitions."""
import math

import torch

from .functional_inner import finite_progress, linear_parameters, mlp, scale_stats


def prepare(z, streams, partitions=4, width=64):
    d = z.shape[-1]
    perms = torch.stack([torch.randperm(d, device=z.device, generator=streams["partitions"])
                         for _ in range(partitions)])
    a, b = perms.chunk(2, -1)
    conditioning, target = torch.cat((a, b)), torch.cat((b, a))
    params = linear_parameters([d // 2, width, width, d], (2 * partitions,), z, streams["init"])
    return conditioning, target, params


def conditional_nll(inputs, targets, params):
    mu, raw = mlp(inputs, params).chunk(2, dim=-1)
    log_sd = -1 + 6 * torch.tanh(raw / 6 + math.atanh(1 / 6))
    resid = (targets - mu) * torch.exp(-log_sd)
    nll = (0.5 * resid.square() + log_sd).mean(-1) + math.log(2 * math.pi) / 2
    return nll, scale_stats(log_sd.detach().exp(), (log_sd.detach() <= -6.99) | (log_sd.detach() >= 4.99))


def score(views, task, fit, held, lr):
    conditioning, target, initial = task
    inputs = views[:, :, conditioning].transpose(1, 2)
    targets = views[:, :, target].transpose(1, 2)
    return finite_progress(initial, len(views), fit, held,
                           lambda params: conditional_nll(inputs, targets, params), lr=lr)
