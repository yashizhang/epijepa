"""Gradient of the mean density NLL, squared and summed over all flow parameters."""
import math

import torch

from .functional_inner import linear_parameters, mlp, scale_stats


def prepare(z, gen, width=64):
    half = z.shape[-1] // 2
    return tuple(param.requires_grad_() for _ in range(4)
                 for param in linear_parameters([half, width, width, 2 * half], (), z, gen))


def flow_nll(z, params):
    a, b = z[:, ::2], z[:, 1::2]
    log_jacobian_cost = z.new_zeros(len(z))
    log_scales = []
    for i in range(4):
        shift, raw = mlp(a, params[6*i:6*(i+1)]).chunk(2, dim=-1)
        log_sd = 2 * torch.tanh(raw / 2)
        a, b = (b - shift) * torch.exp(-log_sd), a
        log_jacobian_cost = log_jacobian_cost + log_sd.sum(-1)
        log_scales.append(log_sd.detach())
    normal = (a.square().sum(-1) + b.square().sum(-1)) / 2
    nll = ((normal + log_jacobian_cost) / z.shape[-1]).mean() + math.log(2 * math.pi) / 2
    return nll, torch.stack(log_scales)


def score(views, params):
    scores, nlls, log_scales = [], [], []
    for view in views:
        loss, scales = flow_nll(view, params)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        scores.append(torch.stack([g.square().sum() for g in grads]).sum())
        nlls.append(loss.detach())
        log_scales.append(scales)
    values = torch.stack(scores)
    logs = torch.stack(log_scales)
    return values.mean(), {"view_scores": values.detach(), "initial_nll": torch.stack(nlls),
                           "scale_curve": scale_stats(logs.exp(), logs.abs() >= 1.99)[None]}
