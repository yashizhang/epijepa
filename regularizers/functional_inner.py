"""Independent functional SGD learners with a shared held-out learning-curve score."""
import math

import torch
import torch.nn.functional as F


def linear_parameters(sizes, prefix, ref, generator):
    """Fan-in-uniform weights and biases. The final weights have gain 0.1 and zero bias."""
    params = []
    for i, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
        bound = 1 / math.sqrt(n_in)
        weight = ref.new_empty((*prefix, n_in, n_out)).uniform_(-bound, bound, generator=generator)
        bias = ref.new_empty((*prefix, 1, n_out))
        if i == len(sizes) - 2:
            weight.mul_(0.1)
            bias.zero_()
        else:
            bias.uniform_(-bound, bound, generator=generator)
        params.extend((weight, bias))
    return tuple(params)


def mlp(x, params):
    w1, b1, w2, b2, w3, b3 = params
    return F.silu(F.silu(x @ w1 + b1) @ w2 + b2) @ w3 + b3


def finite_progress(initial, n_views, fit, held, evaluate, steps=4, lr=0.01):
    # Each expanded leaf has a distinct gradient entry per view and task, even
    # when its starting values share storage. All updates below are out of place.
    params = tuple(x.unsqueeze(0).expand(n_views, *x.shape).requires_grad_() for x in initial)
    fitting, scoring, scales = [], [], []
    for k in range(steps + 1):
        losses, scale_stats = evaluate(params)  # (view, task, image), per predicted coordinate
        fit_loss = losses.index_select(-1, fit).mean(-1)
        held_loss = losses.index_select(-1, held).mean(-1)
        fitting.append(fit_loss.detach())
        scoring.append(held_loss)
        scales.append(scale_stats)
        if k < steps:
            grads = torch.autograd.grad(fit_loss.sum(), params, create_graph=True)
            params = tuple(p - lr * g for p, g in zip(params, grads))
    curve = torch.stack(scoring)
    by_task = (curve[:-1] - curve[-1]).mean(0)
    diagnostics = {
        "fit_curve": torch.stack(fitting).mean((1, 2)),
        "held_curve": curve.detach().mean((1, 2)),
        "view_scores": by_task.detach().mean(-1),
        "negative_task_fraction": (by_task.detach() < 0).float().mean(),
        "scale_curve": torch.stack(scales),
    }
    return by_task.mean(), diagnostics


def scale_stats(scale, near_bound):
    """Min, max, bound-saturation fraction and nonfinite fraction across all tasks/data."""
    with torch.no_grad():
        return torch.stack((scale.amin(), scale.amax(), near_bound.float().mean(),
                            (~scale.isfinite()).float().mean()))
