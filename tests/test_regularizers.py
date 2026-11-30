import pytest
import torch

from regularizers import CANDIDATES, Streams, candidate_score, conditional, local, sliced, split_ids


def fixture():
    g = torch.Generator().manual_seed(31)
    return torch.randn(2, 12, 4, generator=g, dtype=torch.float64), torch.randperm(12, generator=g)


@pytest.mark.parametrize("method", CANDIDATES)
def test_directional_and_view_gradients(method):
    z, ids = fixture()
    z.requires_grad_()
    cpu_state = torch.get_rng_state()

    def calc(views):
        return candidate_score(method, views, ids, Streams(3, "cpu"))[0]

    val = calc(z)
    grad, = torch.autograd.grad(val, z)
    independent = torch.stack([calc(view[None]) for view in z]).mean()
    torch.testing.assert_close(val, independent, atol=2e-12, rtol=1e-10)
    torch.testing.assert_close(grad, torch.autograd.grad(independent, z)[0], atol=2e-12, rtol=1e-9)
    fit, held = split_ids(ids, Streams(3, "cpu")["split"])
    for subset in (fit, held):
        direction = torch.zeros_like(z)
        direction[:, subset] = torch.randn(z[:, subset].shape, dtype=z.dtype, generator=torch.Generator().manual_seed(61))
        direction /= direction.norm()
        h = 1e-4
        difference = (calc(z + h*direction) - calc(z - h*direction)) / (2*h)
        derivative = (grad * direction).sum()
        assert abs(derivative) > 1e-10
        torch.testing.assert_close(derivative, difference, atol=2e-10, rtol=3e-5)
    assert torch.equal(cpu_state, torch.get_rng_state())


@pytest.mark.parametrize("method", CANDIDATES)
def test_reset_and_checkpoint(method):
    z, ids = fixture()
    streams = Streams(3, "cpu")
    saved = streams.state_dict()
    original = candidate_score(method, z, ids, streams)[0]
    next_step = candidate_score(method, z, ids, streams)[0]
    assert float((original - next_step).detach().abs()) > 1e-9
    streams.load_state_dict(saved)
    with torch.no_grad():
        replay, diagnostics = candidate_score(method, z.detach(), ids, streams)
    torch.testing.assert_close(original, replay, rtol=0, atol=0)
    assert all(not v.requires_grad for v in diagnostics.values())


@pytest.mark.parametrize("module", [sliced, conditional])
def test_batched_tasks_preserve_inner_lr(module):
    z, ids = fixture()
    streams = Streams(4, "cpu")
    args = module.prepare(z, streams)
    fit, held = split_ids(ids, streams["split"])
    together, diag = module.score(z, args, fit, held, 0.01)
    individual = []
    for t in range(len(args[0])):
        task = tuple(a[t:t+1] for a in args[:-1]) + (tuple(p[t:t+1] for p in args[-1]),)
        individual.append(module.score(z, task, fit, held, 0.01)[0])
    torch.testing.assert_close(together, torch.stack(individual).mean(), rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(together, diag["held_curve"][:-1].mean() - diag["held_curve"][-1])


def test_conditional_one_direction_gradients_and_id_split():
    z, ids = fixture()
    z.requires_grad_()
    streams = Streams(7, "cpu")
    a, b, params = conditional.prepare(z, streams)
    task = (a[:1], b[:1], tuple(p[:1] for p in params))
    fit, held = split_ids(ids, streams["split"])
    score, _ = conditional.score(z, task, fit, held, 0.01)
    grad, = torch.autograd.grad(score, z)
    for subset in (fit, held):
        for coords in (a[0], b[0]):
            assert grad[:, subset][:, :, coords].norm() > 1e-10
    flipped = ids.flip([0])
    other, _ = split_ids(flipped, Streams(7, "cpu")["split"])
    assert torch.equal(ids[fit], flipped[other])


def test_local_parameter_count():
    for dim in (16, 64):
        z = torch.ones(2, dim)
        params = local.prepare(z, Streams(0, "cpu")["init"])
        assert sum(p.numel() for p in params) == 4 * (64*(dim//2+1) + 64*65 + dim*65)
