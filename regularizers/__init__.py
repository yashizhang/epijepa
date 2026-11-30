"""A candidate accepts view-major loss inputs, image IDs and explicit auxiliary RNG."""
import torch

from . import conditional, local, sliced

CANDIDATES = ("local", "slice", "cond")


class Streams(dict):
    def __init__(self, seed, device):
        super().__init__((key, torch.Generator(device=device).manual_seed(offset + seed))
                         for key, offset in (("init", 71000), ("directions", 73000),
                                             ("partitions", 79000), ("split", 83000)))

    def state_dict(self):
        return {k: g.get_state() for k, g in self.items()}

    def load_state_dict(self, states):
        for k, value in states.items():
            self[k].set_state(value.cpu())


def split_ids(ids, generator):
    # Permute canonical ID order, so reordering a batch does not change image membership.
    if len(ids) < 2 or len(ids) % 2:
        raise ValueError("fit and held-out sets need equal, nonempty halves")
    order = torch.argsort(ids)
    shuffled = order[torch.randperm(len(ids), generator=generator, device=ids.device)]
    return shuffled.chunk(2)


def candidate_score(method, views, ids, streams, lr=0.01):
    device = views[0].device
    with torch.enable_grad(), torch.autocast(device.type, enabled=False):
        z = torch.stack(tuple(views))
        if z.dtype != torch.float64:
            z = z.float()
        if z.shape[-1] % 2 or z.shape[1] != len(ids):
            raise ValueError("expected even-dimensional embeddings and one ID per image")
        if method == "local":
            return local.score(z, local.prepare(z, streams["init"]))
        fit, held = split_ids(ids.to(device), streams["split"])
        if method == "slice":
            return sliced.score(z, sliced.prepare(z, streams), fit, held, lr)
        if method == "cond":
            return conditional.score(z, conditional.prepare(z, streams), fit, held, lr)
        raise ValueError(method)
