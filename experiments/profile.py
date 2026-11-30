"""Real-data throughput and memory checks for every distinct normalization recipe."""
import sys

from .common import Run
from .run import execute


def pilot_specs(dataset):
    norms = ["bn","raw"] if dataset == "cifar" else ["raw"]
    for norm in norms:
        for method in ("align","epi","sigreg","local","slice","cond"):
            if method == "sigreg" and norm=="bn":
                continue
            if dataset=="cifar":
                weight = {"align":0.,"epi":.3,"sigreg":10.}.get(method,.1)
            else:
                weight = {"align":0.,"epi":.1,"sigreg":.02}.get(method,.05)
            yield Run(dataset, method, norm, weight, 0, pilot=True)


if __name__=="__main__":
    from .worker import perform
    errors = []
    for spec in pilot_specs(sys.argv[1]):
        if not perform(spec):
            errors.append(spec.key)
    if errors:
        raise SystemExit(f"Profile infrastructure failures: {errors}")
