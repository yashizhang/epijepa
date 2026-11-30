import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier

from cifar import train as ref
from .common import PROTOCOL


def spectrum(array, initial=None):
    z = np.asarray(array, dtype=np.float64)
    c = z - z.mean(axis=0)
    cov = c.T @ c / (len(z) - 1)
    eig = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.)
    trace = float(eig.sum())
    positive = eig[eig > 0]
    if trace == 0:
        rank, pr = 0., 0.
    else:
        p = positive / trace
        rank, pr = float(np.exp(-np.dot(p, np.log(p)))), float(1 / (p @ p))
    idx = np.random.default_rng(817).permutation(len(z))
    half = len(idx) // 2
    distance = np.linalg.norm(z[idx[:half]] - z[idx[half:2*half]], axis=1).mean()
    ratio = trace / initial if initial is not None and initial > 0 else (1. if initial is None and trace > 0 else None)
    cfg = PROTOCOL["collapse"]
    sd = np.sqrt(np.maximum(cov.diagonal(), 0))
    return dict(trace=trace, trace_ratio=ratio, effective_rank=rank, participation_ratio=pr,
                rank_fraction=rank/min(len(z)-1,z.shape[1]), spectrum=eig.tolist(),
                numerical_rank_relative={str(t):int((eig > t*eig[0]).sum()) for t in cfg["relative_eigenvalue_thresholds"]},
                numerical_rank_absolute={str(t):int((eig > t).sum()) for t in cfg["absolute_eigenvalue_thresholds"]},
                sd_quantiles=np.quantile(sd, [0,.1,.25,.5,.75,.9,1]).tolist(), coordinate_sd=sd.tolist(),
                mean_norm=float(np.linalg.norm(z.mean(0))), sample_norm=float(np.linalg.norm(z,axis=1).mean()),
                pairwise_distance=float(distance), collapsed=trace==0 or (ratio is not None and ratio < cfg["trace_ratio"]),
                sensitivity={str(t):trace==0 or (ratio is not None and ratio<t) for t in cfg["sensitivity"]})


def describe(features, initial=None):
    return {name:spectrum(x, initial[name]["trace"] if initial else None) for name,x in features.items()}


def parameter_norm(term, net):
    if not term.requires_grad:
        return term.new_zeros(())
    grads = torch.autograd.grad(term, tuple(net.parameters()), retain_graph=True, allow_unused=True)
    return torch.stack([g.detach().double().norm() for g in grads if g is not None]).norm()


def term_gradients(align, regularization, net):
    a = float(parameter_norm(align, net))
    r = float(parameter_norm(regularization, net))
    return dict(alignment_grad_norm=a, regularizer_grad_norm=r, regularizer_over_alignment=r/a if a else None)


def cifar_probes(net, tx, ty, vx, vy, dev, test=None):
    train = ref.extract(net, tx, dev)
    val = ref.extract(net, vx, dev)
    official = ref.extract(net, test[0], dev) if test is not None else None
    out = {}
    for i, name in enumerate(("backbone", "embedding")):
        a, b = train[i], val[i]
        mu = a.mean(0)
        scale = max(float(np.std(a - mu)), 1e-12)
        a, val_std = (a-mu)/scale, (b-mu)/scale
        ridge = RidgeClassifier(alpha=1.).fit(a, ty)
        knn = KNeighborsClassifier(20).fit(a, ty)
        out[name] = dict(validation_accuracy=float(ridge.score(val_std, vy)), effective_rank=ref.effective_rank(b),
                         knn20=float(knn.score(val_std, vy)))
        if official is not None:
            xt = (official[i]-mu)/scale
            out[name].update(test_accuracy=float(ridge.score(xt,test[1])), test_knn20=float(knn.score(xt,test[1])))
    return out


def imagenette_probes(net, train_loader, validation_loader):
    from imagenette.probe import effective_rank, features
    xt, yt = features(net, train_loader)
    xv, yv = features(net, validation_loader)
    mu, sd = xt.mean(0), xt.std(0) + 1e-6
    zt, zv = (xt-mu)/sd, (xv-mu)/sd
    probe = LogisticRegression(max_iter=2000, n_jobs=-1).fit(zt, yt)
    return {"backbone":dict(validation_accuracy=float(probe.score(zv,yv)),
                            knn20=float(KNeighborsClassifier(20).fit(zt,yt).score(zv,yv)),
                            reference_standardized_train_rank=effective_rank(zt))}
