"""Analytic LOO for generalized least squares with an unpenalized intercept."""

import numpy as np
import torch

from common import arrays
from src.hier_gp import decode, distances, fit, kernel, predictions


def evaluator(d, device):
    x, y = arrays(d)

    def T(a):
        return torch.tensor(a, device=device, dtype=torch.float64)

    dist = [T(q) for q in distances(x, x)]
    n = T(d.n.to_numpy())
    target = T(y)
    logp = T(np.log(x[:, 4]))
    logu = T(np.log(x[:, 5]))
    ident = torch.arange(len(x), device=device)

    def apply(z, return_preds=False):
        q = decode(T(z))
        k = kernel(q, dist)
        k[:, ident, ident] += q[9][:, None] / n[None, :] ** q[10][:, None]
        inv, err = torch.linalg.inv_ex(k, check_errors=False)
        v = inv.sum(2, keepdim=True)
        proj = inv - v * v.transpose(1, 2) / v.sum(1, keepdim=True)
        f = q[11][:, None] * logp + q[12][:, None] * logu
        ly = target.log() - f
        response = torch.stack([ly, ly.exp()], dim=2)
        res = proj @ response
        loo = response - res / proj.diagonal(dim1=1, dim2=2)[:, :, None]
        w = q[13][:, None]
        pred = f.exp() * (
            (1 - w) * loo[:, :, 0].exp() + w * loo[:, :, 1].clamp_min(0.005)
        )
        pred[err != 0] = float("nan")
        if return_preds:
            return pred.cpu().numpy()
        err = pred - target
        score = torch.stack([err.square().mean(1).sqrt(), err.abs().mean(1)], dim=1)
        return score.cpu().numpy()

    return apply


def check(d, device):
    x, y = arrays(d)
    n = d.n.to_numpy()
    z = np.random.default_rng(1107).uniform(-1, 1, (7, 14))
    z[0] = 0
    actual = evaluator(d, device)(z, True)
    ref = np.zeros_like(actual)
    for i in range(len(x)):
        mask = np.arange(len(x)) != i
        model = fit(x[mask], y[mask], n[mask], z)
        ref[:, i] = predictions(model, x[i : i + 1])[:, 0]
    np.testing.assert_allclose(actual, ref, atol=1e-9, rtol=0)
    return float(np.max(np.abs(actual - ref)))


if __name__ == "__main__":
    from time import monotonic

    from common import load
    from fit import device_setup
    from nsga import optimize

    device = device_setup()
    d = load()
    print("LOO discrepancy", check(d, device))
    st = monotonic()
    sets, h, *_ = optimize(14, evaluator(d, device))
    print(h[::4], h[-1], {k: len(v) for k, v in sets.items()}, monotonic() - st)
