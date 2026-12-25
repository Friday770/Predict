"""Locally calibrated multivariate trends with explicit ridge regularization."""

import numpy as np

from retrain.power import estimate

GROUPS = {
    "one": [0],
    "elevation": [0, 1],
    "load": [0, 2],
    "geometry": [0, 3],
    "ratio": [0, 4],
    "energy": [0, 5],
    "multi": [0, 1, 2],
    "full": [0, 1, 2, 3, 4],
    "modified": [5, 1, 2],
}
PENALTIES = [0.02, 0.10, 0.50]
PRIOR = [0.0, -0.1]
SHRINK = [1.0, 3.0]


def columns(x):
    s, h, _b, t, p, _u, _e = x.T
    z = s * h * p
    return np.column_stack([z, h, p, s, t, z * h])


def grid(x, y, n, q, tree):
    a, _, s = estimate(x, y, n, q, tree)
    # Fixed univariate, nearby-only fallback, averaged over the two trend shapes.
    fallback = a[:, :2, 1].mean(1)
    eff = 3 * s / (1.0 - s)
    same = (x[None, :, 5:] == q[:, None, 5:]).all(2)
    w = same * n**0.65
    w /= w.sum(1, keepdims=True).clip(min=1e-14)
    u = columns(x)
    scale = u.std(0).clip(min=1e-6)
    u /= scale
    v = columns(q) / scale
    target = np.log(y[:, None]) - np.log(x[:, 4, None]) * PRIOR
    mu = w @ u
    mean = w @ target
    var = (w @ (u[:, :, None] * u[:, None, :]).reshape(len(x), -1)).reshape(
        len(q), u.shape[1], u.shape[1]
    ) - mu[:, :, None] * mu[:, None, :]
    cov = (w @ (u[:, :, None] * target[:, None, :]).reshape(len(x), -1)).reshape(
        len(q), u.shape[1], len(PRIOR)
    ) - mu[:, :, None] * mean[:, None, :]
    level = mean + np.log(q[:, 4, None]) * PRIOR
    d = v - mu
    output = []
    for cols in GROUPS.values():
        xx = var[:, cols][:, :, cols]
        gy = cov[:, cols]
        kernel = xx[None] + np.array(PENALTIES)[:, None, None, None] * np.eye(len(cols))
        coeff = np.linalg.solve(
            kernel, np.broadcast_to(gy, (len(PENALTIES), *gy.shape))
        )
        corr = np.einsum("qi,kqij->qkj", d[:, cols], coeff).clip(-0.45, 0.45)
        cal = np.exp(level[:, None, :] + corr)
        share = eff[:, None] / (eff[:, None] + SHRINK)
        mix = fallback[:, None, None, None] + share[:, None, None, :] * (
            cal[:, :, :, None] - fallback[:, None, None, None]
        )
        output.append(mix.reshape(len(q), -1))
    return np.column_stack(output)


def names():
    return [
        f"{group}:{pen}:{pri}:{a}"
        for group in GROUPS
        for pen in PENALTIES
        for pri in PRIOR
        for a in SHRINK
    ]


def fixed(pred):
    return pred.reshape(
        len(pred), len(GROUPS), len(PENALTIES), len(PRIOR), len(SHRINK)
    )[:, :, :, :, 1].mean((1, 2, 3))
