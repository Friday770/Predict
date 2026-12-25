"""Additive covariance for a partially pooled Gaussian-process mean.

The training support and coefficient matrices are sufficient for NumPy-only
prediction. All units are fixed in advance so analytic leave-one-out is exact.
"""

import numpy as np

DIM = 14
NAMES = (
    "global",
    "e_intercept",
    "rock",
    "geometry",
    "trend_hp",
    "trend_pf",
    "rock_radius",
    "pf_radius",
    "geom_scale",
    "nugget",
    "frequency",
    "prior_pf",
    "prior_xb",
    "linear_fraction",
)


def decode(z):
    return (
        0.3 * 5 ** z[:, 0],
        1.0 * 4 ** z[:, 1],
        0.35 * 5 ** z[:, 2],
        0.16 * 8 ** z[:, 3],
        0.09 * 12 ** z[:, 4],
        0.05 * 8 ** z[:, 5],
        0.13 * 4 ** z[:, 6],
        0.24 * 3 ** z[:, 7],
        0.28 * 5 ** z[:, 8],
        0.105 * 6 ** z[:, 9],
        (0.65 + 0.5 * z[:, 10]).clip(0, 1),
        -0.10 + 0.10 * z[:, 11],
        0.20 + 0.20 * z[:, 12],
        (1 + z[:, 13]) / 2,
    )


def distances(x, v):
    def design(a):
        s, h, b, t, p, u, e = a.T
        geom = np.column_stack([s / 0.12, h / 1.6, b / 12, t / 0.7, t * b / 20])
        g = np.log(np.column_stack([p, u, e, h, t * b])) / np.array(
            [0.55, 0.8, 0.55, 0.65, 0.6]
        )
        return geom, g, h * p - 1.7, np.log(p / 0.5)

    a, b, c, d = design(x)
    r, s, t, u = design(v)
    return (
        1 / (1 + ((s[:, None] - b) ** 2).sum(2)),
        (v[:, None, 6] == x[:, 6]).astype(float),
        (v[:, None, 5] - x[:, 5]) ** 2,
        (v[:, None, 4] - x[:, 4]) ** 2,
        ((r[:, None] - a) ** 2).sum(2),
        t[:, None] * c,
        u[:, None] * d,
    )


def kernel(params, dist):
    q = [a[:, None, None] for a in params]
    base, site, rock, powder, geom, zz, pp = dist
    dx = rock / q[6] ** 2
    depth = dx + powder / q[7] ** 2 + geom * q[8] ** 2
    kx = 1 / (1 + dx)
    return q[0] * base + site * (
        q[1] + kx * (q[2] + q[4] * zz + q[5] * pp) + q[3] / (1 + depth)
    )


def response(x, y, params):
    logf = np.outer(params[11], np.log(x[:, 4])) + np.outer(params[12], np.log(x[:, 5]))
    r = np.log(y) - logf
    return np.stack([r, np.exp(r)], axis=2)


def restore(r, params, x):
    logf = np.outer(params[11], np.log(x[:, 4])) + np.outer(params[12], np.log(x[:, 5]))
    w = params[13][:, None]
    return np.exp(logf) * (
        (1 - w) * np.exp(r[:, :, 0]) + w * np.maximum(r[:, :, 1], 0.005)
    )


def fit(x, y, n, z):
    q = decode(z)
    k = kernel(q, distances(x, x))
    i = np.arange(len(x))
    k[:, i, i] += q[9][:, None] / n[None, :] ** q[10][:, None]
    obs = response(x, y, q)
    target = np.concatenate([obs, np.ones((len(q[0]), len(x), 1))], 2)
    sol = np.linalg.solve(k, target)
    total = sol.sum(1)
    bias = total[:, :2] / total[:, 2:3]
    alpha = sol[:, :, :2] - sol[:, :, 2:] * bias[:, None]
    return {"z": z, "x": x, "alpha": alpha, "bias": bias}


def predictions(model, v):
    q = decode(model["z"])
    k = kernel(q, distances(model["x"], v))
    return restore(k @ model["alpha"] + model["bias"][:, None], q, v)


def predict(model, v, batch_size=64):
    return np.concatenate(
        [
            predictions(model, v[i : i + batch_size]).mean(0)
            for i in range(0, len(v), batch_size)
        ]
    )
