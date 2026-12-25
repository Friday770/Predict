"""Locally weighted regression with slope damping outside local support."""

import numpy as np

from .weighted import CENTER, distances

# Search axes: local radii, kernel geometry/power, repeat mass, ridge,
# prior magnitudes, global and trend fractions and damping.
DIM = 11


def parameters(z):
    return [
        CENTER[0] * 2 ** z[:, 0],
        CENTER[1] * 2 ** z[:, 1],
        CENTER[4] * 3 ** z[:, 2],
        CENTER[5] * 1.6 ** z[:, 3],
        (0.65 + 0.5 * z[:, 4]).clip(0, 1),
        0.02 * 4 ** z[:, 5],
        0.1 + 0.1 * z[:, 6],
        0.2 + 0.2 * z[:, 7],
        1 / 3 + 0.3 * z[:, 8],
        0.5 + 0.5 * z[:, 9],
        10 ** z[:, 10],
    ]


def members(m, query, z, damp=True):
    x, y, n = m["x"], m["y"], m["n"]
    d = distances(x, query)
    q = parameters(z)
    coef = np.column_stack(
        [
            q[0] ** -2,
            q[1] ** -2,
            np.full(len(z), CENTER[2] ** -2),
            np.full(len(z), CENTER[3] ** -2),
            q[2] ** 2,
            np.ones(len(z)),
        ]
    )
    dist = (coef @ d.reshape(-1, 6).T).reshape(len(z), len(query), len(x))
    logw = (
        -q[3][:, None, None] * np.log1p(dist)
        - CENTER[6] * dist
        + q[4][:, None, None] * np.log(n)
    )
    w = np.exp(logw - logw.max(2, keepdims=True))
    w /= w.sum(2, keepdims=True)
    xx = (x[:, 1] * x[:, 4] - (query[:, 1] * query[:, 4])[:, None]) / m["z_scale"]
    p, u = q[6][:, None], q[7][:, None]
    ly = np.log(y) + p * np.log(x[:, 4]) - u * np.log(x[:, 5])
    adj = -p * np.log(query[:, 4]) + u * np.log(query[:, 5])
    ux = (w * xx).sum(2)
    uy = (w * ly[:, None, :]).sum(2)
    var = np.maximum((w * xx**2).sum(2) - ux**2, 0) + q[5][:, None]
    cov = (w * xx * ly[:, None, :]).sum(2) - ux * uy
    corr = np.clip(-ux * cov / var, -0.45, 0.45)
    if damp:
        h = ux**2 / var * (w**2).sum(2)
        corr /= 1 + q[10][:, None] * h
    return np.exp(uy + adj) * (1 + q[9][:, None] * np.expm1(corr))


def blend(m, query, tree, z, damp=True):
    local = members(m, query, z, damp)
    w = parameters(z)[8][:, None]
    return (w * tree + (1 - w) * local).mean(0)
