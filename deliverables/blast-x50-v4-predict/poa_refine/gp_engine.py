"""Independent ordinary kriging on CPU for validation and offline comparisons."""

import numpy as np

from .batch import forward
from .bounded import response
from .engine import six


def coordinates(x):
    return np.log(six(x)[:, :5])[:, [4, 3, 0, 1, 2]]


def independent(x, y, n, q, spec):
    """CPU reference using the ordinary-kriging Lagrange multiplier system."""
    t, v = coordinates(x), coordinates(q)
    z = np.vstack([t, v])
    e = np.array([0.2, 0.5, 0.4])
    ret = []
    for rx, rp, rg, amp, em, es, mix, s, h, u, p, ap, ax, ps, ph, pt, linear in spec:
        p0 = np.array([ax, -ap, ps, ph, pt])
        r = z @ np.array([0, p, s, h, u])
        r = r - r[: len(t)].mean()
        m = z[:, 0, None] == t[:, 0]
        d = ((z[:, None] - t) / np.r_[rx, rp, e * rg]) ** 2
        K = (
            amp / (1 + d.sum(2))
            + em * m
            + es * r[:, None] * r[: len(t)] * (1.0 - mix + mix * m)
        )
        V = np.zeros((len(t) + 1, len(t) + 1))
        V[:-1, :-1] = K[: len(t)] + np.diag(n ** (-0.65))
        V[:-1, -1] = 1.0
        V[-1, :-1] = 1.0
        diff = np.log(y) - t @ p0
        w = np.linalg.solve(V, np.r_[np.exp(diff) if linear else diff, 0.0])
        y0 = K[len(t) :] @ w[:-1] + w[-1]
        yout = y0.clip(min=0) * np.exp(v @ p0) if linear else np.exp(y0 + v @ p0)
        ret.append(yout)
    return np.column_stack(ret)


def final(ar, q, spec):
    x, _y, n, _a, _h = ar
    u = response(ar)
    out = np.full((len(q), len(spec)), np.nan)
    for e in np.unique(q[:, 6]):
        t = x[:, 6] == e
        v = q[:, 6] == e
        if t.any():
            out[v] = independent(x[t], u[t], n[t], q[v], spec)
    return out


def mix(q, pred, tree):
    val = np.where(np.isnan(pred), tree[:, None], 0.8 * pred + 0.2 * tree[:, None])
    return forward(q, val).mean(1)
