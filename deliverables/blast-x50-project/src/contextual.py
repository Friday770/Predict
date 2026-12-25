"""Context-weighted ridge with two nonnegative slopes. Pure NumPy inference."""

import numpy as np


def differences(x, query):
    def context(a):
        return np.column_stack([a[:, :4], a[:, 2] * a[:, 3], a[:, 6]])

    dist = (context(query)[:, None] - context(x)[None]) ** 2
    return np.concatenate([dist, (dist[:, :, -1:] > 0).astype(float)], axis=2)


def columns(x, y):
    p, u = -np.log(x[:, 4]), np.log(x[:, 5])
    ly = np.log(y)
    return np.column_stack([p, u, ly, p * p, p * u, u * u, p * ly, u * ly])


def estimate(q, moments, query, xp=np):
    """Exact 2D nonnegative quadratic via the unconstrained and boundary solutions."""
    p, u, ly, pp, pu, uu, py, uy = [moments[..., i] for i in range(8)]
    lp, lu, ap, au, limit = [q[:, i, None] for i in range(9, 14)]
    a = pp - p * p + lp
    b = uu - u * u + lu
    c = pu - p * u
    d = py - p * ly + ap * lp
    e = uy - u * ly + au * lu
    det = a * b - c * c
    sp = (d * b - c * e) / det
    su = (e * a - c * d) / det
    # At a boundary only one of the one-variable optima is active.
    bp = (d / a).clip(0)
    bu = (e / b).clip(0)
    choose_p = d * bp >= e * bu
    inside = (sp >= 0) & (su >= 0)
    sp = xp.where(inside, sp, bp * choose_p)
    su = xp.where(inside, su, bu * (~choose_p))
    dy = sp * (-xp.log(query[:, 4]) - p) + su * (xp.log(query[:, 5]) - u)
    return xp.exp(ly + xp.minimum(limit, xp.maximum(-limit, dy)))


def forecast(x, y, n, q, query):
    query = np.asarray(query, dtype=float)
    n_query = len(query)
    w = differences(x, query).reshape(-1, 7)
    dist = (q[:, :7] @ w.T).reshape(len(q), n_query, len(x))
    logits = (
        -q[:, 7, None, None] * np.log1p(dist)
        - 0.005 * dist
        + q[:, 8, None, None] * np.log(n)
    )
    weight = np.exp(logits - logits.max(2, keepdims=True))
    weight /= weight.sum(2, keepdims=True)
    return estimate(q, weight @ columns(x, y), query)
