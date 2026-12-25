"""Point targets capped directly around the unaltered within-condition mean."""

import numpy as np

from retrain.components import design, material

from .final_model import components

LIMITS = ["capmat", "capped", "caplocal"]


def bounded(y, a, n):
    lim = 0.03 / np.sqrt(n)
    u = y + np.clip(0.70 * (a - y), -lim, lim)
    assert np.all(abs(u - y) <= lim + 1.0e-14) and np.all(
        abs(u - a) <= abs(y - a) + 1.0e-14
    )
    return u


def response(ar):
    _x, y, n, a, _h = ar
    return bounded(y, a, n)


def parts(kind, ar, q):
    x, _y, n, a, _h = ar
    u = response(ar)
    if kind == "capped":
        return np.zeros(len(q)), np.ones(len(q))
    if kind == "caplocal":
        return components("flex", (x, u, n, a, u), q)
    if kind != "capmat":
        raise ValueError(kind)
    d = design(x, u, n, q, np.zeros((len(q), 3)))
    return material(d), (1.0 - d[:, 6]) / 3
