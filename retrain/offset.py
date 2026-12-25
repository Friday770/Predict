"""Feature views and training-only log intercepts for the XGBoost TPE control."""

import numpy as np

from retrain.methods import six
from src.weighted import CENTER, distances

FAMILIES = ["paper", "extra", "same_e", "soft", "matched"]


def extra(x):
    s, h, b, t, p, _u, _e = x.T
    z = s * h * p
    return np.column_stack([x, t * b, z, z * h, t / h, s * h, (h - t) * s * p])


def kernel(x, n, v, method):
    same = x[None, :, 6] == v[:, None, 6]
    match = same & (x[None, :, 5] == v[:, None, 5])
    c = CENTER
    d = distances(x, v) @ np.r_[c[:4] ** -2, c[4] ** 2, 1.0]
    logits = -c[5] * np.log1p(d) - c[6] * d
    near = np.exp(logits - logits.max(1, keepdims=True)) * n**0.65
    near = near / near.sum(1, keepdims=True)
    if method == "same_e":
        h = same * n**0.65
        return np.divide(
            h, h.sum(1, keepdims=True), out=near, where=h.sum(1, keepdims=True) > 0
        )
    if method == "matched":
        h = match * n**0.65
        return (h + near) / (h.sum(1, keepdims=True) + 1.0)
    if method != "soft":
        raise ValueError(method)
    return near


def prior(x):
    return -0.1 * np.log(x[:, 4]) + 0.2 * np.log(x[:, 5])


def trend(x, y, n, q, method):
    if method in ("paper", "extra"):
        return None
    return prior(q) + kernel(x, n, q, method) @ (np.log(y) - prior(x))


def restore(x, offset):
    if offset is None:
        return np.maximum(x, 0.0)
    return np.exp(offset + np.clip(x, -0.8, 0.8))


def features(x, family):
    return six(x) if family == "paper" else extra(x)
