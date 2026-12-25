"""Frozen calibration rules. Prediction is a function of training data and unlabeled queries."""

import numpy as np

from .adapt import members
from .batch import operators
from .candidates import rounded

WEIGHTS = {"mono": 0.2, "flex": 0.1, "batch": 0.1}


def local(kind, x, y, n, a, h, q):
    if kind not in WEIGHTS:
        raise ValueError(kind)
    config = rounded("mono" if kind == "mono" else "flex")
    config[21] = 0
    label = {"mono": a, "flex": h, "batch": 0.70 * a + 0.30 * y}[kind]
    return members(x, n, label[:, None], q, config[None])[:, 0]


def components(kind, arrays, q):
    v = local(kind, *arrays, q)
    exists = np.isin(q[:, 6], arrays[0][:, 6])
    w = np.where(exists, WEIGHTS[kind], 1.0)
    return (1.0 - w) * v, w


def assemble(kind, arr, q):
    from .learner import Design

    offset, w = components(kind, arr, q)
    return Design(arr[4], offset, w, tuple(operators(q)) if kind == "batch" else ())


def project(p, ops):
    if not ops:
        return p
    out = np.zeros_like(p)
    for ix, mat in ops:
        if ix.shape[1] == 1:
            out[ix] = p[ix]
            continue
        v = p[ix]
        if ix.shape[1] == 3:
            m = np.partition(v, 1, axis=1)[:, 1:2]
        else:
            m = v.mean(1, keepdims=True)
        z = (mat @ v.clip(m - 0.1, m + 0.1)[:, :, None])[:, :, 0]
        np.add.at(out, ix, z)
    return out
