"""Point estimates from physically ordered or unrestricted single-row and set models."""

import numpy as np
import xgboost as xgb

from .batch import operators
from .bounded import LIMITS, parts
from .direction import directed
from .final_model import components, project

METHODS = ["mild", "mono", "flex", "batch", "guarded"]
EXPORTS = METHODS + ["capmat"]
BATCH = ("batch", "guarded", "capmat", "caplocal")


def tree_keys(kind):
    if kind not in METHODS + LIMITS:
        raise ValueError(kind)
    return ("mono", "batch") if kind == "guarded" else (kind,)


def six(x):
    s, h, b, t, p, u, e = x.T
    return np.column_stack([s, h, b * t, p, u, e])


def estimate(trees, kind, arr, q):
    """Each q row is a distinct input. The caller assigns batches and de-duplicates."""
    m = xgb.DMatrix(six(q), nthread=1)
    pre = {}
    for part in tree_keys(kind):
        mu = trees[part].predict(m).astype(float)
        if part in LIMITS:
            offset, mult = parts(part, arr, q)
            mu = offset + mult * mu
        elif part != "mild":
            offset, mult = components(part, arr, q)
            mu = offset + mult * mu
        pre[part] = np.maximum(0.0, mu)
    if kind == "guarded":
        return directed(q, pre["mono"], pre["batch"], flat=True)
    if kind in BATCH:
        return project(pre[kind], operators(q))
    return pre[kind]
