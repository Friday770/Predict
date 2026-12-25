"""Feature ordering and stacking for descriptive batch-based typical X50."""

import numpy as np

from retrain.components import design, material
from retrain.mix import columns

COMPONENTS = ["material", "linear", "xgb", "mean_e", "median_e", "local", "trend"]


def predict_parts(x, y, n, q, tree):
    # Constrain the raw size branch to non-negative values on small training sets.
    tree = np.maximum(tree, 0.0)
    a = design(x, y, n, q, np.column_stack([tree] * 3))
    assert np.allclose(material(a), columns(a)[:, 0])
    med = a[:, 7].copy()
    for e in np.unique(q[:, 6]):
        idx = x[:, 6] == e
        if np.any(idx):
            med[q[:, 6] == e] = np.median(y[idx])
    return np.column_stack([columns(a), med, a[:, 3], a[:, 4]])


def coefs(theta):
    # Processed share, local mean or trend, extra local regression, tree,
    # simple E-specific estimator, E median vs E mean, linear-scale branch.
    a, b, c, d, e, f, g = np.moveaxis(theta, -1, 0)
    local_only = c * (1 - d) * (1 - e)
    mm = (1 - c) * (1 - d) * (1 - e)
    w = np.stack(
        [
            mm * (1 - g),
            mm * g,
            d * (1 - e),
            e * (1 - f),
            e * f,
            local_only * (1 - b),
            local_only * b,
        ],
        -1,
    )
    return np.concatenate([(1 - a[..., None]) * w, a[..., None] * w], -1)
