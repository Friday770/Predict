"""Small convex mixture for a pair of training targets. NumPy inference."""

import numpy as np

from retrain.components import material


def columns(p):
    raw = (p[..., 2] + p[..., 8] + p[..., 9]) / 3.0
    raw += p[..., 6] * (p[..., 10] - raw)
    return np.stack([material(p), raw, p[..., 2], p[..., 7]], axis=-1)


def coefficients(z):
    a, b, c, d = [z[..., i] for i in range(4)]
    w = np.stack(
        [(1 - b) * (1 - c) * (1 - d), b * (1 - c) * (1 - d), c * (1 - d), d], axis=-1
    )
    return np.concatenate([(1 - a[..., None]) * w, a[..., None] * w], axis=-1)
