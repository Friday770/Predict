"""An optional continuous transition near known modulus levels.

Only the original seven inputs and the training values of E are used. The
caller supplies its unchanged estimator. No training targets are interpolated.
"""

import numpy as np


def support(levels, query):
    """Return closest log-E anchor and its weight on a compact neighbourhood."""
    levels = np.unique(np.asarray(levels, float))
    knots = np.log(levels)
    bandwidth = np.full(len(levels), np.log1p(0.05))
    gaps = np.diff(knots) / 2.0
    bandwidth[:-1] = np.minimum(bandwidth[:-1], gaps)
    bandwidth[1:] = np.minimum(bandwidth[1:], gaps)
    points = np.log(query)
    right = np.searchsorted(knots, points).clip(max=len(levels) - 1)
    left = np.maximum(right - 1, 0)
    idx = np.where(abs(points - knots[left]) < abs(points - knots[right]), left, right)
    width = bandwidth[idx]
    # Different high-precision site readings can share a logarithm.
    u = np.divide(
        abs(points - knots[idx]), width, out=np.ones_like(points), where=width > 0
    ).clip(max=1)
    return levels[idx], (1 - u) ** 2 * (1 + 2 * u)


def transition(levels, x, original, forecast):
    anchor, weight = support(levels, x[:, 6])
    mask = (weight > 0) & (x[:, 6] != anchor)
    output = original.copy()
    if mask.any():
        aux = x[mask].copy()
        aux[:, 6] = anchor[mask]
        output[mask] += weight[mask] * (forecast(aux) - original[mask])
    return output
