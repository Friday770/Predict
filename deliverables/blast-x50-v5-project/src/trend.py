"""Independent closed-form local trends with fixed prior and material matching."""

import numpy as np

from .weighted import CENTER, distances, log_prior


def design(x, coords):
    a, b, c, power, _ = np.asarray(coords).T
    logu = (
        np.log(x[:, 0, None]) * a
        + np.log(x[:, 1, None])
        + np.log(x[:, 4, None]) * b
        + np.log(x[:, 2, None] / 27) * c
    )
    return np.where(power == 0, logu, np.exp(logu * power))


def weights(x, v, n):
    q = CENTER
    d = distances(x, v) @ np.r_[q[:4] ** -2, q[4] ** 2, 1]
    logit = -q[5] * np.log1p(d) - q[6] * d
    mass = np.power(n, q[7])
    a = np.exp(logit - logit.max(1, keepdims=True)) * mass
    b = (x[:, 5:] == v[:, None, 5:]).all(2) * mass
    return np.stack([a, b])


def forecast(m, query, tree, coords):
    x = m["x"]
    z = design(x, coords)
    var = z.var(0).clip(min=1e-12)
    zz = design(query, coords)
    y = np.log(m["y"]) - log_prior(x, m["prior"])
    s = weights(x, query, m["n"])
    w = s / np.maximum(s.sum(2, keepdims=True), 1.0e-15)
    mu = w @ z
    ybar = w @ y[:, None]
    cov = (w @ (y[:, None] * z)) - ybar * mu
    scale = np.maximum(w @ (z * z) - mu * mu, 0) + var * np.asarray(coords)[:, 4]
    correction = (cov * (zz - mu) / scale).clip(-CENTER[9], CENTER[9])
    constant = np.exp(ybar + log_prior(query, m["prior"])[:, None])
    trend = constant * np.exp(correction)
    base = (tree[:, None] + constant[0] + trend[0]) / 3
    count = np.sum(w[1] ** 2, axis=1, keepdims=True)
    strength = np.where(count > 0, 1 / (1 + 3 * count), 0)
    return base + strength * (trend[1] - base)
