"""Local estimation and matched material correction on two response scales.

Predictions require only a fitted local training support and the tree outputs.
No adaptation to a batch of queries, no feature derived from an unknown target.
"""

import numpy as np

from .weighted import CENTER, distances, log_prior


def branches(m, query, tree, rhos):
    """Two branches indexed by response scale, repeat exponent, query."""
    x = m["x"]
    q = CENTER
    coef = np.r_[q[:4] ** -2, q[4] ** 2, 1.0]
    d = distances(x, query) @ coef
    logits = -q[5] * np.log1p(d) - q[6] * d
    soft = np.exp(logits - logits.max(1, keepdims=True))
    match = ((x[:, 6] == query[:, None, 6]) & (x[:, 5] == query[:, None, 5])).astype(
        float
    )
    z = x[:, 0] * x[:, 1] * x[:, 4]
    v = query[:, 0] * query[:, 1] * query[:, 4]
    scale = max(z.std(), 1e-6)
    z /= scale
    v /= scale
    ly = np.log(m["y"]) - log_prior(x, m["prior"])
    uy = np.exp(ly)
    factor = np.exp(log_prior(query, m["prior"]))
    cols = np.column_stack([np.ones(len(x)), z, z * z, ly, ly * z, uy, uy * z])
    n = m["n"]
    freq = np.power(n[None, :], np.asarray(rhos)[:, None])
    moment = freq[:, :, None] * cols[None, :, :]

    def regression(sim):
        stats = sim @ moment
        sums = stats[:, :, 0]
        vals = stats[:, :, 1:] / np.maximum(sums, 1.0e-15)[:, :, None]
        mu, zz, l, lz, u, uz = vals.transpose(2, 0, 1)
        delta = (v - mu) / (np.maximum(zz - mu * mu, 0) + q[8])
        log_adjustment = ((lz - mu * l) * delta).clip(-q[9], q[9])
        raw_adjustment = (uz - mu * u) * delta
        raw = (u + raw_adjustment).clip(u * np.exp(-q[9]), u * np.exp(q[9]))
        const = np.stack([np.exp(l), u]) * factor
        linear = np.stack([np.exp(l + log_adjustment), raw]) * factor
        return const, linear, sums

    c, trend, _ = regression(soft)
    _, material, total = regression(match)
    den = (freq * freq) @ match.T
    eff = total**2 / np.maximum(den, 1e-15)
    base = (tree + c + trend) / 3.0
    return base + (eff / (eff + 3.0)) * (material - base)


def predict(m, v, tree, rho, blend):
    a, b = branches(m, v, tree, [rho])
    return (1 - blend) * a[0] + blend * b[0]
