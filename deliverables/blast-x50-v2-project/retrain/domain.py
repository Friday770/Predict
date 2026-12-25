"""Training-only indicators of the model's applicability. No filtering of predictions."""

import numpy as np

from src.smooth import support, transition

DEFAULT_RISK = 0.075


def risk_data(x, y, inner):
    e = np.unique(x[:, 6])
    err = ((inner - y) ** 2).mean(axis=0)
    out = []
    for level in e:
        ids = x[:, 6] == level
        score = np.sqrt((err[ids].sum() + 2 * 0.05**2) / (ids.sum() + 2))
        out.append((level, ids.sum(), score))
    return np.array(out)


def flags(table, q):
    n = np.zeros(len(q), int)
    score = np.full(len(q), np.nan)
    for level, num, residual in table:
        take = q[:, 6] == level
        score[take] = residual
        n[take] = int(num)
    return n, score, (n >= 3) & (score <= DEFAULT_RISK)


def continuous(x, q, estimate):
    def in_level(v):
        raw = estimate(v)
        for level in np.intersect1d(x[:, 6], v[:, 6]):
            idx = np.flatnonzero(v[:, 6] == level)
            val = v[idx, 5]
            anchor, w = support(x[x[:, 6] == level, 5], val)
            use = (w > 0) & (val != anchor)
            if np.any(use):
                a = idx[use]
                aux = v[a].copy()
                aux[:, 5] = anchor[use]
                raw[a] += w[use] * (estimate(aux) - raw[a])
        return raw

    return transition(x[:, 6], q, in_level(q), in_level)
