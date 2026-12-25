"""Deterministic average over all unordered within-E triples, including the focal case."""

from itertools import combinations

import numpy as np

from retrain.clean import clip, links

KEYS = ["consensus", "consensus_plain", "consensus_cap"]


def labels(x, y, n):
    m = len(y)
    if m != len(x) or m != len(n):
        raise ValueError("Shape mismatch")
    g = links(x)
    out = np.empty((m, 2))
    multiplicity = np.empty(m, int)
    for e in np.unique(x[:, 6]):
        ix = np.flatnonzero(x[:, 6] == e)
        size = min(len(ix), 3)
        if size == 1:
            out[ix] = y[ix, None]
            multiplicity[ix] = 1
            continue
        sets = np.array(list(combinations(np.arange(len(ix)), size)), dtype=int)
        cut = ix[sets]
        z = y[cut]
        med = np.median(z, axis=1, keepdims=True)
        win = z.clip(med - 0.1, med + 0.1)
        a = g[cut[:, :, None], cut[:, None, :]] / size
        eye = np.eye(size)
        lap = a.sum(2)[:, :, None] * eye - a
        smooth = np.linalg.solve(eye + 9.0 * lap, np.stack([win, z], axis=-1))
        den = np.bincount(sets.ravel(), minlength=len(ix))
        multiplicity[ix] = den
        for col in range(2):
            out[ix, col] = (
                np.bincount(
                    sets.ravel(), weights=smooth[:, :, col].ravel(), minlength=len(ix)
                )
                / den
            )
    capped = clip(y, out[:, 0], n)
    return {
        "consensus": out[:, 0],
        "consensus_plain": out[:, 1],
        "consensus_cap": capped,
    }, multiplicity
