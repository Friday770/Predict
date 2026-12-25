"""Forward application of the historical target transform to predictions only."""

from itertools import combinations, islice
from math import comb

import numpy as np

from retrain.clean import links


def operators(q):
    """Return terms of the weighted clipped triple or pair average.
    A row in 'sets' contains query indices. Each coefficient already includes
    the inverse count of terms for the receiving member.
    """
    if len(q) > 100:
        # Avoid materializing every triple or all pair distances for large files.
        from retrain.clean import SCALE

        for e in np.unique(q[:, 6]):
            ind = np.flatnonzero(q[:, 6] == e)
            size = min(3, len(ind))
            div = comb(len(ind) - 1, size - 1)
            gen = combinations(ind, size)
            while chunk := list(islice(gen, 16384)):
                rows = np.array(chunk)
                dx = (q[rows[:, :, None], :6] - q[rows[:, None, :], :6]) / SCALE
                a = 1.0 / np.sqrt(1.0 + (dx * dx).sum(3)) / size
                eye = np.eye(size)
                lap = a.sum(2)[:, :, None] * eye - a
                yield rows, np.linalg.inv(eye + 9.0 * lap) / div
        return
    g = links(q)
    for size in (1, 2, 3):
        groups = [np.flatnonzero(q[:, 6] == e) for e in np.unique(q[:, 6])]
        ix = [
            t for j in groups if min(len(j), 3) == size for t in combinations(j, size)
        ]
        if not ix:
            continue
        sets = np.array(ix)
        a = g[sets[:, :, None], sets[:, None, :]] / size
        eye = np.eye(size)
        lap = a.sum(2)[:, :, None] * eye - a
        inv = np.linalg.inv(eye + 9.0 * lap)
        div = np.bincount(sets.ravel(), minlength=len(q))[sets]
        yield sets, inv / div[:, :, None]


def forward(q, p, limit=0.10):
    """This does not consult any observed response in the incoming batch."""
    p = np.asarray(p, float)
    assert p.shape[0] == len(q)
    rows = p.reshape(len(q), -1)
    out = np.zeros_like(rows)
    for indices, c in operators(q):
        y = rows[indices]
        if limit is not None:
            m = np.median(y, axis=1, keepdims=True)
            y = np.clip(y, m - limit, m + limit)
        np.add.at(out, indices, c @ y)
    return out.reshape(p.shape)
