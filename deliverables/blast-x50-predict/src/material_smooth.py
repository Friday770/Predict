"""Smooth the response only in compact neighbourhoods of observed E, Xb."""

import numpy as np

from .material import predict
from .smooth import support, transition


def blended(m, x, tree, rho, blend):
    def plain(v):
        return predict(m, v, tree(v), rho, blend)

    def in_level(v):
        est = plain(v)
        ref = m["x"]
        for e in np.intersect1d(v[:, 6], ref[:, 6]):
            idx = np.flatnonzero(v[:, 6] == e)
            rock = v[idx, 5]
            anchor, w = support(ref[ref[:, 6] == e, 5], rock)
            mask = (w > 0) & (rock != anchor)
            if mask.any():
                j = idx[mask]
                aux = v[j].copy()
                aux[:, 5] = anchor[mask]
                est[j] += w[mask] * (plain(aux) - est[j])
        return est

    return transition(m["x"][:, 6], x, in_level(x), in_level)
