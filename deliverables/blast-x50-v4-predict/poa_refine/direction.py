"""Focal-row monotonicity for a fixed peer set. No observed outcomes from the query batch."""

import numpy as np

from .batch import operators


def directed(q, focal, peer, flat=False):
    """Exclude Pf and Xb from the graph, replace only the focal prediction.

    The clipping and all weighted averages preserve the direction of focal
    changes. Peer predictions do not see the focal row. Order must stay fixed.
    """
    assert focal.shape == peer.shape and len(focal) == len(q)
    z = q.copy()
    z[:, 0 if flat else 4 : 6] = 1.0
    a, b = [p.reshape(len(p), -1) for p in (focal, peer)]
    out = np.zeros_like(a)
    for ix, mat in operators(z):
        m = ix.shape[1]
        if m == 1:
            out[ix] = a[ix]
            continue
        w = np.broadcast_to(b[ix][:, None, :, :], (len(ix), m, m, a.shape[1])).copy()
        diag = np.arange(m)
        w[:, diag, diag] = a[ix]
        cen = np.median(w, axis=2, keepdims=True)
        v = w.clip(cen - 0.1, cen + 0.1)
        np.add.at(out, ix, np.einsum("nij,nijk->nik", mat, v))
    return out.reshape(focal.shape)
