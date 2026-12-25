"""Shape-constrained interpolation for the focal row, conditional on geometry."""

from itertools import product

import numpy as np
from scipy.optimize import isotonic_regression

from retrain.clean import SCALE

from .adapt import members
from .candidates import rounded

SLOPES = [(0.0, 0.0), (0.02, 0.05), (0.04, 0.15)]
SPEC = list(product(["typical", "mild", "mixed"], [0.0, 1.0], SLOPES))


def project_axis(a, w, axis):
    """The same positive weights are used for every line parallel to an axis."""
    z = np.moveaxis(a, axis, -1).copy()
    if z.shape[-1] > 1:
        for i in np.ndindex(z.shape[:-1]):
            z[i] = isotonic_regression(z[i], weights=w, increasing=(axis == 1)).x
    return np.moveaxis(z, -1, axis)


def project(z, wp, wu):
    h = project_axis(project_axis(z, wp, 0), wu, 1)
    v = project_axis(project_axis(z, wu, 1), wp, 0)
    result = 0.5 * (h + v)
    assert (np.diff(result, axis=0) <= 1.0e-11).all() and (
        np.diff(result, axis=1) >= -1.0e-11
    ).all()
    return result


def weights(knots, arg):
    # Monotone piecewise linear interpolation, with saturation at both ends.
    i = np.searchsorted(knots, arg)
    w = np.zeros(len(knots))
    if i in (0, len(knots)):
        w[0 if not i else -1] = 1.0
    else:
        w[i] = (arg - knots[i - 1]) / (knots[i] - knots[i - 1])
        w[i - 1] = 1 - w[i]
    return w


def surface(ar, q, specs):
    x, y, n, a, h = ar
    # Several query rows may have the same geometry, and hence share a surface.
    groups, ids = np.unique(q[:, [0, 1, 2, 3, 6]], axis=0, return_inverse=True)
    ans = np.zeros((len(q), len(specs)))
    labels = {"typical": a, "mild": h, "mixed": 0.7 * a + 0.3 * y}
    use = list(dict.fromkeys(k[0] for k in specs))
    cfg = np.vstack([rounded("flex") for _ in use])
    cfg[:, 21] = np.arange(len(use))
    per_shape = list(dict.fromkeys(k[1:] for k in specs))
    for i, g in enumerate(groups):
        take = np.flatnonzero(ids.ravel() == i)
        j = x[:, 6] == g[-1]
        if not j.any():
            continue
        xp = x[j]
        pf, ip = np.unique(xp[:, 4], return_inverse=True)
        xb, iu = np.unique(xp[:, 5], return_inverse=True)
        z = np.tile(q[take[0]], (len(pf) * len(xb), 1))
        z[:, 4] = np.repeat(pf, len(xb))
        z[:, 5] = np.tile(xb, len(pf))
        values = members(xp, n[j], np.column_stack([labels[k][j] for k in use]), z, cfg)
        grid = values.reshape(len(pf), len(xb), len(use))
        logs = np.log(grid)
        d2 = (((xp[:, :4] - g[:4]) / SCALE[:4]) ** 2).sum(1)
        Wp = np.vstack([weights(np.log(pf), u) for u in np.log(q[take, 4])])
        Wu = np.vstack([weights(np.log(xb), u) for u in np.log(q[take, 5])])
        for decay, (p, u) in per_shape:
            w = np.exp(-decay * (d2 - d2.min())).clip(min=1.0e-5)
            wp, wu = (
                np.bincount(ip.ravel(), weights=w),
                np.bincount(iu.ravel(), weights=w),
            )
            base = -p * np.log(pf[:, None]) + u * np.log(xb[None, :])
            shape = project(logs - base[:, :, None], wp, wu)
            here = np.einsum("bi,bj,ijk->bk", Wp, Wu, shape)
            pred = np.exp(
                here - p * np.log(q[take, 4, None]) + u * np.log(q[take, 5, None])
            )
            for idx, (k, dec, slope) in enumerate(specs):
                if dec == decay and (p, u) == slope:
                    ans[take, idx] = pred[:, use.index(k)]
    return ans
