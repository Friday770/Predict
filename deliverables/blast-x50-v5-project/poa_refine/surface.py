"""A monotone calibration surface per geometry. Depends on training responses only."""

import numpy as np
from scipy.optimize import isotonic_regression

from .local import SCALES, trends

BROAD = {
    "xb": 100,
    "pf": 20,
    "s": 0.02,
    "h": 0.02,
    "b": 0.02,
    "t": 0.02,
    "match": 0.4,
    "rep": 0.65,
    "power": 1.05,
    "ap": 0.1,
    "ax": 0.20,
    "trend": 0,
    "ridge": 0.02,
    "bound": 0.45,
    "linear": 0.3,
}
LOCAL = {
    "xb": 300,
    "pf": 10,
    "s": 0.5,
    "h": 0.025,
    "b": 0.08,
    "t": 0.05,
    "match": 2.0,
    "rep": 0.5,
    "power": 1.1,
    "ap": 0.05,
    "ax": 0.25,
    "trend": 0,
    "ridge": 0.015,
    "bound": 0.45,
    "linear": 0.5,
}
NARROW = {
    "xb": 500,
    "pf": 30,
    "s": 3,
    "h": 0.1,
    "b": 0.3,
    "t": 0.3,
    "match": 2.3,
    "rep": 0.65,
    "power": 1.2,
    "ap": 0.05,
    "ax": 0.3,
    "trend": 0,
    "ridge": 0.008,
    "bound": 0.5,
    "linear": 0.5,
}
GEOM = {
    "xb": 65,
    "pf": 0,
    "s": 0.04,
    "h": 0.05,
    "b": 0.05,
    "t": 0.1,
    "match": 1.6,
    "rep": 0.65,
    "power": 1.1,
    "ap": 0.02,
    "ax": 0.25,
    "trend": 5,
    "ridge": 0.2,
    "bound": 0.5,
    "linear": 0.3,
}
KERNELS = {"broad": BROAD, "local": LOCAL, "narrow": NARROW, "geom": GEOM}


def calibrator(x, n, target, q, cfg, sd):
    """Compute local linear regressions for all targets with identical weights and slope ridge."""
    geom = ((x[None, :, :4] - q[:, None, :4]) / SCALES) ** 2
    geo = geom @ np.array([cfg[k] for k in ["s", "h", "b", "t"]])
    dx = x[None, :, 5] - q[:, None, 5]
    d = geo + dx**2 * cfg["xb"] + (x[None, :, 4] - q[:, None, 4]) ** 2 * cfg["pf"]
    logits = (
        -cfg["power"] * np.log1p(d) + (dx == 0) * cfg["match"] + np.log(n) * cfg["rep"]
    )
    w = np.exp(logits - logits.max(1, keepdims=True))
    w = w / w.sum(1, keepdims=True)
    j = cfg["trend"]
    z = (trends(x)[None, :, j] - trends(q)[:, None, j]) / max(sd[j], 1.0e-5)
    avg = (w * z).sum(1, keepdims=True)
    gain = (
        (z - avg) * (-avg) / (((z - avg) ** 2 * w).sum(1, keepdims=True) + cfg["ridge"])
    )

    def a(f):
        return cfg["ap"] * np.log(f[:, 4]) - cfg["ax"] * np.log(f[:, 5])

    h = np.log(target) + a(x)[:, None]
    c = cfg["bound"]
    l = np.exp(w @ h + np.clip((w * gain) @ h, -c, c))
    centre = w @ np.exp(h)
    r = (centre + (w * gain) @ np.exp(h)).clip(centre * np.exp(-c), centre * np.exp(c))
    return (l + (r - l) * cfg["linear"]) * np.exp(-a(q))[:, None]


def pava(a, weights, axis, increasing):
    if a.shape[axis] == 1:
        return a
    d = np.moveaxis(a, axis, -1)
    flat = d.reshape(-1, d.shape[-1])
    result = flat.copy()
    for i in np.flatnonzero(
        (np.diff(flat, axis=1) * (1 if increasing else -1) < 0.0).any(1)
    ):
        result[i] = isotonic_regression(
            flat[i], weights=weights, increasing=increasing
        ).x
    return np.moveaxis(result.reshape(d.shape), -1, axis)


def knots(v, t):
    if len(v) == 1:
        return np.zeros((len(t), 2), int), np.tile([1.0, 0.0], (len(t), 1))
    idx = np.searchsorted(v, t).clip(1, len(v) - 1)
    w = np.clip((t - v[idx - 1]) / (v[idx] - v[idx - 1]), 0.0, 1.0)
    return np.column_stack([idx - 1, idx]), np.column_stack([1.0 - w, w])


def interpolate(p, u, surface, query):
    i, a = knots(np.log(p), np.log(query[:, 4]))
    j, b = knots(np.log(u), np.log(query[:, 5]))
    return np.einsum("ijkl,ij,ik->il", surface[i[:, :, None], j[:, None, :]], a, b)


def monotone(x, n, yy, q, configs, options):
    """Log-bilinear interpolation after two one-dimensional isotonic projections.

    Each option gives the geometry weighting scale and minimum elasticities.
    The knot set and the projection weights are both independent of the query Pf and Xb.
    """
    yp = np.zeros((len(q), yy.shape[1], len(configs), len(options)))
    sd = trends(x).std(0)
    info = np.unique(q[:, [0, 1, 2, 3, 6]], return_inverse=True, axis=0)[1].reshape(-1)
    for g in np.unique(info):
        at = np.flatnonzero(info == g)
        a = q[at[0]]
        take = x[:, 6] == a[6]
        if not take.any():
            continue
        z = x[take]
        p, i = np.unique(z[:, 4], return_inverse=True)
        u, j = np.unique(z[:, 5], return_inverse=True)
        grid = np.tile(a, (len(p) * len(u), 1))
        grid[:, 4] = np.repeat(p, len(u))
        grid[:, 5] = np.tile(u, len(p))
        dist = np.sum(((z[:, :4] - a[:4]) / SCALES) ** 2, 1)
        mats = np.stack(
            [calibrator(z, n[take], yy[take], grid, c, sd) for c in configs], 2
        )
        val = np.log(mats.reshape(len(p), len(u), -1))
        surfaces = []
        for gscale, ap, ax in options:
            mass = 1 / (1 + dist * gscale) ** 2
            mass = mass / mass.max() + 0.0001
            wp = np.bincount(i, weights=mass)
            wx = np.bincount(j, weights=mass)
            base = -ap * np.log(p[:, None]) + ax * np.log(u[None, :])
            f = pava(pava(val - base[:, :, None], wp, 0, False), wx, 1, True)
            surfaces.append(f)
        # Interpolate all surfaces for these same geometry inputs at once.
        s = interpolate(p, u, np.stack(surfaces, 3).reshape(len(p), len(u), -1), q[at])
        profile = np.array(options)
        back = (
            -np.log(q[at, 4, None]) * profile[:, 1]
            + np.log(q[at, 5, None]) * profile[:, 2]
        )
        yp[at] = np.exp(
            s.reshape(len(at), yy.shape[1], len(configs), len(options))
            + back[:, None, None, :]
        )
    return yp
