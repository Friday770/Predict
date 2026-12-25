"""Shrink locally estimated power trends to reference slopes when the support is small."""

import numpy as np
from scipy.stats import qmc

from .local import pairwise

KEYS = [
    "xb",
    "pf",
    "s",
    "h",
    "b",
    "t",
    "match",
    "rep",
    "power",
    "ap",
    "ax",
    "as",
    "ah",
    "at",
    "zs",
    "zh",
    "zt",
    "zp",
    "ridge",
    "bound",
    "linear",
    "label",
    "tau",
]
FAMILIES = ["mono", "free", "log", "geo", "radius"]


def configs(order, family, seed=71509):
    u = qmc.Sobol(len(KEYS), seed=seed).random_base2(order).T
    m = np.vstack(
        [
            10 ** (1.3 + 2.4 * u[0]),
            10 ** (-0.8 + 3 * u[1]),
            10 ** (-2.5 + 4 * u[2:6]),
            3 * u[6],
            u[7],
            0.5 + 1.2 * u[8],
            0.30 * u[9],
            0.5 * u[10],
            1.5 * (u[11] - 0.5),
            0.6 * (u[12] - 0.5),
            0.5 * (u[13] - 0.5),
            0.2 + 1.5 * u[14],
            0.6 + 1.2 * u[15],
            0.5 * (u[16] - 0.5),
            0.6 + 0.8 * u[17],
            10 ** (-3.5 + 2.8 * u[18]),
            0.15 + 0.60 * u[19],
            u[20],
            np.floor(6 * u[21]),
            0.3 + 0.7 * u[22],
        ]
    )
    if family in ["mono", "geo"]:
        m[[1, 17]] = 0
        m[2:6] = 10 ** (-2 + 5 * u[2:6])
        m[14] = 3 * (u[14] - 0.5)
        m[16] = 2 * (u[16] - 0.5)
        m[11] = 2 * (u[11] - 0.5)
        m[12] = 1.4 * (u[12] - 0.25)
        m[13] = 0.8 * (u[13] - 0.5)
        m[9] = 0.16 * u[9] ** 2
    if family == "mono":
        m[[0, 6]] = 0
    elif family == "radius":
        m[11:14] = 0.0
        m[9] = 0.15 * u[9]
        m[10] = 0.1 + 0.25 * u[10]
        m[14] = 0.5 + u[14]
        m[16] = 0.2 * (u[16] - 0.5)
        m[17] = 1.0
    elif family == "log":
        m[14:18] = 0.0
    elif family not in FAMILIES:
        raise ValueError(family)
    return m.T.copy()


def inputs(x, q, n):
    f = pairwise(x, n, q)
    extra = np.log(x[None, :, :4] / q[:, None, :4])
    # T/D is the product of the B/D and T/B features.
    return np.concatenate(
        [f, extra[:, :, [0, 1]], (extra[:, :, 2] + extra[:, :, 3])[:, :, None]], axis=-1
    )


def predict(x, n, target, q, params):
    out = []
    D = inputs(x, q, n)
    same = x[None, :, 6] == q[:, None, 6]
    dx, dp, ds, dh, db, dt, match, nlog, lp, lx, ls, lh, lt = np.moveaxis(D, 2, 0)
    response = np.log(target)
    for (
        xb,
        pf,
        s,
        h,
        b,
        t,
        boost,
        rep,
        power,
        ap,
        ax,
        ess,
        eh,
        et,
        zs,
        zh,
        zt,
        zp,
        ridge,
        bound,
        linear,
        label,
        tau,
    ) in params:
        dist = xb * dx + pf * dp + s * ds + h * dh + b * db + t * dt
        logits = -power * np.log1p(dist) + boost * match + rep * nlog
        logits = np.where(same, logits, -1.0e6)
        w = np.exp(logits - logits.max(1, keepdims=True))
        w = w / w.sum(1, keepdims=True)
        # The response offset is a difference of log priors.
        prior = ap * lp - ax * lx - ess * ls - eh * lh - et * lt
        a = response[None, :, int(label)] + prior
        # A dimensionless volume coordinate centered on the query.
        z = np.expm1(np.clip(zs * ls + zh * lh + zt * lt + zp * lp, -4.0, 4.0))
        mean = (w * z).sum(1, keepdims=True)
        c = z - mean
        gain = -c * mean / ((w * c * c).sum(1, keepdims=True) + ridge)
        l = (w * a).sum(1)
        pl = np.exp(l + (w * gain * a).sum(1).clip(-bound, bound))
        m = (w * np.exp(a)).sum(1)
        pp = (m + (w * gain * np.exp(a)).sum(1)).clip(
            m * np.exp(-bound), m * np.exp(bound)
        )
        out.append(pl + (pp - pl) * linear)
    return np.column_stack(out)


def members(x, n, target, q, params):
    """Vectorized prediction of fitted local candidates. Rows with unseen E require fallback."""
    out = np.zeros((len(q), len(params)))
    (
        xb,
        pf,
        s,
        h,
        b,
        t,
        boost,
        rep,
        power,
        ap,
        ax,
        es,
        eh,
        et,
        zs,
        zh,
        zt,
        zp,
        ridge,
        bound,
        linear,
        label,
        _tau,
    ) = params.T[:, :, None, None]
    for e in np.unique(q[:, 6]):
        j = q[:, 6] == e
        use = x[:, 6] == e
        if not np.any(use):
            continue
        response = np.log(target[use].T)[label[:, 0, 0].astype(int), None, :]
        dx, dp, ds, dh, db, dt, match, nlog, lp, lx, ls, lh, lt = np.moveaxis(
            inputs(x[use], q[j], n[use]), 2, 0
        )
        dist = xb * dx + pf * dp + s * ds + h * dh + b * db + t * dt
        logits = -power * np.log1p(dist) + boost * match + rep * nlog
        w = np.exp(logits - logits.max(2, keepdims=True))
        w /= w.sum(2, keepdims=True)
        a = response + ap * lp - ax * lx - es * ls - eh * lh - et * lt
        z = np.expm1(np.clip(zs * ls + zh * lh + zt * lt + zp * lp, -4.0, 4.0))
        m = (w * z).sum(2, keepdims=True)
        c = z - m
        gain = -c * m / ((w * c * c).sum(2, keepdims=True) + ridge)
        l = (w * a).sum(2, keepdims=True)
        pl = np.exp(l + (w * gain * a).sum(2, keepdims=True).clip(-bound, bound))
        v = np.exp(a)
        centre = (w * v).sum(2, keepdims=True)
        pp = (centre + (w * gain * v).sum(2, keepdims=True)).clip(
            centre * np.exp(-bound), centre * np.exp(bound)
        )
        out[j] = (pl + (pp - pl) * linear)[:, :, 0].T
    return out
