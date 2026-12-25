"""Local within-E trends. Calibration data are always from the training split."""

import numpy as np

from retrain.strata import adjust

SCALES = np.array([0.2, 1.5, 8, 0.6])
LABELS = ["mean", "gentle", "mixed", "mild", "typical", "slope"]
TRENDS = [
    "volume",
    "height",
    "square",
    "pf",
    "h",
    "area",
    "free",
    "linear_h",
    "mixed_h",
    "zero",
]


def responses(x, y, n, a, h):
    gentle = y + 0.20 * np.clip(a - y, -0.10 / np.sqrt(n), 0.10 / np.sqrt(n))
    return np.column_stack(
        [y, gentle, 0.7 * a + 0.3 * y, h, a, adjust(x, y, n)["slope_lite"]]
    )


def trends(x):
    s, h, _b, t, p, _u, _e = x.T
    z = s * h * p
    return np.column_stack(
        [z, z * h, z * h * h, p, h, s * h, s * (h - t), h * s**0.5, z * h**0.5, 0 * z]
    )


def trend_pairs(x, q):
    z = trends(x)
    return (z[None, :, :] - trends(q)[:, None, :]) / np.maximum(z.std(0), 1e-5)


def pairwise(x, n, q):
    diff = x[None, :, :] - q[:, None, :]
    geo = (diff[:, :, :4] / SCALES) ** 2
    return np.stack(
        [
            diff[:, :, 5] ** 2,
            diff[:, :, 4] ** 2,
            geo[:, :, 0],
            geo[:, :, 1],
            geo[:, :, 2],
            geo[:, :, 3],
            (diff[:, :, 5] == 0).astype(float),
            np.broadcast_to(np.log(n), diff.shape[:2]),
            np.log(x[None, :, 4] / q[:, None, 4]),
            np.log(x[None, :, 5] / q[:, None, 5]),
        ],
        axis=-1,
    )


def local_prediction(x, n, q, label, fallback, cfg):
    dx, dp, gs, gh, gb, gt, mass, nlog, lp, lx = np.moveaxis(pairwise(x, n, q), 2, 0)
    same = x[None, :, 6] == q[:, None, 6]
    d = (
        dx * cfg["xb"]
        + dp * cfg["pf"]
        + gs * cfg["s"]
        + gh * cfg["h"]
        + gb * cfg["b"]
        + gt * cfg["t"]
    )
    logit = -cfg["power"] * np.log1p(d) + mass * cfg["match"] + nlog * cfg["rep"]
    logit = np.where(same, logit, -1e6)
    w = np.exp(logit - logit.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    z = trend_pairs(x, q)[:, :, int(cfg["trend"])]
    u = (w * z).sum(1, keepdims=True)
    slope = -u / (((z - u) ** 2 * w).sum(1, keepdims=True) + cfg["ridge"])
    a = np.log(label)[None, :] + cfg["ap"] * lp - cfg["ax"] * lx
    logcenter = (w * a).sum(1)
    logdelta = (w * (z - u) * slope * a).sum(1)
    c = cfg["bound"]
    pl = np.exp(logcenter + np.clip(logdelta, -c, c))
    center = (w * np.exp(a)).sum(1)
    delta = (w * (z - u) * slope * np.exp(a)).sum(1)
    pp = np.clip(center + delta, center * np.exp(-c), center * np.exp(c))
    y = pl + (pp - pl) * cfg["linear"]
    return np.where(same.any(1), y, fallback)
