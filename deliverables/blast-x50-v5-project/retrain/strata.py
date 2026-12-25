"""Local estimates within material strata. This module is also used for inference."""

import numpy as np

from retrain.clean import SCALE, clip

TRENDS = ["intercept", "volume", "height", "effective", "h2", "stem"]
KERNELS = ["same", "soft", "boost"]
SCALES = ["log", "linear"]
PRIOR = (-0.1, 0.2)
CLEANERS = ["observed", "cell", "slope", "slope_lite"]


def prior(x):
    return x[:, 4] ** PRIOR[0] * x[:, 5] ** PRIOR[1]


def coordinates(x):
    s, h, _b, t, p, _u, _e = x.T
    z = s * h * p
    return np.column_stack([0 * z, z, z * h, z * (h - t), z * h**2, s * (h - t) * p])


def local_moments(x, y, n, q, penalty=0.02):
    """Returns (K,2,N_query,6) trend predictions; also effective support."""
    f = prior(x)
    r = prior(q)
    u = coordinates(x)
    v = coordinates(q)
    scale = u.std(0)
    scale[scale < 1e-6] = 1.0
    u = u / scale
    v = v / scale
    w_e = x[None, :, 6] == q[:, None, 6]
    w_m = w_e & (x[None, :, 5] == q[:, None, 5])
    delta = (q[:, None, :6] - x[None, :, :6]) / SCALE
    d2 = np.square(delta[..., :5]).sum(2) * 0.10 + (delta[..., 5] * 3.0) ** 2
    soft = w_e / (1.0 + d2) ** 1.5
    counts = (w_m.sum(1), w_e.sum(1), w_e.sum(1))
    w = np.stack([w_m, soft, soft + 3.0 * w_m]) * np.power(n, 0.65)
    w = w / w.sum(2, keepdims=True).clip(min=1e-15)
    ss = (w * w).sum(2)
    eff = np.divide(1.0, ss, out=np.zeros_like(ss), where=ss > 0)
    value = np.stack([np.log(y / f), y / f], axis=1)
    stats = w @ np.column_stack(
        [value, u, u * u, value[:, 0, None] * u, value[:, 1, None] * u]
    )
    means = stats[:, :, :2].transpose(0, 2, 1)[:, :, :, None]
    center, xx, log_xy, linear_xy = np.split(stats[:, :, 2:], 4, axis=2)
    step = (v - center) / ((xx - center**2).clip(min=0) + penalty)
    corr = step[:, None] * (np.stack([log_xy, linear_xy], 1) - means * center[:, None])
    ans = np.empty_like(corr)
    ans[:, 0] = np.exp(means[:, 0] + corr[:, 0].clip(-0.45, 0.45)) * r[:, None]
    ans[:, 1] = (means[:, 1] + corr[:, 1]).clip(
        means[:, 1] * np.exp(-0.45), means[:, 1] * np.exp(0.45)
    ) * r[:, None]
    return ans, eff, np.array(counts)


def adjust(x, y, n):
    estimates, _, _ = local_moments(x, y, n, x)
    # Stronger support from identical E and Xb. Two scales and two trend forms.
    anchor = estimates[0, :, :, 0].mean(0)
    centre = estimates[2, :, :, 1:3].mean(axis=(0, 2))
    return {
        "observed": y.copy(),
        "cell": clip(y, 0.35 * y + 0.65 * anchor, n),
        "slope": clip(y, 0.35 * y + 0.65 * centre, n),
        "slope_lite": clip(y, y + 0.35 * (centre - y) / np.sqrt(n), n),
    }


def candidates(x, y, n, q, fallback):
    a, e, count = local_moments(x, y, n, q)
    # Keep a prior on the support size for soft matches too.
    soft = e * (0.5 + 0.5 * np.minimum(count[0:1], 1))
    weights = np.stack([e > 0, soft / (soft + 1.0), soft / (soft + 3.0)], 2)
    out = fallback[None, None, :, None, None] + weights[:, None, :, None, :] * (
        a[..., None] - fallback[None, None, :, None, None]
    )
    return out.transpose(2, 0, 1, 3, 4).reshape(len(q), -1)


def names():
    return [
        f"{k}_{scale}_{trend}_{strength}"
        for k in KERNELS
        for scale in SCALES
        for trend in TRENDS
        for strength in ["full", "a1", "a3"]
    ]
