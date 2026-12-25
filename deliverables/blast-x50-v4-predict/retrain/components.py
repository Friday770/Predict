"""Local regression bases for stacking, no re-estimation from a prediction batch."""

import numpy as np

from src.weighted import CENTER, distances, log_prior

COLUMNS = [
    "tree100",
    "tree250",
    "tree500",
    "constant",
    "trend",
    "special",
    "strength",
    "e_mean",
    "raw_mean",
    "raw_trend",
    "raw_special",
    "effective",
]


def design(x, y, n, v, trees):
    q = CENTER
    d = distances(x, v) @ np.r_[q[:4] ** -2, q[4] ** 2, 1.0]
    logits = -q[5] * np.log1p(d) - q[6] * d
    seen = x[None, :, 6] == v[:, None, 6]
    sim = np.exp(logits - logits.max(1, keepdims=True))
    support = seen & (x[None, :, 5] == v[:, None, 5])
    ns = np.power(n, 0.65)
    w = np.stack([sim, support]) * ns
    w = w / w.sum(2, keepdims=True).clip(min=1.0e-15)
    trend = x[:, 0] * x[:, 1] * x[:, 4]
    query = v[:, 0] * v[:, 1] * v[:, 4]
    scale = max(trend.std(), 1e-6)
    trend = trend / scale
    query = query / scale
    logs = np.log(y) - log_prior(x, (-0.10, 0.20))
    factor = np.exp(log_prior(v, (-0.10, 0.20)))
    ly = np.stack([logs, np.exp(logs)], 1)
    mean = w @ ly
    u = w @ trend
    zz = (w @ (trend * trend) - u * u).clip(min=0) + q[8]
    cov = w @ (trend[:, None] * ly) - u[:, :, None] * mean
    correction = cov * ((query - u) / zz)[:, :, None]
    c = np.exp(mean[0, :, 0]) * factor
    b = np.exp(mean[:, :, 0] + correction[:, :, 0].clip(-q[9], q[9])) * factor
    cr = mean[0, :, 1] * factor
    br = (mean[:, :, 1] + correction[:, :, 1]).clip(
        mean[:, :, 1] * np.exp(-q[9]), mean[:, :, 1] * np.exp(q[9])
    ) * factor
    ss = np.sum(w[1] ** 2, 1)
    eff = np.divide(1.0, ss, out=np.zeros_like(ss), where=ss > 0)
    strength = eff / (eff + 3.0)
    centre = np.divide(seen @ y, seen.sum(1), out=c.copy(), where=seen.sum(1) > 0)
    return np.column_stack(
        [trees, c, b[0], b[1], strength, centre, cr, br[0], br[1], eff]
    )


def material(p):
    base = (p[..., 2] + p[..., 3] + p[..., 4]) / 3.0
    return base + p[..., 6] * (p[..., 5] - base)
