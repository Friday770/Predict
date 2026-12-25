"""Additional calibration when both rock inputs recur. NumPy prediction."""

import numpy as np

from .weighted import CENTER, log_prior, predict_members

COMPONENTS = ("mean", "hp", "hps", "hp_s", "pf", "h", "all")
STRENGTH = (0.0, 1.0, 3.0)


def basis(x):
    s, h, _, _, p, _, _ = x.T
    return np.column_stack([h * p, h * p * s, h * p / s, np.log(p), h])


def support(m, v):
    x = m["x"]
    use = (x[:, 6] == v[:, None, 6]) & (x[:, 5] == v[:, None, 5])
    mass = use * m["n"] ** 0.65
    w = mass / np.where(mass.sum(1, keepdims=True) > 0, mass.sum(1, keepdims=True), 1)
    ss = (w * w).sum(1)
    eff = np.divide(1, ss, out=np.zeros_like(ss), where=ss > 0)
    X = basis(x)
    scale = X.std(0).clip(min=1e-6)
    X /= scale
    Z = basis(v) / scale
    Y = np.log(m["y"]) - log_prior(x, m["prior"])
    u = w @ Y
    mu = w @ X
    var = np.maximum(w @ np.square(X) - mu * mu, 0)
    slope = (w @ (X * Y[:, None]) - mu * u[:, None]) / (var + 0.02)
    corr = np.clip((Z - mu) * slope, -0.45, 0.45)
    center = np.exp(u + log_prior(v, m["prior"]))
    vals = np.column_stack([center, center[:, None] * np.exp(corr)])
    return np.column_stack([vals, vals.mean(1)]), eff


def base_local(m, v):
    q = np.stack([CENTER, CENTER])
    q[0, -1] = 0.0
    return predict_members({**m, "q": q}, v).mean(0)


def components(m, v):
    pred, eff = support(m, v)
    amount = np.asarray(STRENGTH)
    strength = eff[:, None] / np.maximum(eff[:, None] + amount, 1e-12)
    return pred, np.column_stack([strength, strength.mean(1)])


def apply(pred, strength, fallback):
    return fallback[:, None, None] + strength[:, :, None] * (
        pred[:, None, :] - fallback[:, None, None]
    )


def alternate(m, v):
    from .weighted import distances

    x = m["x"]
    q = CENTER
    co = np.r_[q[:4] ** -2, q[4] ** 2, 1.0]
    d = distances(x, v) @ co
    raw = -q[5] * np.log1p(d) - q[6] * d + q[7] * np.log(m["n"])
    w = np.exp(raw - raw.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    y = np.log(m["y"]) - log_prior(x, m["prior"])
    z = x[:, 0] * x[:, 1] * x[:, 4]
    z0 = v[:, 0] * v[:, 1] * v[:, 4]
    sd = max(z.std(), 1e-6)
    z /= sd
    z0 /= sd
    u = w @ z
    mu = w @ y
    var = np.maximum(w @ (z**2) - u**2, 0.0)
    b = (w @ (y * z) - mu * u) / (var + q[8])
    corr = np.clip(b * (z0 - u), -q[9], q[9])
    return np.exp(mu + log_prior(v, m["prior"])) * (1 + np.exp(corr)) / 2
