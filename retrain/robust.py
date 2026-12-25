"""Robust slope alternatives for matched historical conditions."""

import numpy as np


def covariates(x):
    z = x[:, 0] * x[:, 1] * x[:, 4]
    return np.column_stack([z, z * x[:, 1]])


def prior(x):
    return -0.1 * np.log(x[:, 4]) + 0.2 * np.log(x[:, 5])


def matched_fit(u, y, w, v):
    # Rows in u have the same (E, Xb). Trend and response are separate axes.
    def ridge(weights):
        weights = weights / weights.sum(0)
        mx = (u[:, :, None] * weights).sum(0)
        my = (y[:, None, :] * weights).sum(0)
        dx = u[:, :, None] - mx
        dy = y[:, None, :] - my
        b = (weights * dx * dy).sum(0) / ((weights * dx**2).sum(0) + 0.02)
        return mx, my, b

    def value(mx, my, b):
        return my + np.clip((v[:, :, None] - mx) * b, -0.45, 0.45)

    mass = w[:, None, None]
    x0, y0, b0 = ridge(mass)
    standard = value(x0, y0, b0)
    h = x0, y0, b0
    for _ in range(5):
        resid = y[:, None, :] - h[1] - (u[:, :, None] - h[0]) * h[2]
        robust = np.minimum(1.0, 0.12 / np.maximum(np.abs(resid), 1e-10))
        h = ridge(mass * robust)
    huber = value(*h)
    a, b = np.triu_indices(len(w), 1)
    du = u[b] - u[a]
    dy = y[b] - y[a]
    slopes = np.zeros_like(b0)
    for j in range(u.shape[1]):
        i = abs(du[:, j]) > 1e-8
        if i.any():
            slopes[j] = np.median(dy[i] / du[i, j, None], axis=0)
    # Median residual at the matched centre. Limit extrapolation, not the recorded response.
    centre = np.median(y[:, None, :] - (u[:, :, None] - x0) * slopes, axis=0)
    sen = value(x0, centre, slopes)
    return np.stack([standard, huber, sen], axis=-1)


NAMES = (
    "ridge",
    "huber",
    "sen",
    "robust_avg",
    "robust_lite",
    "robust_raw",
    "robust_strong",
    "robust_weak",
    "robust_half",
)


def estimate(x, y, adjusted, n, v, fallback, point):
    u = covariates(x)
    scale = np.maximum(u.std(0), 1e-6)
    u = u / scale
    q = covariates(v) / scale
    y = np.log(np.column_stack([y, adjusted])) - prior(x)[:, None]
    out = np.tile(fallback[:, None], (1, len(NAMES)))
    for e, xb in np.unique(v[:, [6, 5]], axis=0):
        t = (x[:, 6] == e) & (x[:, 5] == xb)
        use = (v[:, 6] == e) & (v[:, 5] == xb)
        if not t.any():
            continue
        w = n[t] ** 0.65
        k = w.sum() ** 2 / (w @ w)
        fit = matched_fit(u[t], y[t], w, q[use])
        estimates = np.exp(fit + prior(v[use])[:, None, None, None]).mean(1)
        both = estimates.mean(1)
        mean = both.mean(1)
        mat = np.column_stack(
            [both, mean, estimates[:, 1].mean(1), estimates[:, 0].mean(1), mean, mean]
        )
        penalty = np.array([3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 1.0, 6.0])
        share = k / (k + penalty)
        out[use, :-1] += share * (mat - fallback[use, None])
    out[:, -1] = (point + out[:, 3]) / 2
    return out
