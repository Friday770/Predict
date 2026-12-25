"""Monotone quantiles, nonnegative X50, right-continuous CDF, exact CRPS in metres."""

import numpy as np

TAU = np.array(
    [
        0.01,
        0.025,
        0.05,
        0.075,
        0.10,
        0.15,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.85,
        0.90,
        0.925,
        0.95,
        0.975,
        0.99,
    ]
)
QCOLS = [f"q{round(1000 * t):03d}" for t in TAU]
LEVELS = (80, 85, 90, 95)
LO = np.array([4, 3, 2, 1])
HI = 18 - LO
MED = 9
HALF = (1 - np.array(LEVELS) / 100.0) / 2
KAPPAS = np.array([0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0])


def features(z, mu=None):
    basic = np.column_stack([np.log(z[:, :5]), z[:, 5]])
    return np.column_stack([basic, mu]) if mu is not None else basic


def scale(mu, beta):
    return np.maximum(mu, 0.02) ** beta


def combine(mu, learned, empirical, beta, omega, direct=False):
    # Equations 12/13. Sort only after shrinkage. The centre is the residual median + mu.
    residual = np.sort((1 - omega) * learned + omega * empirical, axis=-1)
    if direct:
        return residual
    return mu[:, None] + scale(mu, beta)[:, None] * residual


def correct(a, kappa):
    mid = a[..., MED : MED + 1]
    return np.maximum(mid + kappa * (a - mid), 0.0)


def wis(y, q):
    u = q[..., HI]
    l = q[..., LO]
    y = np.asarray(y, float)
    return (
        0.5 * np.abs(q[..., MED] - y)
        + np.sum(
            HALF * (u - l)
            + np.maximum(l - y[..., None], 0)
            + np.maximum(y[..., None] - u, 0),
            axis=-1,
        )
    ) / 4.5


def tails(q):
    # Exponential tails fitted through the two adjacent end nodes. 0.1 mm floor for ties.
    ratio = np.log(TAU[1] / TAU[0])
    return np.maximum(1.0e-4, (q[:, 1] - q[:, 0]) / ratio), np.maximum(
        1.0e-4, (q[:, -1] - q[:, -2]) / ratio
    )


def cdf(t, q):
    t = np.broadcast_to(np.asarray(t, float), len(q))
    a, b = tails(q)
    k = (q <= t[:, None]).sum(1)
    i = np.clip(k - 1, 0, len(TAU) - 2)
    j = np.arange(len(q))
    x1 = q[j, i]
    x2 = q[j, i + 1]
    p = TAU[i] + (TAU[i + 1] - TAU[i]) * (t - x1) / np.maximum(x2 - x1, 1.0e-16)
    p = np.where(k == 0, TAU[0] * np.exp(np.minimum(0, (t - q[:, 0]) / a)), p)
    p = np.where(
        k == len(TAU), 1.0 - TAU[0] * np.exp(np.minimum(0, (q[:, -1] - t) / b)), p
    )
    return np.where(t < 0, 0.0, p.clip(0, 1))


def crps(y, q):
    """For S=1-F and y>=0, integral S² over positive t + y - 2*integral_0^y S."""
    y = np.asarray(y, float)
    assert np.all(y >= 0) and np.all(q >= 0) and np.min(np.diff(q, axis=1)) >= 0
    a, b = tails(q)
    p = TAU[0]
    x0 = q[:, 0]
    x1 = q[:, -1]
    h = np.minimum(y, x0)
    # Lower exponential tail.
    all_sq = (
        x0 + 2 * p * a * np.expm1(-x0 / a) - 0.5 * p * p * a * np.expm1(-2 * x0 / a)
    )
    part = h - p * a * (np.exp((h - x0) / a) - np.exp(-x0 / a))
    # Linear segments; zero-width segments carry no integral even at atoms.
    u = 1 - TAU[:-1]
    v = 1 - TAU[1:]
    width = np.diff(q, axis=1)
    all_sq += np.sum(width * (u * u + u * v + v * v) / 3, axis=1)
    h = np.minimum(width, np.maximum(0, y[:, None] - q[:, :-1]))
    frac = np.divide(h, width, out=np.zeros_like(h), where=width > 0)
    part += np.sum(h * (u + 0.5 * (v - u) * frac), axis=1)
    # Upper exponential tail.
    all_sq += 0.5 * p * p * b
    part -= p * b * np.expm1(-np.maximum(y - x1, 0) / b)
    ans = all_sq + y - 2 * part
    assert np.min(ans) > -1e-12
    return np.maximum(ans, 0)
