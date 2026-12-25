"""Local priors and slopes for empirical blast fragment diameter regression."""

import numpy as np

from src.weighted import CENTER, distances

PRIORS = ["flat", "weak", "half", "power", "rate", "mild"]
TRENDS = ["z", "zh", "zh2", "charge"]
# (nearby prior, same E+Xb prior)
PAIRS = (
    [(k, k) for k in PRIORS]
    + [("weak", k) for k in PRIORS if k != "weak"]
    + [(k, "weak") for k in PRIORS if k != "weak"]
)


def terms(x):
    s, h, b, _t, p, u, _ = x.T
    z = s * h * p
    q = z * (b / 27.0) ** 3
    weak = -0.10 * np.log(p) + 0.20 * np.log(u)
    full = -0.80 * np.log(p) + np.log(q) / 6 + 0.20 * np.log(u)
    r = np.column_stack(
        [
            np.zeros(len(x)),
            weak,
            (weak + full) / 2,
            full,
            weak - 0.40 * np.log(p),
            weak - 0.15 * np.log(p),
        ]
    )
    return r, np.column_stack([z, z * h, z * h * h, q])


def estimate(x, y, n, v, tree):
    c = CENTER
    dist = distances(x, v) @ np.r_[c[:4] ** -2, c[4] ** 2, 1.0]
    logits = -c[5] * np.log1p(dist) - c[6] * dist
    local = np.exp(logits - logits.max(1, keepdims=True))
    same = np.all(x[None, :, 5:] == v[:, None, 5:], axis=2)
    mass = np.power(n, c[7])
    w = np.stack([local, same]) * mass
    w = w / w.sum(2, keepdims=True).clip(min=1e-15)
    a, p = terms(x)
    b, q = terms(v)
    sd = p.std(0).clip(min=1.0e-6)
    p = p / sd
    q = q / sd
    l = np.log(y)[:, None] - a
    mx = w @ p
    my = w @ l
    cov = (w @ (p[:, :, None] * l[:, None, :]).reshape(len(x), -1)).reshape(
        *mx.shape, len(PRIORS)
    ) - mx[..., None] * my[:, :, None, :]
    scale = (w @ (p * p) - mx**2).clip(min=0) + c[8]
    correction = (cov * ((q - mx) / scale)[..., None]).clip(-c[9], c[9])
    means = np.exp(my + b)
    trend = means[:, :, None, :] * np.exp(correction)
    normal = (means[0, :, None, :] + trend[0] + tree[:, None, None]) / 3
    special = trend[1]
    ss = (w[1] ** 2).sum(1)
    eff = np.divide(1.0, ss, out=np.zeros_like(ss), where=ss > 0)
    strength = eff / (eff + 3.0)
    return normal, special, strength


def tests(x, y, n, v, tree):
    a, b, s = estimate(x, y, n, v, tree)
    i, j = np.array([(PRIORS.index(c), PRIORS.index(d)) for c, d in PAIRS]).T
    out = a[:, :, i] * (1 - s[:, None, None]) + b[:, :, j] * s[:, None, None]
    return out.reshape(len(v), -1)


def names():
    return [f"{t}_{a}_{b}" for t in TRENDS for a, b in PAIRS]


ANCHOR = np.array([0.75, 0.5, 0.25, 0.25, 0.50])


def alternatives(x, y, n, q, tree):
    """2x2x2x2 fixed trend, near/same-prior and tree possibilities."""
    a, b, s = estimate(x, y, n, q, tree)
    radius = a[:, :2, [PRIORS.index("weak"), PRIORS.index("mild")]]
    match = b[:, :2, [PRIORS.index("flat"), PRIORS.index("weak")]]
    # Original normal branch is 1/3 tree, 2/3 local; compare 0 and 2/3 tree.
    local = (3 * radius - tree[:, None, None]) / 2
    pair = np.stack([local, (local + 2 * tree[:, None, None]) / 3], axis=-1)
    u = s[:, None, None, None, None]
    parts = (1 - u) * pair[:, :, :, None, :] + u * match[:, :, None, :, None]
    return parts.reshape(len(q), 16)


def weights(theta):
    w = np.ones((*theta.shape[:-1], 1))
    for a in np.moveaxis(theta, -1, 0):
        q = np.stack([1 - a, a], axis=-1)
        w = (w[..., None] * q[..., None, :]).reshape(*w.shape[:-1], -1)
    return w
