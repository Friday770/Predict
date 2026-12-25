"""Locally weighted log-linear regression and independent regularized PSO swarms.

The compact predictor is NumPy-only. CUDA is used for training on all inner
validation cases and swarms in parallel, without fitting on a validation row.
"""

import numpy as np

NAMES = (
    "x_b_radius",
    "pf_radius",
    "e_radius",
    "b_d_radius",
    "geometry_scale",
    "power",
    "tail",
    "repetition_power",
    "ridge",
    "correction_limit",
)
# Radius centers use the source units. WIDTH is the multiplicative search range.
CENTER = np.array([0.10, 0.22, 2.5, 22.0, 0.075, 1.05, 0.004, 0.65, 0.02, 0.45])
WIDTH = np.array([2.5, 2.2, 1.8, 2.0, 2.5, 1.9, 4.0, 1.0, 4.0, 1.5])
NDIM = len(CENTER)


def decode(coords):
    coords = np.asarray(coords)
    q = CENTER * WIDTH**coords
    q[..., 7] = np.clip(CENTER[7] + 0.65 * coords[..., 7], 0, 1)
    return q


def distances(t, v):
    # Physical scaling is fixed. No test statistics required.
    dx = v[:, None, :] - t[None, :, :]
    extra = (v[:, 2] * v[:, 3])[:, None] - (t[:, 2] * t[:, 3])[None, :]
    geom = (
        (dx[:, :, 0] / 0.12) ** 2
        + (dx[:, :, 1] / 1.6) ** 2
        + (dx[:, :, 3] / 0.7) ** 2
        + (extra / 20.0) ** 2
    )
    return np.stack(
        [
            dx[:, :, 5] ** 2,
            dx[:, :, 4] ** 2,
            dx[:, :, 6] ** 2,
            dx[:, :, 2] ** 2,
            geom,
            (dx[:, :, 6] != 0.0) * 200.0,
        ],
        axis=-1,
    )


def log_prior(x, prior):
    return np.log(x[:, 4]) * prior[0] + np.log(x[:, 5]) * prior[1]


def training(x, y, n, params, prior=(0.0, 0.0)):
    z = x[:, 1] * x[:, 4]
    return {
        "x": np.asarray(x, float),
        "y": np.asarray(y, float),
        "n": np.asarray(n, float),
        "q": np.atleast_2d(np.asarray(params, float)),
        "z_scale": np.array(max(z.std(), 1e-6)),
        "prior": np.asarray(prior, dtype=float),
    }


def predict_members(m, v):
    x, y, n, q = m["x"], m["y"], m["n"], m["q"]
    a = distances(x, v)
    coef = np.c_[q[:, :4] ** -2, q[:, 4] ** 2, np.ones(len(q))]
    d = (coef @ a.reshape(-1, 6).T).reshape((len(q), len(v), len(x)))
    logits = (
        -q[:, 5, None, None] * np.log1p(d)
        - q[:, 6, None, None] * d
        + q[:, 7, None, None] * np.log(n)
    )
    w = np.exp(logits - logits.max(2, keepdims=True))
    w /= w.sum(2, keepdims=True)
    u = x[:, 1] * x[:, 4] / m["z_scale"]
    u0 = v[:, 1] * v[:, 4] / m["z_scale"]
    ly = np.log(y) - log_prior(x, m["prior"])
    mu = w @ u
    my = w @ ly
    var = np.maximum(w @ (u * u) - mu * mu, 0.0)
    slope = (w @ (ly * u) - my * mu) / (var + q[:, 8, None])
    limit = q[:, 9, None]
    correction = np.clip(slope * (u0 - mu), -limit, limit)
    return np.exp(my + correction + log_prior(v, m["prior"]))


def predict(m, v, batch_size=128):
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return np.zeros(0)
    return np.concatenate(
        [
            predict_members(m, v[i : i + batch_size]).mean(0)
            for i in range(0, len(v), batch_size)
        ]
    )
