"""Monotone surface for exploration. Only NumPy and SciPy are needed at inference."""

import numpy as np

from .weighted import CENTER, distances, log_prior

ORDER = [0, 1, 2, 3, 6]
BINS = 33


def mesh(model, contexts):
    x = model["x"]
    # Increasing order on both array axes means decreasing Pf and increasing Xb.
    pf = np.linspace(x[:, 4].max(), x[:, 4].min(), BINS)
    xb = np.linspace(x[:, 5].min(), x[:, 5].max(), BINS)
    pts = np.array(contexts, float, copy=True)
    a = distances(x, pts)
    q = CENTER
    remainder = (
        a[:, :, 2] / q[2] ** 2
        + a[:, :, 3] / q[3] ** 2
        + a[:, :, 4] * q[4] ** 2
        + a[:, :, 5]
    )
    p, u = np.meshgrid(pf, xb, indexing="ij")
    p = p.reshape(-1)
    u = u.reshape(-1)
    dc = ((p[:, None] - x[:, 4]) / q[1]) ** 2 + ((u[:, None] - x[:, 5]) / q[0]) ** 2
    prior = model["prior"]
    baseline = prior[0] * np.log(p) + prior[1] * np.log(u)
    z = x[:, 1] * x[:, 4] / model["z_scale"]
    ly = np.log(model["y"]) - log_prior(x, prior)
    columns = np.column_stack([z, ly, z**2, z * ly])
    queries = pts[:, 1, None] * p[None, :] / model["z_scale"]
    return pf, xb, baseline, dc, remainder, np.log(model["n"]), columns, queries


def surfaces(model, contexts, device="cpu"):
    pf, xb, offset, dc, bg, ln, cols, queries = mesh(model, contexts)
    q = CENTER
    if device == "cuda":
        import torch

        def T(a):
            return torch.tensor(a, device=device, dtype=torch.float32)

        d = T(bg)[:, None, :] + T(dc)
        w = torch.softmax(-q[5] * torch.log1p(d) - q[6] * d + q[7] * T(ln), dim=-1)
        moments = (w @ T(cols)).cpu().numpy().astype(float)
    else:
        d = bg[:, None, :] + dc
        logits = -q[5] * np.log1p(d) - q[6] * d + q[7] * ln
        w = np.exp(logits - logits.max(2, keepdims=True))
        w /= w.sum(2, keepdims=True)
        moments = w @ cols
    z, y, zz, zy = moments.transpose(2, 0, 1)
    slope = (zy - z * y) / (np.maximum(0.0, zz - z * z) + q[8])
    correction = np.clip(slope * (queries - z), -q[9], q[9])
    val = np.exp(y + offset) * (0.5 + 0.5 * np.exp(correction))
    return pf, xb, val.reshape(len(contexts), BINS, BINS)


def isotone(g):
    from scipy.optimize import isotonic_regression

    def axis(a):
        return np.stack([isotonic_regression(v).x for v in a])

    # Both orderings preserve the other axis by isotonicity of the projection.
    z = 0.5 * (axis(axis(g).T).T + axis(axis(g.T).T))
    assert (np.diff(z, axis=0) > -1.0e-10).all() and (
        np.diff(z, axis=1) > -1.0e-10
    ).all()
    return z


def sample(surface, pf, xb, query):
    ip = np.interp(-query[:, 4], -pf, np.arange(BINS))
    ix = np.interp(query[:, 5], xb, np.arange(BINS))
    i = np.minimum(ip.astype(int), BINS - 2)
    j = np.minimum(ix.astype(int), BINS - 2)
    a = ip - i
    b = ix - j
    return (1 - a) * ((1 - b) * surface[i, j] + b * surface[i, j + 1]) + a * (
        (1 - b) * surface[i + 1, j] + b * surface[i + 1, j + 1]
    )


def shape_predict(model, x, device="cpu"):
    _, indices, inverse = np.unique(
        x[:, ORDER], axis=0, return_index=True, return_inverse=True
    )
    inv = inverse.ravel()
    pred = np.empty(len(x))
    for i in range(0, len(indices), 32):
        pf, u, s = surfaces(model, x[indices[i : i + 32]], device)
        for j, g in enumerate(s):
            rows = inv == i + j
            pred[rows] = sample(isotone(g), pf, u, x[rows])
    return pred
