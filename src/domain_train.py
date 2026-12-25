"""Batched constrained ridge with exact active sets and nested leave-modulus-out."""

from itertools import product

import numpy as np
import torch

from src.domain import PRIORS, RIDGES

KEYS = list(product(range(2), range(len(RIDGES)), range(len(PRIORS)), range(2)))


def solve(x, y, masks, device="cpu"):
    """Return 140 candidate intercepts and slopes per training subset."""
    # No centring/scaling may be shared between validation and training.
    sel = np.asarray(masks, dtype=float)
    assert sel.ndim == 2 and sel.shape[1] == len(x) and (sel.sum(1) > 0).all()
    e = (x[:, None, 6] == x[None, :, 6]).astype(float)
    raw = sel / (sel @ e).clip(min=1)
    weights = np.stack([sel, raw * (sel.sum(1) / raw.sum(1))[:, None]], 1)

    def t(a):
        return torch.as_tensor(a, dtype=torch.float64, device=device)

    w = t(weights)
    design = t(np.log(x))
    target = t(np.log(y))[:, None]
    factors = t(PRIORS)
    ridge = t(RIDGES[:-1])[None, None, :, None, None]
    z = w.sum(2, keepdim=True)
    xm = (w @ design) / z
    ym = (w @ target) / z
    a = design - xm[:, :, None, :]
    b = target - ym[:, :, None, :]
    left = (w[..., None] * a).transpose(-1, -2)
    gram = (left @ a)[:, :, None] + ridge * t(np.eye(7))
    rhs = (left @ b)[:, :, None] + ridge * factors.T
    best = None
    bestval = None
    for hold in ((), (4,), (5,), (4, 5)):
        live = np.ones(7)
        live[list(hold)] = 0.0
        M = t(live)
        mat = gram * M[:, None] * M + t(np.diag(1 - live))
        rhs2 = rhs * M[:, None]
        beta, info = torch.linalg.solve_ex(mat, rhs2)
        assert not info.any().item()
        feasible = (beta[:, :, :, 4] <= 1e-12) & (beta[:, :, :, 5] >= -1e-12)
        energy = (beta * (gram @ beta - 2 * rhs)).sum(-2)
        energy = energy.masked_fill(~feasible, torch.inf)
        if best is None:
            best = beta
            bestval = energy
        else:
            best = torch.where((energy < bestval)[..., None, :], beta, best)
            bestval = torch.minimum(energy, bestval)
    assert bestval.isfinite().all().item()
    fixed = factors.T[None, None, None].expand(len(sel), 2, 1, 7, -1)
    beta = torch.cat([best, fixed], 2)
    intercept = ym[:, :, None, None, :] - (xm[:, :, None, None, :] @ beta)
    C = torch.cat([intercept, beta], 3).transpose(-1, -2)
    return C.detach().cpu().numpy().reshape(len(sel), -1, 8).repeat(2, axis=1)


def candidate_predictions(coef, query):
    limited = np.array([k[-1] for k in KEYS], bool)
    values = np.exp(np.log(query) @ coef[:, 1:].T + coef[:, 0])
    values[:, limited] = np.minimum(values[:, limited], query[:, 5, None])
    return values


def selection(coef, ids):
    ids = np.asarray(ids, dtype=int)
    return {"coef": coef[ids], "limited": [bool(KEYS[i][-1]) for i in ids]}


def all_masks(x):
    levels = np.unique(x[:, 6])
    return np.vstack([np.ones(len(x), bool), x[None, :, 6] != levels[:, None]])


def options(x, y, params):
    masks = all_masks(x)
    assert len(masks) == len(params)
    inner = np.full((len(x), len(KEYS)), np.nan)
    for coef, mask in zip(params[1:], masks[1:]):
        inner[~mask] = candidate_predictions(coef, x[~mask])
    assert np.isfinite(inner).all()
    err = inner - y[:, None]
    weights = 1 / (x[:, None, 6] == x[None, :, 6]).sum(1)
    weights /= weights.sum()
    loss = 0.8 * np.sqrt((err**2).mean(0)) + 0.2 * np.abs(err).mean(0)
    balanced = 0.8 * np.sqrt(weights @ err**2) + 0.2 * (weights @ np.abs(err))
    order = loss.argsort(kind="stable")
    both = (loss + balanced).argsort(kind="stable")
    sets = {
        "all": np.arange(len(KEYS)),
        "top10": order[:10],
        "best": order[:1],
        "balanced": both[:10],
    }
    for j in range(len(PRIORS)):
        sets[f"prior_{j}"] = [KEYS.index((0, len(RIDGES) - 1, j, 0))]
    return sets, loss, balanced


def fit(x, y, device):
    params = solve(x, y, all_masks(x), device)
    sets, _, _ = options(x, y, params)
    return selection(params[0], sets["top10"])
