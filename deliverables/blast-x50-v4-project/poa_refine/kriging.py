"""Batched ordinary kriging for the directly bounded development comparison.

Hypotheses are drawn independently of the outcomes. In particular there is no
fitted group mean calculated from the incoming cohort. All matrices below refer
to one training E stratum and its held-out queries.
"""

import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import qmc

from poa_typical.base import csv, data, metrics, transform, typical, write
from poa_typical.baselines import PAPER
from poa_typical.point import fit_point, matrix
from src.select_gpu import choose

from .base import OUT, arrays, develop
from .batch import forward
from .bounded import parts, response
from .gp_engine import coordinates, independent

ROOT = OUT / "kriging"
NAMES = [
    "rx",
    "rp",
    "rg",
    "amplitude",
    "match",
    "slope",
    "mix",
    "s",
    "h",
    "t",
    "p",
    "ap",
    "ax",
    "es",
    "eh",
    "et",
    "linear",
]
KEY = 771091


def grid(order=12):
    r = qmc.Sobol(len(NAMES), seed=KEY).random_base2(order).T
    return np.array(
        [
            10 ** (-1.6 + 1.4 * r[0]),
            10 ** (-1 + 1.1 * r[1]),
            10 ** (-0.55 + 1.7 * r[2]),
            10 ** (-2 + 3 * r[3]),
            10 ** (-1.5 + 3.5 * r[4]),
            10 ** (-1 + 4 * r[5]),
            r[6],
            2.4 * r[7] - 0.8,
            2 * r[8] - 0.5,
            r[9] - 0.5,
            0.5 + r[10],
            0.22 * r[11],
            0.4 * r[12],
            1.5 * r[13] - 0.75,
            r[14] - 0.5,
            0.5 * r[15] - 0.25,
            (r[16] > 0.5).astype(float),
        ]
    ).T


def grouping(folds):
    sets = defaultdict(list)
    start = 0
    for ar, q in folds:
        x, _, n, _, _ = ar
        u = response(ar)
        for e in np.unique(q[:, 6]):
            take = x[:, 6] == e
            if not take.any():
                continue
            send = np.flatnonzero(q[:, 6] == e)
            sets[(int(take.sum()), len(send))].append(
                (x[take], u[take], n[take], q[send], start + send)
            )
        start += len(q)
    return sets, start


def solve(params, obs, labels, n, new):
    import torch

    rx, rp, rg, amp, mx, scale, mix, s, h, t, p, ap, ax, ps, ph, pt, lin = params.T
    width = obs.shape[1]
    z = torch.cat([obs, new], dim=1)
    da = (z[:, :, None, :] - obs[:, None, :, :]) ** 2
    geo = da[..., 2] / 0.2**2 + da[..., 3] / 0.5**2 + da[..., 4] / 0.4**2
    M = (da[..., 0] == 0).to(obs.dtype)
    d = (
        da[..., 0] / rx[:, None, None, None] ** 2
        + da[..., 1] / rp[:, None, None, None] ** 2
        + geo / rg[:, None, None, None] ** 2
    )
    trend = torch.stack([p, s, h, t], 1)
    r = torch.einsum("bni,ki->kbn", z[:, :, 1:], trend)
    r = r - r[:, :, :width].mean(-1, keepdim=True)
    cov = amp[:, None, None, None] / (1.0 + d) + mx[:, None, None, None] * M
    cov += (
        scale[:, None, None, None]
        * r[:, :, :, None]
        * r[:, :, None, :width]
        * (1.0 - mix[:, None, None, None] * (1.0 - M))
    )
    prior = torch.einsum("bni,ki->kbn", z, torch.stack([ax, -ap, ps, ph, pt], 1))
    dy = labels.log() - prior[:, :, :width]
    v = torch.where(lin[:, None, None] > 0, dy.exp(), dy)
    K = cov[:, :, :width, :] + torch.diag_embed(n ** (-0.65))[None]
    sol, info = torch.linalg.solve_ex(K, torch.stack([v, torch.ones_like(v)], -1))
    coef = sol[:, :, :, 0].sum(-1, keepdim=True) / sol[:, :, :, 1].sum(-1, keepdim=True)
    weights = sol[:, :, :, 0] - sol[:, :, :, 1] * coef
    estimate = coef + torch.einsum("kbnj,kbj->kbn", cov[:, :, width:, :], weights)
    mu = prior[:, :, width:]
    out = torch.where(
        lin[:, None, None] > 0, estimate.clamp_min(0) * mu.exp(), (mu + estimate).exp()
    )
    return out, info


def calculate(folds, spec, device, batch=256):
    import torch

    groups, count = grouping(folds)
    ans = torch.full((len(spec), count), torch.nan, dtype=torch.float64, device=device)
    params = torch.as_tensor(spec, dtype=torch.float64, device=device)
    errors = []
    for (width, m), rows in groups.items():
        block = max(1, 2000000 // (batch * width * (m + width)))
        for j in range(0, len(rows), block):
            subset = rows[j : j + block]
            x, y, n, q, ix = [np.stack(vals) for vals in zip(*subset, strict=True)]
            z = [
                torch.as_tensor(a, dtype=torch.float64, device=device)
                for a in (
                    coordinates(x.reshape(-1, 7)).reshape(len(x), width, 5),
                    y,
                    n,
                    coordinates(q.reshape(-1, 7)).reshape(len(q), m, 5),
                )
            ]
            ids = torch.as_tensor(ix.ravel(), device=device)
            for k in range(0, len(spec), batch):
                v, info = solve(params[k : k + batch], *z)
                ans[k : k + len(v), ids] = v.flatten(1)
                errors.append(info.abs().max())
    if errors:
        assert int(torch.stack(errors).max()) == 0
    out = ans.T.cpu().numpy()
    assert not np.isinf(out).any()
    return out


def devrun():
    card = choose()
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if card is None else str(card)
    import torch

    torch.set_num_threads(3)
    dev = "cuda" if card is not None else "cpu"
    t0 = time.monotonic()
    spec = grid()
    folds = []
    trees = []
    cmp = []
    truth = []
    ids = []
    for r, k, t, b in develop():
        ar = arrays(t)
        q = data()[2][b]
        model = fit_point(matrix(transform(ar[0]), response(ar)), PAPER)
        tree = model.predict(matrix(transform(q))).astype(float)
        offset, weight = parts("capmat", ar, q)
        folds.append((ar, q))
        trees.append(tree)
        cmp.append(forward(q, offset + weight * tree))
        truth.append(typical(b))
        ids.append(np.column_stack([np.full(len(b), r), np.full(len(b), k), b]))
    out = calculate(folds, spec, dev)
    groups, total = grouping(folds)
    error = 0.0
    check = np.array([0, 133, 514, 3134, 4095])
    for sets in groups.values():
        x, v, n, q, ix = sets[0]
        mu = independent(x, v, n, q, spec[check])
        calc = out[ix][:, check]
        error = max(error, float(abs(calc - mu).max()))
        np.testing.assert_allclose(mu, calc, rtol=1.0e-9, atol=1.0e-10)
    fallback = np.isnan(out)
    assert (fallback[:, 0] == fallback.all(1)).all()
    base = np.concatenate(trees)[:, None]
    values = np.where(fallback, base, 0.2 * base + 0.8 * out)
    assert np.isfinite(values).all() and len(values) == total
    score = []
    pos = 0
    for _, q in folds:
        score.append(forward(q, values[pos : pos + len(q)]))
        pos += len(q)
    pred = np.vstack(score)
    ref = np.concatenate(truth)
    control = np.concatenate(cmp)
    rmse = ((pred - ref[:, None]) ** 2).mean(0) ** 0.5
    ix = np.argsort(rmse, kind="stable")[:64]
    best = pred[:, ix].mean(1)
    stats = {
        "dev_groups": 78,
        "draws": len(spec),
        "seed": KEY,
        "top": 64,
        "validation_cpu_error": error,
        "device": dev,
        "card": card,
        "fixed_tree_capmat": metrics(ref, control),
        "best_single_setting": metrics(ref, pred[:, ix[0]]),
        "top64": metrics(ref, best),
        "half": metrics(ref, 0.5 * (best + control)),
        "seconds": time.monotonic() - t0,
    }
    stats["continue"] = stats["top64"]["rmse"] < stats["fixed_tree_capmat"]["rmse"]
    csv(
        pd.DataFrame(spec, columns=NAMES).assign(
            rmse=rmse, selected=np.isin(np.arange(len(spec)), ix)
        ),
        ROOT / "search.csv.gz",
    )
    d = pd.DataFrame(np.vstack(ids), columns=["repeat", "fold", "group"])
    csv(
        d.assign(
            reference=ref, capmat=control, top64=best, half=0.5 * (best + control)
        ),
        ROOT / "dev.csv",
    )
    write(ROOT / "dev.json", stats)
    print(stats)


if __name__ == "__main__":
    devrun()
