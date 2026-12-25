"""Nested evaluation of shape-constrained regression. No new holdout."""

import argparse
from time import monotonic

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from bench import base
from common import arrays, cv, features, load, scores, write_json
from contextual import columns, differences, estimate, forecast
from ensemble import OUT, secondary_splits
from fit import device_setup
from recipe import verify_inputs

DEST = OUT / "context"
TOP = 32


def settings():
    z = qmc.Sobol(14, seed=56003).random_base2(10)
    q = z.copy()
    q[:, :6] = (
        np.array([0.12, 1.6, 5, 0.7, 20, 8]) * 10 ** (-0.55 + 1.7 * z[:, :6])
    ) ** -2
    q[:, 6] = 10 ** (1.5 + 1.75 * z[:, 6])
    q[:, 7] = 0.65 + z[:, 7] * 1.25
    q[:, 8] = z[:, 8]
    q[:, 9:11] = 10 ** (-2.5 + 2.5 * z[:, 9:11])
    q[:, 11:13] *= [0.30, 0.40]
    q[:, 13] = 0.2 + 0.65 * z[:, 13]
    return q


def fit(d, params, device):
    x, y = arrays(d)
    n = d.n.to_numpy()
    m = len(x)
    reps = 5
    cvs = cv(m, reps, 62911)
    mask = np.full((reps, m, m), -1e25)
    for r, t, v in cvs:
        assert set(t).isdisjoint(v)
        mask[r, v[:, None], t[None, :]] = 0

    def T(a):
        return torch.tensor(a, device=device, dtype=torch.float32)

    dist = T(differences(x, x).reshape(m * m, 7).T)
    msk = T(mask)
    cols = T(columns(x, y))
    tx = T(x)
    ty = T(y)
    count = T(np.log(n))
    losses = []
    for q in T(params).split(256 if device == "cuda" else 64):
        dx = (q[:, :7] @ dist).reshape(len(q), m, m)
        logits = (
            -q[:, 7, None, None] * torch.log1p(dx)
            - 0.005 * dx
            + q[:, 8, None, None] * count
        )
        w = torch.softmax(logits[:, None, :, :] + msk, dim=3)
        moments = (w @ cols).reshape(len(q), reps * m, 8)
        output = estimate(q, moments, tx.repeat(reps, 1), torch).view(len(q), reps, m)
        err = output - ty
        loss = 0.8 * err.square().mean((1, 2)).sqrt() + 0.2 * err.abs().mean((1, 2))
        losses.append(loss.cpu().numpy())
    loss = np.concatenate(losses)
    assert np.isfinite(loss).all()
    idx = loss.argsort()
    for j in [idx[0], idx[31]]:
        p = np.full((reps, m), np.nan)
        for r, t, v in cvs:
            p[r, v] = forecast(x[t], y[t], n[t], params[j : j + 1], x[v])[0]
        diff = p - y
        ref = 0.8 * np.mean(diff**2) ** 0.5 + 0.2 * np.mean(abs(diff))
        np.testing.assert_allclose(loss[j], ref, atol=1e-5, rtol=1e-4)
    return idx, loss


def split_list(data):
    yield from secondary_splits(data)
    for e in sorted(data.e_gpa.unique()):
        mask = data.e_gpa.to_numpy() == e
        yield "unseen_e", 0, np.where(~mask)[0], np.where(mask)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    verify_inputs()
    device = device_setup(args.cpu)
    start = monotonic()
    data = load(False)
    DEST.mkdir(exist_ok=True, parents=True)
    grid = settings()
    rows = []
    splits = []
    risks = []
    for i, (suite, r, t, v) in enumerate(split_list(data)):
        train = data.iloc[t]
        assert not set(t).intersection(v)
        x, y = arrays(train)
        n = train.n.to_numpy()
        idx, loss = fit(train, grid, device)
        risks.append(loss)
        if not len(v):
            write_json(
                DEST / "full.json",
                {"method": "contextTop32", "rank": idx[:TOP], "q": grid[idx[:TOP]]},
            )
            continue
        query = arrays(data.iloc[v])[0]
        z = data.iloc[v][["group", "members", "x50_m"]].copy()
        z["suite"] = suite
        z["repeat"] = r
        z["split_id"] = i
        if suite != "unseen_e":
            with np.load(OUT / "cache" / f"{i:03}.npz") as cache:
                np.testing.assert_array_equal(cache["t"], t)
                np.testing.assert_array_equal(cache["v"], v)
                g = cache["outer_global"]
        else:
            g = (
                base("paper")
                .fit(features(x, "phys"), y)
                .predict(features(query, "phys"))
            )
        p = forecast(x, y, n, grid[idx], query)
        z["context_1"] = p[0]
        z["context_32"] = p[:TOP].mean(0)
        z["context_all"] = p.mean(0)
        z["context_mix"] = (g + z.context_32) / 2
        z["xgb"] = g
        rows.append(z)
        splits.append(
            {
                "suite": suite,
                "repeat": r,
                "split_id": i,
                "train_groups": "|".join(map(str, t)),
                "eval_groups": "|".join(map(str, v)),
                "inner_min": loss[idx[0]],
                "selected": "|".join(map(str, idx[:TOP])),
            }
        )
        if i % 20 == 0:
            print("Split", i, "elapsed", round(monotonic() - start, 2))
    z = pd.concat(rows, ignore_index=True).sort_values(["suite", "repeat", "group"])
    assert not z.duplicated(["suite", "repeat", "group"]).any()
    z.to_csv(DEST / "predictions.csv", index=False)
    pd.DataFrame(splits).to_csv(DEST / "splits.csv", index=False)
    np.savez_compressed(DEST / "losses.npz", risk=risks, q=grid)
    table = []
    for suite, d in z.groupby("suite"):
        assert (d.groupby("repeat").size() == 98).all()
        for model in ["context_1", "context_32", "context_all", "context_mix", "xgb"]:
            table.append(dict(suite=suite, model=model, **scores(d.x50_m, d[model])))
    df = pd.DataFrame(table)
    df.to_csv(DEST / "metrics.csv", index=False)
    print(df.round(6).to_string(index=False))
    if device == "cuda":
        print("peak MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
