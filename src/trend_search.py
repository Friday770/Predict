"""Exact CUDA evaluation of a finite grid of local trends on cross-fitted rows."""

import argparse
import os
from itertools import product

import numpy as np
import pandas as pd
import torch

from common import arrays, cv, load, write_json
from extra_folds import OUT, save_results
from fit import device_setup
from material_cache import DEST as SOURCE
from material_cache import REPS, plans
from recipe import PRIOR, verify_inputs
from src.trend import design, forecast, weights
from weighted import CENTER, log_prior, training

DEST = OUT / "trend"
GRID = np.asarray(
    list(
        product(
            [-1, 0, 1, 2, 3],
            [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5],
            [-1, 0, 1, 2],
            [0, 0.5, 1, 2],
            [0.005, 0.02, 0.08, 0.32],
        )
    )
)
ORIG = np.array([1, 1, 0, 1, 0.02])
FIXED = int(np.flatnonzero((GRID == ORIG).all(1))[0])
FREE = np.where((GRID[:, :3] == ORIG[:3]).all(1))[0]
DIST = np.c_[
    (GRID[:, 0] - 1) / 2,
    GRID[:, 1] - 1,
    GRID[:, 2] / 2,
    GRID[:, 3] - 1,
    np.log(GRID[:, 4] / 0.02) / np.log(4.0) / 2,
]
PEN = 0.003 * (DIST**2).mean(1)


def build(x, y, n, tree):
    # Each row uses the scaling of its own training fold.
    train = np.zeros((REPS, len(x), len(x)))
    for r, a, b in cv(len(x), REPS, 62911):
        train[r, b[:, None], a] = 1
    assert (np.diagonal(train, axis1=1, axis2=2) == 0).all()
    assert (train.sum(2) > 0).all()
    mask = train.reshape(-1, len(x))
    mass = np.tile(weights(x, x, n), (1, REPS, 1)) * mask
    w = mass / np.maximum(mass.sum(2, keepdims=True), 1e-15)
    ss = np.sum(w[1] ** 2, axis=1)
    strength = np.where(ss > 0, 1 / (1 + 3 * ss), 0)
    return mask / mask.sum(1, keepdims=True), w, strength, tree.reshape(-1)


def fit(d, device, batch):
    x, y = arrays(d)
    n = d.n.to_numpy()
    loss = np.zeros((len(plans(d)), len(GRID)))
    records = plans(d)
    by_size = {}
    for idx, (_, _, _, t, _) in enumerate(records):
        by_size.setdefault(len(t), []).append(idx)
    for size, ids in by_size.items():
        # Pad only by selecting identical length tasks. Inputs and the response
        # arrays are physically sliced before any computation.
        for start in range(0, len(ids), batch):
            selected = ids[start : start + batch]
            xs = []
            ys = []
            cache = []
            for idx in selected:
                _, _, _, t, v = records[idx]
                with np.load(SOURCE / "cache" / f"{idx:03}.npz") as pack:
                    assert np.array_equal(t, pack["t"]) and np.array_equal(v, pack["v"])
                    tree = pack["inner"]
                cache.append(build(x[t], y[t], n[t], tree))
                xs.append(x[t])
                ys.append(y[t])
            output = batched(np.array(xs), np.array(ys), cache, device)
            residual = (
                output
                - torch.as_tensor(
                    np.tile(ys, (1, REPS)), dtype=output.dtype, device=device
                )[:, :, None]
            )
            loss[selected] = (
                (0.8 * (residual**2).mean(1).sqrt() + 0.2 * residual.abs().mean(1))
                .cpu()
                .numpy()
            )
            if start == 0:
                v = selected[0]
                with np.load(SOURCE / "cache" / f"{v:03}.npz") as pack:
                    t = pack["t"]
                    tree = pack["inner"]
                choice = [0, FIXED, 999, len(GRID) - 1, int(np.argmin(loss[v]))]
                a = output[0, :, choice].cpu().numpy().reshape(REPS, len(t), -1)
                for r, it, iv in cv(size, REPS, 62911):
                    model = training(x[t[it]], y[t[it]], n[t[it]], CENTER, PRIOR)
                    p = forecast(model, x[t[iv]], tree[r, iv], GRID[choice])
                    np.testing.assert_allclose(a[r, iv], p, atol=1e-10, rtol=0)
            del output, residual
        print("train", size, "complete", len(ids))
    assert np.isfinite(loss).all()
    return loss


def batched(x, y, features, device):
    def T(a):
        return torch.as_tensor(np.asarray(a), device=device, dtype=torch.float64)

    z = T([design(a, GRID) for a in x])
    zz = z.repeat(1, REPS, 1)
    ridge = T(GRID[:, 4])
    p = T([log_prior(a, PRIOR) for a in x])
    ly = (T(y).log() - p)[:, :, None]
    tr, w, strength, tree = map(T, zip(*features))
    diff = (tr @ z.square() - (tr @ z).square()).clamp_min(1.0e-12)
    out = []
    for i in [0, 1]:
        wt = w[:, i]
        u = wt @ z
        v = wt @ ly
        cov = (wt @ (ly * z)) - v * u
        var = (wt @ z.square() - u.square()).clamp_min(0) + diff * ridge
        corr = (cov * (zz - u) / var).clip(-CENTER[9], CENTER[9])
        c = (v + p.repeat(1, REPS)[:, :, None]).exp()
        pred = c * corr.exp()
        out.append((tree[:, :, None] + c + pred) / 3 if i == 0 else pred)
    return out[0] + strength[:, :, None] * (out[1] - out[0])


def options(loss):
    raw = loss.argsort(kind="stable")
    adj = (loss + PEN).argsort(kind="stable")
    return {
        "fixed": [FIXED],
        "best": raw[:1],
        "raw16": raw[:16],
        "regular16": adj[:16],
        "all": np.arange(len(loss)),
        "ridge_power": FREE,
        "penalty_best": adj[:1],
    }


def score(d, loss):
    x, y = arrays(d)
    n = d.n.to_numpy()
    parts = {
        i: g.copy().sort_values("group")
        for i, g in pd.read_csv(SOURCE / "predictions.csv").groupby("split_id")
    }
    rows = []
    tables = []
    for i, (suite, r, _, t, v) in enumerate(plans(d)):
        config = options(loss[i])
        rows.append(
            {
                "split_id": i,
                "suite": suite,
                "repeat": r,
                "raw_loss": loss[i].min(),
                "reg_loss": (loss[i] + PEN).min(),
                "best": config["best"][0],
                "regular16": "|".join(map(str, config["regular16"])),
            }
        )
        if not len(v):
            write_json(DEST / "full.json", {"regular16": GRID[config["regular16"]]})
            continue
        frame = parts[i]
        np.testing.assert_array_equal(frame.group, v)
        model = training(x[t], y[t], n[t], CENTER, PRIOR)
        p = forecast(model, x[v], frame.xgb.to_numpy(), GRID)
        out = frame[
            [
                "group",
                "members",
                "n",
                "source",
                "x50_m",
                "suite",
                "repeat",
                "split_id",
                "local",
                "equal",
                "material",
            ]
        ].copy()
        for name, ids in config.items():
            out[name] = p[:, ids].mean(1)
        out["mix"] = (out.regular16 + out.fixed) / 2
        np.testing.assert_allclose(out.fixed, frame.fixed_log, atol=1e-10, rtol=0)
        tables.append(out)
    pd.DataFrame(rows).to_csv(DEST / "selected.csv", index=False)
    table = save_results(
        DEST, pd.concat(tables), [*config, "mix", "local", "equal", "material"]
    )
    print(
        table.query(
            'unit=="condition" and suite in ["near","fold10","loo"] and model in ["material","regular16","mix","ridge_power"]'
        )
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--batch", type=int, default=12)
    args = ap.parse_args()
    verify_inputs()
    device = device_setup(args.cpu)
    d = load(False)
    DEST.mkdir(exist_ok=True, parents=True)
    loss = fit(d, device, args.batch if device == "cuda" else 1)
    np.savez_compressed(DEST / "search.npz", loss=loss, grid=GRID, penalty=PEN)
    pd.DataFrame(GRID, columns=["alpha", "beta", "gamma", "power", "ridge"]).assign(
        penalty=PEN
    ).to_csv(DEST / "grid.csv", index_label="id")
    write_json(
        DEST / "configuration.json",
        {
            "tasks": len(loss),
            "device": device,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "candidates": len(GRID),
            "peak_MiB": torch.cuda.max_memory_allocated() // 2**20
            if device == "cuda"
            else 0,
        },
    )
    score(d, loss)
