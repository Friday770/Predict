"""Regularized Bayesian bootstrap multi-swarm search on repeated inner OOF rows."""

import argparse
from collections import defaultdict
from time import monotonic

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from common import load, write_json
from extra_folds import OUT, paired, save_results
from fit import device_setup
from recipe import verify_inputs
from rock_cache import DEST, partitions, stamp
from src.rock_predict import apply_params, decode

SEED = 131205
GROUPS = 32
PARTICLES = 32
STEPS = 32
SHRINK = 0.003
COLUMNS = (0, 1, 3, 4, 6)


def prepare_weights(n, reps):
    weights = np.random.default_rng(SEED).exponential(size=(GROUPS, n))
    weights /= weights.sum(1, keepdims=True)
    return np.tile(np.concatenate([np.full_like(weights, 1 / n), weights]), reps) / reps


def optimize(inner, y, device):
    # shape independent outer tasks × five rounds × groups × 10 features
    B, R, N, _ = inner.shape

    def t(x):
        return torch.tensor(x, device=device, dtype=torch.float64)

    G, P = 2 * GROUPS, PARTICLES
    design = [t(inner[:, :, :, k].reshape(B, 1, 1, R * N)) for k in COLUMNS]
    targets = t(np.tile(y, (1, R)))[:, None, None, :]
    wt = t(prepare_weights(N, R))[None, :, None, :]
    shrink = t(np.repeat([0.0, SHRINK], GROUPS))[None, :, None]

    def evaluate(z):
        err = apply_params(*design, z) - targets
        return (
            0.8 * (wt * err.square()).sum(-1).sqrt()
            + 0.2 * (wt * err.abs()).sum(-1)
            + shrink * z.square().mean(-1)
        )

    rng = torch.Generator(device=device).manual_seed(SEED)

    def random():
        return torch.rand(
            (1, GROUPS, P, 3), device=device, generator=rng, dtype=torch.float64
        ).repeat(1, 2, 1, 1)

    start = qmc.Sobol(3, seed=SEED).random_base2(10).reshape(GROUPS, P, 3) * 2 - 1
    start[:, 0] = 0.0
    z = t(start)[None].repeat(B, 2, 1, 1)
    vel = (random() - 0.5) * 0.4
    best = torch.full((B, G, P), torch.inf, device=device, dtype=torch.float64)
    pbest = z.clone()
    hist = []
    for i in range(STEPS):
        loss = evaluate(z)
        pbest = torch.where((loss < best)[..., None], z, pbest)
        best = torch.minimum(loss, best)
        value, j = best.min(-1)
        winner = pbest.gather(2, j[:, :, None, None].expand(-1, -1, 1, 3))
        hist.append(value)
        vel = (
            (0.85 - 0.5 * i / (STEPS - 1)) * vel
            + 1.4 * random() * (pbest - z)
            + 1.4 * random() * (winner - z)
        ).clip(-0.35, 0.35)
        z = (z + vel).clip(-1.0, 1.0)
        if (i + 1) % 5 == 0:
            weak = best.argsort(dim=-1)[:, :, -P // 4 :]
            idx = weak[:, :, :, None].expand(-1, -1, -1, 3)
            new = winner + (0.5 - 0.46 * i / STEPS) * (random()[:, :, : P // 4] - 0.5)
            z.scatter_(2, idx, new.clip(-1, 1))
            vel.scatter_(2, idx, 0.0)
    theta = winner.squeeze(2).cpu().numpy()
    hist = torch.stack(hist, dim=1).cpu().numpy()
    assert np.isfinite(theta).all() and (np.diff(hist, axis=1) <= 1e-12).all()
    for i in range(B):
        a = inner[i].reshape(R * N, -1)
        pred = apply_params(*(a[:, k] for k in COLUMNS), theta[i])
        err = pred - np.tile(y[i], R)
        w = prepare_weights(N, R)
        test = 0.8 * np.sqrt((err**2 * w).sum(1)) + 0.2 * (abs(err) * w).sum(1)
        test[GROUPS:] += SHRINK * np.mean(theta[i, GROUPS:] ** 2, axis=1)
        np.testing.assert_allclose(test, hist[i, -1], atol=1e-10, rtol=0)
    return theta, hist


def grid(a):
    tree, local, _, mass, *rock = a.T
    out = {}
    for alpha in (0, 1, 3):
        w = mass / np.maximum(mass + alpha, 1.0e-10)
        for i, pred in enumerate(rock):
            for label, fallback in [
                ("kernel", local),
                ("equal", (tree + 2 * local) / 3),
            ]:
                out[f"{label}_{alpha}_{i}"] = fallback + w * (pred - fallback)
    return out


def evaluate_partition(truth, inner, outer, params):
    options = grid(inner.reshape(-1, 10))
    y = np.tile(truth, len(inner))
    errors = np.stack(list(options.values())) - y
    risk = 0.8 * np.sqrt((errors**2).mean(1)) + 0.2 * np.abs(errors).mean(1)
    chosen = list(options)[np.argmin(risk)]
    tree, local, alt, mass, mean, _, hps, *_ = outer.T
    equal = (tree + 2 * local) / 3
    alt_equal = (tree + 2 * alt) / 3
    w = mass / (3 + mass)
    forecast = apply_params(tree, local, mass, mean, hps, params)
    out = {
        "equal": equal,
        "rock": equal + w * (hps - equal),
        "hps_kernel": alt,
        "hps_equal": alt_equal,
        "hps_both": alt_equal + w * (hps - alt_equal),
        "nested_choice": grid(outer)[chosen],
        "pso": forecast[:GROUPS].mean(0),
        "shrink_pso": forecast[GROUPS:].mean(0),
    }
    return out, chosen, float(risk.min())


def run(device, batch):
    verify_inputs()
    d = load(False)
    jobs = partitions(d)
    paths = defaultdict(list)
    cache = {}
    code = stamp()
    for i, (_, _, _, t, v) in enumerate(jobs):
        with np.load(DEST / "cache" / f"{i:03}.npz") as f:
            assert (
                np.array_equal(t, f["t"])
                and np.array_equal(v, f["v"])
                and f["code"] == code
            )
            cache[i] = f["inner"], f["outer"]
        paths[len(t)].append(i)
    start = monotonic()
    params = np.empty((len(jobs), GROUPS * 2, 3))
    histories = np.empty((len(jobs), STEPS, GROUPS * 2))
    for n, ids in paths.items():
        for j in range(0, len(ids), batch):
            sel = ids[j : j + batch]
            blocks = np.stack([cache[i][0] for i in sel])
            y = np.stack([d.x50_m.to_numpy()[jobs[i][3]] for i in sel])
            params[sel], histories[sel] = optimize(blocks, y, device)
        print(n, len(ids), "tasks", round(monotonic() - start, 2), "seconds")
    np.savez_compressed(DEST / "search.npz", params=params, histories=histories)
    parts = []
    summary = []
    for i, (name, r, _, t, v) in enumerate(jobs):
        if len(v):
            out, chosen, risk = evaluate_partition(
                d.x50_m.to_numpy()[t], *cache[i], params[i]
            )
            z = paired(d, name, r, t, v)
            z["split_id"] = i
            for key, val in out.items():
                z[key] = val
            parts.append(z)
        else:
            chosen, risk = "", np.nan
        for label, theta in [
            ("pso", params[i, :GROUPS]),
            ("shrink_pso", params[i, GROUPS:]),
        ]:
            alpha, beta, gamma = decode(theta)
            summary.append(
                {
                    "split_id": i,
                    "suite": name,
                    "method": label,
                    "alpha": alpha.mean(),
                    "beta": beta.mean(),
                    "gamma": gamma.mean(),
                    "inner_grid": chosen,
                    "inner_loss": risk,
                }
            )
    data = (
        pd.concat(parts)
        .sort_values(["suite", "repeat", "group"])
        .reset_index(drop=True)
    )
    ref = pd.read_csv(OUT / "rock" / "predictions.csv")
    np.testing.assert_array_equal(
        data[["group", "repeat", "split_id"]], ref[["group", "repeat", "split_id"]]
    )
    np.testing.assert_allclose(data.rock, ref.equal_3_hps, atol=1.0e-10, rtol=0)
    pd.DataFrame(summary).to_csv(DEST / "parameters.csv", index=False)
    write_json(
        DEST / "configuration.json",
        {
            "seed": SEED,
            "swarms": GROUPS,
            "particles": PARTICLES,
            "steps": STEPS,
            "shrink": SHRINK,
            "device": device,
            "batch": batch,
            "peak_MiB": torch.cuda.max_memory_allocated() // 2**20
            if device == "cuda"
            else 0,
        },
    )
    save_results(DEST, data, list(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--batch", type=int, default=12)
    opt = p.parse_args()
    device = device_setup(opt.cpu)
    run(device, opt.batch if device == "cuda" else 1)
