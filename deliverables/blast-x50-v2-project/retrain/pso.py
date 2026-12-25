"""Batched GPU optimization of denoising and shrinkage in inner CV only."""

import argparse
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from retrain.base import RESULTS, csv, plans, read, write
from retrain.clean import VERSIONS
from retrain.crossfit import CANDIDATES, REPS, stamp
from retrain.crossfit import TARGET as BASIS
from retrain.metrics import references, summary
from retrain.mix import coefficients, columns

TARGET = RESULTS / "swarm"
RESPONSE = ["bounded", "graph1", "bounded", "graph3", "graph9"]
POSITIONS = [CANDIDATES.index(a) for a in RESPONSE]
PRIOR = np.zeros((5, 4))
PRIOR[:, 0] = [0.20, 0.70, 0.70, 0.70, 0.70]
GROUPS = 16
SIZE = 32
STEPS = 32
SEED = 85023
PENALTY = 0.003


def device_config(cpu):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if cpu or not torch.cuda.is_available():
        print("CPU")
        return "cpu"
    torch.cuda.set_per_process_memory_fraction(0.30, 0)
    print(
        "GPU", os.environ.get("CUDA_VISIBLE_DEVICES", ""), torch.cuda.get_device_name()
    )
    return "cuda"


def weights(n):
    wt = np.random.default_rng(SEED).exponential(size=(GROUPS, n))
    wt /= wt.sum(axis=1, keepdims=True)
    return np.tile(np.r_[np.full_like(wt, 1.0 / n), wt], REPS) / REPS


def bases(a):
    b = columns(a)
    origin = np.broadcast_to(b[..., :1, :], (*b.shape[:-2], len(VERSIONS), 4))
    return np.concatenate([origin, b[..., POSITIONS, :]], axis=-1)


def optimize(base, truth, device):
    # (tasks, inner observations, reference type, bases) -> ((tasks x 5), bases, obs)
    count, points, refs, _ = base.shape
    batch = count * refs
    groups = 2 * GROUPS

    def T(v):
        return torch.as_tensor(np.asarray(v), device=device, dtype=torch.float64)

    arr = T(base).permute(0, 2, 3, 1).reshape(batch, 8, points).contiguous()
    y = T(truth).transpose(1, 2).reshape(batch, 1, 1, points)
    prior = T(PRIOR).repeat(count, 1)[:, None, None, :]
    weight = T(weights(points // REPS))[None, :, None, :]
    reg = T([0.0] * GROUPS + [PENALTY] * GROUPS)[None, :, None]
    rng = torch.Generator(device=device).manual_seed(SEED)

    def random():
        return torch.rand(
            1, GROUPS, SIZE, 4, generator=rng, device=device, dtype=torch.float64
        ).repeat(1, 2, 1, 1)

    def evaluate(z):
        a, b, c, d = z.unbind(-1)
        w = torch.stack(
            [(1 - b) * (1 - c) * (1 - d), b * (1 - c) * (1 - d), c * (1 - d), d], -1
        )
        co = torch.cat([(1 - a[..., None]) * w, a[..., None] * w], -1)
        err = (
            torch.bmm(co.reshape(batch, -1, 8), arr).view(batch, groups, SIZE, points)
            - y
        )
        return (
            0.8 * (weight * err.square()).sum(-1).sqrt()
            + 0.2 * (weight * err.abs()).sum(-1)
            + reg * (z - prior).square().sum(-1)
        )

    seed = qmc.Sobol(4, seed=SEED).random_base2(9).reshape(GROUPS, SIZE, 4)
    z = T(seed)[None].repeat(batch, 2, 1, 1)
    z[:, :, 0, :] = prior[:, :, 0, :]
    z[:, :, 1, :] = 0.0
    z[:, :, 2, :] = 0.0
    z[:, :, 2, 0] = 1.0
    vel = (random() - 0.5) * 0.3
    best = torch.full((batch, groups, SIZE), torch.inf, dtype=z.dtype, device=device)
    personal = z.clone()
    hist = []
    for k in range(STEPS):
        loss = evaluate(z)
        personal = torch.where((loss < best)[..., None], z, personal)
        best = torch.minimum(best, loss)
        score, ix = best.min(-1)
        winner = personal.gather(2, ix[:, :, None, None].expand(-1, -1, 1, 4))
        hist.append(score)
        vel = (
            (0.85 - 0.5 * k / (STEPS - 1)) * vel
            + 1.45 * random() * (personal - z)
            + 1.45 * random() * (winner - z)
        ).clip(-0.22, 0.22)
        z = (z + vel).clip(0.0, 1.0)
        if k % 5 == 4:
            weak = best.argsort(dim=-1)[:, :, -SIZE // 4 :]
            idx = weak[:, :, :, None].expand(-1, -1, -1, 4)
            probe = winner + (0.45 - 0.4 * k / STEPS) * (
                random()[:, :, : SIZE // 4] - 0.5
            )
            z.scatter_(2, idx, probe.clip(0, 1))
            vel.scatter_(2, idx, 0.0)
    theta = winner.squeeze(2).detach().cpu().numpy().reshape(count, refs, groups, 4)
    path = (
        torch.stack(hist, dim=2)
        .detach()
        .cpu()
        .numpy()
        .reshape(count, refs, groups, STEPS)
    )
    assert np.isfinite(path).all() and (np.diff(path, axis=-1) <= 1.0e-11).all()
    co = coefficients(theta)
    er = (
        np.einsum("brgf,bnrf->brgn", co, base) - truth.transpose(0, 2, 1)[:, :, None, :]
    )
    wt = weights(points // REPS)[None, None, :, :]
    val = 0.8 * np.sqrt((er**2 * wt).sum(-1)) + 0.2 * (abs(er) * wt).sum(-1)
    val[:, :, GROUPS:] += PENALTY * np.square(
        theta[:, :, GROUPS:] - PRIOR[None, :, None]
    ).sum(-1)
    np.testing.assert_allclose(val, path[:, :, :, -1], atol=1.0e-10, rtol=0)
    return theta, path


def get_cases():
    _, d = read()
    return plans(d)


def run(device, batch, shard, count):
    TARGET.mkdir(exist_ok=True, parents=True)
    jobs = get_cases()
    wanted = list(range(shard, len(jobs), count))
    by_size = defaultdict(list)
    for i in wanted:
        by_size[len(jobs[i][3])].append(i)
    theta = np.empty((len(jobs), len(VERSIONS), 2 * GROUPS, 4))
    log = np.empty((len(jobs), len(VERSIONS), 2 * GROUPS, STEPS))
    signature = stamp()
    start = time.monotonic()
    for size, ids in by_size.items():
        for j in range(0, len(ids), batch):
            subset = ids[j : j + batch]
            items = []
            obs = []
            for i in subset:
                *_, t, v = jobs[i]
                with np.load(BASIS / f"{i:03}.npz") as f:
                    assert (
                        f["stamp"] == signature
                        and np.array_equal(f["t"], t)
                        and np.array_equal(f["v"], v)
                    )
                    items.append(
                        bases(f["inner"]).reshape(REPS * size, len(VERSIONS), 8)
                    )
                    obs.append(f["targets"].reshape(REPS * size, len(VERSIONS)))
            theta[subset], log[subset] = optimize(
                np.array(items), np.array(obs), device
            )
        print(
            "training size",
            size,
            "jobs",
            len(ids),
            "elapsed",
            round(time.monotonic() - start, 2),
        )
    np.savez_compressed(
        TARGET / f"progress_{shard}_{count}.npz",
        theta=theta[wanted],
        path=log[wanted],
        indexes=wanted,
    )
    write(
        TARGET / f"worker_{shard}.json",
        {
            "shards": count,
            "tasks": len(wanted),
            "time": time.monotonic() - start,
            "code": signature,
            "device": device,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "peak_MiB": torch.cuda.max_memory_allocated() // 2**20
            if device == "cuda"
            else 0,
        },
    )


def summarize(count):
    raw, d = read()
    jobs = plans(d)
    theta = np.empty((len(jobs), len(VERSIONS), 2 * GROUPS, 4))
    path = np.empty((len(jobs), len(VERSIONS), 2 * GROUPS, STEPS))
    ids = []
    for i in range(count):
        with np.load(TARGET / f"progress_{i}_{count}.npz") as pack:
            ix = pack["indexes"]
            ids.extend(ix)
            theta[ix] = pack["theta"]
            path[ix] = pack["path"]
    assert sorted(ids) == list(range(len(jobs)))
    assert (
        np.isfinite(path).all()
        and (np.diff(path, axis=3) <= 1e-11).all()
        and np.all((theta >= 0) & (theta <= 1))
    )
    pred = []
    params = []
    for i, (suite, r, k, t, v) in enumerate(jobs):
        if len(v):
            with np.load(BASIS / f"{i:03}.npz") as pack:
                assert np.array_equal(pack["t"], t) and np.array_equal(pack["v"], v)
                q = bases(pack["outer"])
        methods = {}
        for variant, a in [
            ("plain", theta[i, :, :GROUPS]),
            ("regular", theta[i, :, GROUPS:]),
            ("centre", PRIOR[:, None, :]),
        ]:
            w = coefficients(a).mean(1)
            for j, ref in enumerate(VERSIONS):
                name = f"{variant}_{ref}"
                if len(v):
                    methods[name] = q[:, j] @ w[j]
                params.append(
                    {
                        "suite": suite,
                        "split": i,
                        "model": name,
                        "response": ref,
                        "processed": RESPONSE[j],
                        **{f"w{h}": z for h, z in enumerate(w[j])},
                    }
                )
        if len(v):
            pred.append(pd.DataFrame(methods))
    ref = references(d, jobs)
    estimates = pd.concat(pred, ignore_index=True)
    result = pd.concat([ref, estimates], axis=1)
    csv(result, TARGET / "predictions.csv.gz")
    csv(pd.DataFrame(params), TARGET / "coefficients.csv")
    desc = pd.DataFrame(
        {
            "model": estimates.columns,
            "objective": [k.split("_", 1)[1] for k in estimates.columns],
        }
    )
    tab = summary(raw, ref, estimates.to_numpy(), desc)
    csv(tab, TARGET / "metrics.csv")
    focus = tab[
        (tab.reference == tab.objective) & tab.suite.isin(["five", "three_e", "replay"])
    ]
    print(
        focus[["suite", "model", "rmse", "mae", "r2"]].round(5).to_string(index=False)
    )
    write(
        TARGET / "configuration.json",
        {
            "seed": SEED,
            "groups": GROUPS,
            "particles": SIZE,
            "steps": STEPS,
            "penalty": PENALTY,
            "shards": count,
            "tasks": len(jobs),
            "eval": int(path.size * SIZE),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--cpu", action="store_true")
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--count", type=int, default=1)
    cli.add_argument("--batch", type=int, default=8)
    cli.add_argument("--phase", choices=["run", "summarize", "both"], default="both")
    args = cli.parse_args()
    assert 0 <= args.shard < args.count
    if args.phase != "summarize":
        dev = device_config(args.cpu)
        run(dev, args.batch if dev == "cuda" else 1, args.shard, args.count)
    if args.phase != "run":
        summarize(args.count)
