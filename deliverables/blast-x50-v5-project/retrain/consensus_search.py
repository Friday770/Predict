"""Nested learning of weight on triple-wise robust X50. Training and test pools are disjoint."""

import argparse
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from retrain.base import arr, csv, read, scores, write
from retrain.batch_mix import coefs, predict_parts
from retrain.consensus import labels
from retrain.consensus_eval import DEST, FIXED, cases
from retrain.crossfit import REPS, inner_plan
from retrain.methods import booster, six

ORIGIN = np.array([0.70, 0.50, 0.0, 0.0, 0.20, 0.20, 0.0])
PENALTIES = [0.005, 0.020]
CACHE = DEST / "inner"


def make(x, y, n, v):
    adjusted = labels(x, y, n)[0]["consensus"]
    tx = six(x)
    tv = six(v)
    arr = []
    for b in [y, adjusted]:
        tree = booster().fit(tx, b).predict(tv).astype(float)
        arr.append(predict_parts(x, b, n, v, tree))
    return np.column_stack(arr)


def fold_type(suite):
    return "three_e" if suite in ("random", "spread", "range", "full") else suite


def configs(x, y, n, d):
    return [*cases(x, y, n, d), ("full", 0, 0, np.arange(len(x)), np.array([], int))]


def run_task(job):
    i, mode, t, v, x, y, n, q = job
    z = np.empty((REPS, len(t), 14))
    ref = np.empty((REPS, len(t)))
    seen = np.zeros((REPS, len(t)), int)
    count = 0
    for r, a, b in inner_plan(x[:, 6], fold_type(mode)):
        assert not set(a) & set(b)
        z[r, b] = make(x[a], y[a], n[a], x[b])
        ref[r, b] = labels(x[b], y[b], n[b])[0]["consensus"]
        seen[r, b] += 1
        count += 1
    assert np.all(seen == 1) and np.isfinite(z).all()
    test = make(x, y, n, q) if len(v) else np.empty((0, 14))
    path = CACHE / f"{i:03}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, train=t, test=v, inner=z, ref=ref, outer=test)
    tmp.replace(path)
    return 2 * (count + int(bool(len(v))))


def prepare(workers):
    CACHE.mkdir(exist_ok=True, parents=True)
    _, d = read()
    x, y, n, _ = arr(d)
    jobs = [
        (i, name, t, v, x[t], y[t], n[t], x[v])
        for i, (name, _, _, t, v) in enumerate(configs(x, y, n, d))
    ]
    start = time.monotonic()
    nf = 0
    with ProcessPoolExecutor(workers) as pool:
        for k, number in enumerate(pool.map(run_task, jobs), 1):
            nf += number
            if k % 100 == 0:
                print(k, "of", len(jobs), round(time.monotonic() - start, 2))
    write(
        CACHE / "run.json",
        {
            "jobs": len(jobs),
            "workers": workers,
            "seconds": time.monotonic() - start,
            "tree_fits": nf,
        },
    )
    print("fitted trees", nf)


def optimize(device, step=40):
    import torch

    from retrain.batch_swarm import gpu_coefficients
    from retrain.optim import N_PARTICLES, SEED, STEPS, SWARMS, solve

    _, d = read()
    x, y, n, _ = arr(d)
    jobs = configs(x, y, n, d)
    buckets = defaultdict(list)
    for i, (*_, t, v) in enumerate(jobs):
        buckets[len(t)].append(i)
    st = time.monotonic()
    theta = np.empty((len(jobs), len(PENALTIES), SWARMS, len(ORIGIN)))
    hist = np.empty((*theta.shape[:-1], STEPS))
    for length, idx in buckets.items():
        for start in range(0, len(idx), step):
            sub = idx[start : start + step]
            local = []
            ref = []
            for i in sub:
                *_, t, v = jobs[i]
                with np.load(CACHE / f"{i:03}.npz") as a:
                    assert np.array_equal(t, a["train"]) and np.array_equal(
                        v, a["test"]
                    )
                    local.append(a["inner"].reshape(length * REPS, 14))
                    ref.append(a["ref"].reshape(length * REPS))
            centre = np.tile(ORIGIN, (len(sub), 1))
            for j, pen in enumerate(PENALTIES):
                theta[sub, j], hist[sub, j] = solve(
                    np.array(local),
                    np.array(ref),
                    centre,
                    gpu_coefficients,
                    coefs,
                    device,
                    pen,
                    REPS,
                )
    np.savez_compressed(DEST / "search.npz", theta=theta, path=hist)
    write(
        DEST / "swarm_run.json",
        {
            "tasks": len(jobs),
            "seed": SEED,
            "coefficients": ORIGIN,
            "penalties": PENALTIES,
            "steps": STEPS,
            "particles": N_PARTICLES,
            "swarms": SWARMS,
            "seconds": time.monotonic() - st,
            "eval": int(hist.size * N_PARTICLES),
            "device": device,
            "gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
            "peak_mib": torch.cuda.max_memory_allocated() // 2**20
            if device == "cuda"
            else 0,
        },
    )


def summarize():
    raw, d = read()
    x, y, n, _ = arr(d)
    jobs = configs(x, y, n, d)
    with np.load(DEST / "search.npz") as pack:
        w = coefs(pack["theta"]).mean(-2)
    obs = pd.read_csv(DEST / "predictions.csv.gz")
    preds = []
    params = []
    for i, (mode, r, k, t, v) in enumerate(jobs):
        with np.load(CACHE / f"{i:03}.npz") as pack:
            a = pack["outer"]
        pair = {}
        for j, key in enumerate(["regular", "strong"]):
            pair[key] = a @ w[i, j]
            params.append(
                dict(
                    split=i,
                    suite=mode,
                    repeat=r,
                    fold=k,
                    model=key,
                    **{f"w{number}": p for number, p in enumerate(w[i, j])},
                )
            )
        pair["fixed"] = a @ FIXED
        pair["pure"] = a[:, 7]
        pair["split"] = i
        pair["group"] = v
        preds.append(pd.DataFrame(pair))
    pred = pd.concat(preds, ignore_index=True)
    np.testing.assert_array_equal(obs.group, pred.group)
    np.testing.assert_allclose(obs.consensus_mix, pred.fixed, atol=1e-12, rtol=0)
    np.testing.assert_allclose(obs.consensus_pure, pred.pure, atol=1e-12, rtol=0)
    f = pd.concat(
        [
            obs[
                [
                    "group",
                    "members",
                    "e_gpa",
                    "suite",
                    "repeat",
                    "fold",
                    "observed",
                    "robust9",
                    "consensus",
                ]
            ],
            pred.drop(columns="group"),
        ],
        axis=1,
    )
    csv(f, DEST / "swarm_predictions.csv.gz")
    csv(pd.DataFrame(params), DEST / "weights.csv")
    rows = []
    log = []
    for mode, z in f.groupby("suite"):
        event = z.merge(raw[["group", "x50_m"]], on="group")
        for model in ["fixed", "pure", "regular", "strong"]:
            for ref in ["observed", "event", "consensus", "robust9"]:
                a, field = (event, "x50_m") if ref == "event" else (z, ref)
                rows.append(
                    dict(
                        suite=mode,
                        reference=ref,
                        model=model,
                        n=len(a),
                        **scores(a[field], a[model]),
                    )
                )
                for rep, g in a.groupby("repeat"):
                    log.append(
                        dict(
                            suite=mode,
                            repeat=rep,
                            reference=ref,
                            model=model,
                            n=len(g),
                            **scores(g[field], g[model]),
                        )
                    )
    stat = pd.DataFrame(rows)
    csv(stat, DEST / "swarm_metrics.csv")
    csv(pd.DataFrame(log), DEST / "swarm_rounds.csv")
    print(
        stat.query(
            "reference=='consensus' and suite in ['spread','range','random','replay','five']"
        )
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=24)
    cli.add_argument(
        "--phase", choices=["prepare", "search", "report", "all"], default="all"
    )
    cli.add_argument("--cpu", action="store_true")
    args = cli.parse_args()
    if args.phase in ["prepare", "all"]:
        prepare(args.workers)
    if args.phase in ["search", "all"]:
        from retrain.pso import device_config

        dev = device_config(args.cpu)
        optimize(dev, 40 if dev == "cuda" else 2)
    if args.phase != "prepare":
        summarize()
