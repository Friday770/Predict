"""GPU tuning of the factor mixture on the inner folds only."""

import argparse
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from retrain.base import arr, csv, plans, read, write
from retrain.crossfit import REPS
from retrain.factors import DEST, signature
from retrain.metrics import references, summary
from retrain.optim import N_PARTICLES, SEED, STEPS, SWARMS, solve
from retrain.power import ANCHOR, weights
from retrain.pso import device_config

PENALTIES = {"free": 0.0, "regular": 0.005, "strong": 0.02}


def encode(z):
    w = torch.ones_like(z[..., :1])
    for a in z.unbind(-1):
        q = torch.stack([1 - a, a], -1)
        w = (w[..., None] * q[..., None, :]).reshape(*w.shape[:-1], -1)
    return w


def run(device, batch):
    _raw, d = read()
    _, y, _, _ = arr(d)
    jobs = plans(d)
    st = time.monotonic()
    group = defaultdict(list)
    output = np.empty((len(jobs), len(PENALTIES), SWARMS, len(ANCHOR)))
    path = np.empty((*output.shape[:-1], STEPS))
    expected = signature()
    for i, (*_, t, v) in enumerate(jobs):
        group[len(t)].append(i)
    for n, ids in group.items():
        for offset in range(0, len(ids), batch):
            subset = ids[offset : offset + batch]
            x = []
            z = []
            for i in subset:
                *_, t, v = jobs[i]
                with np.load(DEST / f"{i:03}.npz") as f:
                    assert (
                        f["sign"] == expected
                        and np.array_equal(t, f["train"])
                        and np.array_equal(v, f["test"])
                    )
                    x.append(f["inner"].reshape(REPS * n, -1))
                    z.append(np.tile(y[t], REPS))
            for k, pen in enumerate(PENALTIES.values()):
                output[subset, k], path[subset, k] = solve(
                    np.array(x),
                    np.array(z),
                    np.tile(ANCHOR, (len(subset), 1)),
                    encode,
                    weights,
                    device,
                    pen,
                    REPS,
                )
        print(
            "training size",
            n,
            "tasks",
            len(ids),
            "elapsed",
            round(time.monotonic() - st, 2),
        )
    np.savez_compressed(DEST / "search.npz", theta=output, path=path)
    write(
        DEST / "search.json",
        {
            "time": time.monotonic() - st,
            "penalties": PENALTIES,
            "seed": SEED,
            "steps": STEPS,
            "swarms": SWARMS,
            "particles": N_PARTICLES,
            "device": device,
            "gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
            "eval": int(path.size * N_PARTICLES),
            "peak_mib": torch.cuda.max_memory_allocated() // 2**20
            if device == "cuda"
            else 0,
        },
    )


def report():
    with np.load(DEST / "search.npz") as f:
        chosen = weights(f["theta"]).mean(-2)
    raw, d = read()
    jobs = plans(d)
    ref = references(d, jobs)
    params = []
    preds = []
    for i, (name, r, k, t, v) in enumerate(jobs):
        partition = {}
        for j, key in enumerate(PENALTIES):
            partition[key] = chosen[i, j]
        partition["centre"] = weights(ANCHOR)
        partition["lite"] = weights(np.array([1.0, 1.0, 0.0, 0.0, 0.5]))
        partition["material"] = weights(np.array([0.0, 0.0, 0.0, 1.0, 0.5]))
        for key, w in partition.items():
            params.append(
                {
                    "suite": name,
                    "split": i,
                    "model": key,
                    **{f"w{l}": a for l, a in enumerate(w)},
                }
            )
        if len(v):
            with np.load(DEST / f"{i:03}.npz") as pack:
                assert np.array_equal(pack["test"], v) and np.array_equal(
                    pack["train"], t
                )
                parts = pack["outer"]
            preds.append(pd.DataFrame({key: parts @ w for key, w in partition.items()}))
    p = pd.concat(preds, ignore_index=True)
    csv(pd.DataFrame(params), DEST / "coefficients.csv")
    csv(pd.concat([ref, p], axis=1), DEST / "predictions.csv.gz")
    metrics = summary(raw, ref, p.values, pd.DataFrame({"model": p.columns}))
    csv(metrics, DEST / "metrics.csv")
    print(
        metrics.query(
            "reference=='observed' and suite in ['five','ten','near','replay']"
        )
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--batch", type=int, default=48)
    cli.add_argument("--cpu", action="store_true")
    cli.add_argument("--report", action="store_true")
    args = cli.parse_args()
    if not args.report:
        dv = device_config(args.cpu)
        run(dv, args.batch if dv == "cuda" else 2)
    report()
