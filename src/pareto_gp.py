"""Nested NSGA-II, fold-disjoint GP training with resumable GPU shards."""

import argparse
import hashlib
import os
from time import monotonic

import numpy as np
import pandas as pd
import torch

from common import ROOT, arrays, load, write_json
from extra_folds import OUT, paired, reference, save_results, tasks
from fit import device_setup
from gp_evaluator import check, evaluator
from nsga import MAX_ROUNDS, PENALTY, SEED, SIZE, optimize
from recipe import verify_inputs
from src.hier_gp import DIM, NAMES, decode, fit, predict

DEST = OUT / "hier_gp"
SET_NAMES = ("center", "sobol", "sobol16", "nsga16", "pareto")
FIELDS = [
    "generation",
    "best",
    "best_rmse_penalized",
    "best_mae_penalized",
    "front_size",
    "stall",
]


def digest():
    h = hashlib.sha256()
    for name in ["pareto_gp", "nsga", "hier_gp", "gp_evaluator", "extra_folds"]:
        h.update((ROOT / "src" / (name + ".py")).read_bytes())
    return h.hexdigest()


def cases(d):
    return [*tasks(d), ("full", 0, 0, np.arange(len(d)), np.array([], int))]


def train_one(d, i, task, device, stamp):
    path = DEST / "cache" / f"{i:03}.npz"
    _name, _r, _j, t, v = task
    if path.exists():
        with np.load(path) as m:
            if (
                m["stamp"] == stamp
                and np.array_equal(m["t"], t)
                and np.array_equal(m["v"], v)
            ):
                return
    assert not set(t) & set(v)
    a = d.iloc[t]
    x, y = arrays(a)
    test = arrays(d.iloc[v])[0]
    sets, log, initial, obj, pop = optimize(DIM, evaluator(a, device))
    out = {}
    for key, z in sets.items():
        out["z_" + key] = z
        if len(v):
            model = fit(x, y, a.n.to_numpy(), z)
            out[key] = predict(model, test)
    assert np.isfinite(log).all() and np.isfinite(obj).all()
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, stamp=stamp, t=t, v=v, log=log, initial=initial, obj=obj, pop=pop, **out
    )
    tmp.replace(path)


def work(d, k, count, cpu):
    device = device_setup(cpu)
    stamp = digest()
    jobs = cases(d)
    err = check(load(), device)
    print("direct LOO discrepancy", err)
    start = monotonic()
    ids = list(range(k, len(jobs), count))
    for idx, i in enumerate(ids):
        train_one(d, i, jobs[i], device, stamp)
        if idx % 10 == 0 or idx == len(ids) - 1:
            print(
                k,
                "completed",
                idx + 1,
                "of",
                len(ids),
                "elapsed",
                round(monotonic() - start, 1),
            )
    write_json(
        DEST / f"worker_{k}.json",
        {
            "device": device,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "shards": count,
            "max_loo_gap": err,
            "stamp": stamp,
            "jobs": ids,
            "peak_MiB": torch.cuda.max_memory_allocated() // 2**20
            if device == "cuda"
            else 0,
        },
    )


def summarize(d):
    stamp = digest()
    parts = []
    stats = []
    means = []
    for i, (name, r, fold, t, v) in enumerate(cases(d)):
        path = DEST / "cache" / f"{i:03}.npz"
        with np.load(path) as m:
            assert (
                m["stamp"] == stamp
                and np.array_equal(m["t"], t)
                and np.array_equal(m["v"], v)
            )
            h = pd.DataFrame(m["log"], columns=FIELDS)
            h["split_id"] = i
            h["suite"] = name
            stats.append(h)
            for key in SET_NAMES:
                z = m["z_" + key]
                means.append(
                    {
                        "suite": name,
                        "split_id": i,
                        "method": key,
                        "n_sets": len(z),
                        **{n: float(val.mean()) for n, val in zip(NAMES, decode(z))},
                    }
                )
            if not len(v):
                continue
            z = paired(d, name, r, t, v)
            z["split_id"] = i
            for key in SET_NAMES:
                z[key] = m[key]
            parts.append(z)
    data = (
        pd.concat(parts)
        .sort_values(["suite", "repeat", "group"])
        .reset_index(drop=True)
    )
    old = pd.read_csv(OUT / "forests" / "predictions.csv")
    np.testing.assert_array_equal(
        old[["suite", "group", "repeat", "split_id"]],
        data[["suite", "group", "repeat", "split_id"]],
    )
    np.testing.assert_allclose(old.x50_m, data.x50_m)
    np.testing.assert_allclose(old.local, reference().local)
    data[["equal", "local", "xgb"]] = old[["equal", "local", "xgb"]]
    keys = ["equal", "local", "xgb", *SET_NAMES]
    for key in SET_NAMES:
        data[key + "_mix"] = (data[key] + data.equal) / 2
        keys.append(key + "_mix")
    pd.concat(stats, ignore_index=True).to_csv(DEST / "history.csv", index=False)
    pd.DataFrame(means).to_csv(DEST / "hyperparameters.csv", index=False)
    write_json(
        DEST / "configuration.json",
        {
            "seed": SEED,
            "population": SIZE,
            "max_rounds": MAX_ROUNDS,
            "penalty": PENALTY,
            "coords": NAMES,
            "source": stamp,
        },
    )
    save_results(DEST, data, keys)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--phase", choices=["fit", "summarize", "both"], default="both")
    opt = p.parse_args()
    assert 0 <= opt.index < opt.shards
    verify_inputs()
    (DEST / "cache").mkdir(parents=True, exist_ok=True)
    table = load(False)
    if opt.phase != "summarize":
        work(table, opt.index, opt.shards, opt.cpu)
    if opt.phase != "fit":
        summarize(table)
