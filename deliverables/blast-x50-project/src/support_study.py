"""Replay small calibration sets, keeping the same 96 targets across methods."""

import argparse
import hashlib
import os
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from time import monotonic

import numpy as np
import pandas as pd
import torch

from bench import base
from calibration import DEST as PREVIOUS
from calibration import K, pooled_scores
from common import ROOT, arrays, features, load, write_json
from extra_folds import OUT
from fit import device_setup
from material_basis import RHO, code_hash
from material_eval import coordinates
from material_fit import prediction_basis
from material_search import surface
from recipe import PRIOR, verify_inputs
from src.material import predict
from weighted import CENTER, distances, predict_members, training

DEST = OUT / "support"
CACHE = DEST / "cache"


def make_plan(d):
    x = arrays(d)[0]
    q = CENTER
    dist = distances(x, x) @ np.r_[q[:4] ** -2, q[4] ** 2, 1]
    old = pd.read_csv(PREVIOUS / "paired_predictions.csv.gz", keep_default_na=False)
    old["policy"] = "random"
    more = []
    for i in sorted(old.group.unique()):
        others = np.flatnonzero((x[:, 6] == x[i, 6]) & (np.arange(len(d)) != i))
        close = others[np.argsort(dist[i, others], kind="stable")]
        pool = np.log1p(dist[np.ix_(others, others)])
        used = []
        near = np.full(len(others), np.inf)
        for _ in range(max(K)):
            score = np.minimum(near[:, None], pool).sum(0)
            score[used] = np.inf
            j = score.argmin()
            near = np.minimum(near, pool[:, j])
            used.append(j)
        for policy, order in [("nearest", close), ("cover", others[used])]:
            for k in K:
                more.append(
                    {
                        "group": i,
                        "k": k,
                        "support": "|".join(map(str, order[:k])),
                        "draw": -1,
                        "shift": -1,
                        "policy": policy,
                    }
                )
    cols = ["group", "policy", "draw", "shift", "k", "support"]
    frame = pd.concat([old[cols], pd.DataFrame(more)[cols]], ignore_index=True)
    train_ids = {}
    tasks = []
    index = []
    for row in frame.itertuples():
        mask = x[:, 6] != x[row.group, 6]
        extra = [int(z) for z in row.support.split("|") if z]
        assert len(set(extra)) == len(extra) == row.k
        assert not mask[extra].any()
        mask[extra] = True
        assert not mask[row.group]
        key = tuple(np.flatnonzero(mask))
        if key not in train_ids:
            train_ids[key] = len(tasks)
            tasks.append((np.flatnonzero(mask), np.flatnonzero(~mask)))
        index.append(train_ids[key])
    frame["split_id"] = index
    return frame, tasks


def fingerprint():
    h = hashlib.sha256(code_hash().encode())
    for a in ["material_fit", "support_study", "material_eval", "material_search"]:
        h.update((ROOT / "src" / (a + ".py")).read_bytes())
    return h.hexdigest()


def compute(arg):
    i, t, v, stamp = arg
    path = CACHE / f"{i:04}.npz"
    if path.exists():
        with np.load(path) as a:
            if (
                a["code"] == stamp
                and np.array_equal(t, a["t"])
                and np.array_equal(v, a["v"])
            ):
                return None
    d = load(False)
    x, y = arrays(d)
    dtrain = d.iloc[t]
    g = (
        base("paper")
        .fit(features(x[t], "phys"), y[t])
        .predict(features(x[v], "phys"))
        .astype(float)
    )
    return i, g, prediction_basis(dtrain)


def finish(batch, d, jobs, device, stamp):
    x, y = arrays(d)
    arr = np.stack([a[2] for a in batch])
    train_y = np.stack([y[jobs[a[0]][0]] for a in batch])
    loss = surface(arr, train_y, device)
    for j, (i, g, p) in enumerate(batch):
        t, v = jobs[i]
        pars = coordinates(loss[j])
        u, b = pars["material"]
        err = (
            (1 - RHO[b]) * p[0, u]
            + RHO[b] * p[1, u]
            - np.tile(y[t], p.shape[-1] // len(t))
        )
        check = 0.8 * np.sqrt((err**2).mean()) + 0.2 * np.abs(err).mean()
        np.testing.assert_allclose(check, loss[j, u, b], rtol=0, atol=1e-11)
        m = training(x[t], y[t], d.n.to_numpy()[t], CENTER, PRIOR)
        chosen = predict(m, x[v], g, RHO[u], RHO[b])
        fixed = predict(m, x[v], g, 0.65, 0.0)
        q = np.stack([CENTER, CENTER])
        q[0, 9] = 0.0
        c, l = predict_members({**m, "q": q}, x[v])
        equal = (c + l + g) / 3
        file = CACHE / f"{i:04}.npz"
        tmp = file.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            t=t,
            v=v,
            code=stamp,
            material=chosen,
            fixed=fixed,
            equal=equal,
            xgb=g,
            rho=RHO[u],
            blend=RHO[b],
            inner=check,
        )
        tmp.replace(file)


def work(d, jobs, workers, batch, cpu):
    # Start CPU workers before creating a CUDA context in the parent.
    stamp = fingerprint()
    todo = iter(sorted(range(len(jobs)), key=lambda i: len(jobs[i][0])))
    start = monotonic()
    with ProcessPoolExecutor(workers) as pool:
        pending = set()

        def enqueue():
            i = next(todo, None)
            if i is not None:
                pending.add(pool.submit(compute, (i, *jobs[i], stamp)))

        for _ in range(2 * workers):
            enqueue()
        device = device_setup(cpu)
        chunk = batch if device == "cuda" else 1
        staged = defaultdict(list)
        done = 0
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                enqueue()
                answer = future.result()
                if answer is not None:
                    size = len(jobs[answer[0]][0])
                    staged[size].append(answer)
                    if len(staged[size]) == chunk:
                        finish(staged.pop(size), d, jobs, device, stamp)
                done += 1
                if done % 100 == 0:
                    print(
                        done, "of", len(jobs), "elapsed", round(monotonic() - start, 2)
                    )
        for tail in staged.values():
            finish(tail, d, jobs, device, stamp)
    print("complete", len(jobs), round(monotonic() - start, 2))
    write_json(
        DEST / "configuration.json",
        {
            "jobs": len(jobs),
            "code": stamp,
            "device": device,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "peak_MiB": torch.cuda.max_memory_allocated() // 2**20
            if device == "cuda"
            else 0,
            "workers": workers,
            "batch": chunk,
        },
    )


def summarize(d, frame, jobs):
    parts = []
    stamp = fingerprint()
    for i, (t, v) in enumerate(jobs):
        with np.load(CACHE / f"{i:04}.npz") as a:
            assert (
                a["code"] == stamp
                and np.array_equal(a["t"], t)
                and np.array_equal(a["v"], v)
            )
            out = d.iloc[v][["group", "members", "e_gpa", "x50_m"]].copy()
            out["split_id"] = i
            for name in ["rho", "blend", "inner", "material", "fixed", "xgb", "equal"]:
                out[name] = a[name]
        parts.append(out)
    pred = frame.merge(
        pd.concat(parts), on=["split_id", "group"], validate="many_to_one"
    )
    assert len(pred) == len(frame)
    base = pd.read_csv(PREVIOUS / "paired_predictions.csv.gz", keep_default_na=False)
    a = pred.loc[pred.policy == "random"]
    for name in ["group", "k", "shift", "draw", "x50_m", "xgb", "equal"]:
        np.testing.assert_allclose(a[name], base[name], atol=1e-10, rtol=0)
    assert pred.groupby(["policy", "k"]).group.nunique().eq(96).all()
    assert pred[pred.k == 0].groupby("group").material.nunique().eq(1).all()
    pred.to_csv(
        DEST / "predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    rows = []
    grouped = []
    for (policy, k), z in pred.groupby(["policy", "k"]):
        for method in ["material", "fixed", "xgb", "equal"]:
            rows.append(
                {"policy": policy, "k": k, "model": method, **pooled_scores(z, method)}
            )
            for e, h in z.groupby("e_gpa"):
                grouped.append(
                    {
                        "policy": policy,
                        "k": k,
                        "model": method,
                        "e_gpa": e,
                        **pooled_scores(h, method),
                    }
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(DEST / "metrics.csv", index=False)
    pd.DataFrame(grouped).to_csv(DEST / "by_e.csv", index=False)
    print(tab.query("model=='material'").round(6).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--summary", action="store_true")
    opt = ap.parse_args()
    verify_inputs()
    CACHE.mkdir(exist_ok=True, parents=True)
    data = load(False)
    frame, jobs = make_plan(data)
    print("calibration tasks", len(jobs))
    if not opt.summary:
        work(data, jobs, opt.workers, opt.batch, opt.cpu)
    summarize(data, frame, jobs)
