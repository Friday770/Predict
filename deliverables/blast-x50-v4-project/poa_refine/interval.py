"""Refit both residual distributions from scratch for each new predictor."""

import argparse
import os
from time import monotonic

import numpy as np
import pandas as pd

from poa_typical.base import config, csv, data, digest, transform, write
from poa_typical.distribution import KAPPAS, QCOLS, TAU, combine, correct, features, wis
from poa_typical.interval import (
    SEED,
    SPACE,
    STARTUP,
    TRIALS,
    Block,
    raw_quant,
    train,
    tune,
)
from poa_typical.point import fit_point, matrix, run

from .base import MODELS, OUT, arrays, inner_sets, select, tasks
from .bounded import LIMITS, response
from .engine import estimate, tree_keys
from .final_model import WEIGHTS
from .learner import POINT

INTERVAL = OUT / "interval"


def means(mod, kind, arr, q):
    return estimate(mod, kind, arr, q)


def target(ids, which):
    raw, _d, _x, _y, _n = data()
    if which == "event":
        obs = raw.loc[raw.group.isin(ids)]
        pos = np.searchsorted(ids, obs.group.to_numpy())
        np.testing.assert_array_equal(ids[pos], obs.group)
        return pos, obs.x50_m.to_numpy()
    return np.arange(len(ids)), arrays(ids)[3]


def build(kind, which, t, v, p, r, k, outer=False):
    ar = arrays(t)
    x = ar[0]
    label = response(ar) if kind in LIMITS else ar[4]
    mod = {
        name: fit_point(matrix(transform(x), label), p[name])
        for name in tree_keys(kind)
    }
    pos, y = target(t, which)
    # Replicates share a condition and its augmented inputs, never duplicate a graph node.
    generator = np.random.default_rng(114003 + (r + 1) * 10 + k + 1)
    u = generator.uniform(0.98, 1.02, (2, len(x), 5))
    aug = [x]
    for factor in u:
        copy = x.copy()
        copy[:, [0, 1, 3, 4, 5]] *= factor
        np.testing.assert_array_equal(copy[:, 6], x[:, 6])
        aug.append(copy)
    forecasts = [means(mod, kind, ar, q) for q in aug]
    mu = np.concatenate([f[pos] for f in forecasts])
    feat = features(np.vstack([transform(q)[pos] for q in aug]), mu)
    if not outer:
        loc, expected = target(v, which)
        ids = v[loc]
        z = transform(data()[2][ids])
        score = means(mod, kind, ar, data()[2][v])[loc]
    else:
        expected = None
        ids = np.arange(len(data()[2]))
        z = transform(data()[2])
        score = np.zeros(len(ids))
        score[t] = forecasts[0]
        if len(v):
            score[v] = means(mod, kind, ar, data()[2][v])
    return Block(
        feat,
        np.tile(y, 3) - mu,
        mu,
        score,
        features(z, score),
        expected,
        ids,
        len(pos),
        False,
        r,
        k,
    )


def job(spec):
    key, kind, which, redo = spec
    folder = INTERVAL / kind / which / key
    folder.mkdir(parents=True, exist_ok=True)
    first = POINT / kind / key
    dest = folder / "best.json"
    if dest.exists() and not redo:
        return key, kind, which, "cached"
    start = monotonic()
    t, v = tasks()[key]
    first_parts = {
        part: config(POINT / part / key / "best.json") for part in tree_keys(kind)
    }
    for pinfo in first_parts.values():
        np.testing.assert_array_equal(t, pinfo["inner_group_ids"])
    p = {part: info["params"] for part, info in first_parts.items()}
    groups = [build(kind, which, a, b, p, r, k) for r, k, a, b in inner_sets(key)]
    if which == "typical" and kind != "guarded":
        old = pd.read_csv(first / "inner.csv.gz")
        np.testing.assert_allclose(
            np.concatenate([b.mu for b in groups]), old.prediction, rtol=0, atol=1.0e-12
        )
        np.testing.assert_allclose(
            np.concatenate([b.ynew for b in groups]),
            old.reference,
            rtol=0,
            atol=1.0e-12,
        )
    trial = pd.DataFrame(tune(groups, "rq" if which == "typical" else "actual"))
    trial["running_wis"] = trial.WIS.cummin()
    csv(trial, folder / "trials.csv")
    win = trial.to_dict("records")[int(trial.WIS.argmin())]
    cfg = {k: win[k] for k in [*SPACE, "kappa"]}
    rows = []
    for b in groups:
        q = correct(raw_quant(b, cfg), cfg["kappa"])
        df = pd.DataFrame(q, columns=QCOLS).assign(
            repeat=b.r, fold=b.k, group=b.ids, mu=b.mu, reference=b.ynew
        )
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    assert (
        abs(wis(df.reference.to_numpy(), df[QCOLS].to_numpy()).mean() - win["WIS"])
        < 1.0e-12
    )
    csv(df, folder / "inner.csv.gz")
    block = build(kind, which, t, v, p, -1, -1, True)
    pre = pd.read_csv(POINT / tree_keys(kind)[0] / key / "pred.csv")
    if kind != "guarded":
        np.testing.assert_allclose(block.mu, pre.prediction, rtol=0, atol=1.0e-12)
    export = MODELS / key / kind / which if key in ("fixed", "full") else None
    aa, emp = train(block, cfg, export)
    before = combine(block.mu, aa, emp, cfg["beta"], cfg["omega"])
    pq = correct(before, cfg["kappa"])
    assert (
        np.isfinite(pq).all() and (np.diff(pq, axis=1) >= 0.0).all() and pq.min() >= 0.0
    )
    out = pd.DataFrame(pq, columns=QCOLS).assign(
        group=block.ids, role=pre.role, mu=block.mu
    )
    csv(out, folder / "pred.csv.gz")
    spent = monotonic() - start
    write(
        dest,
        {
            "task": key,
            "first": kind,
            "response": which,
            "seed": SEED,
            "trials": TRIALS,
            "startup": STARTUP,
            "train_ids": t,
            "train_N": block.n,
            "augmented_N": block.n * (3 if cfg["jitter"] else 1),
            "winner": win["trial"],
            "inner_wis": win["WIS"],
            "parameters": cfg,
            "trial_sha256": digest(folder / "trials.csv"),
            "tree_sha256": pinfo["trace_sha256"]
            if kind != "guarded"
            else {m: u["trace_sha256"] for m, u in first_parts.items()},
            "seconds": spent,
        },
    )
    return key, kind, which, round(spent, 2), round(win["WIS"], 6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kinds", nargs="+", default=list(WEIGHTS))
    parser.add_argument("--suites", nargs="+", default=["fixed", "full", "cv"])
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--redo", action="store_true")
    parser.add_argument(
        "--ready", action="store_true", help="Only handle completed tree searches"
    )
    a = parser.parse_args()
    space = INTERVAL / f".space-{os.getpid()}.json"
    write(
        space,
        {
            "space": SPACE,
            "trials": TRIALS,
            "startup": STARTUP,
            "seed": SEED,
            "tau": TAU,
            "kappa": KAPPAS,
        },
    )
    space.replace(INTERVAL / "space.json")
    todo = [
        (key, kind, which, a.redo)
        for key in select(a.suites)
        for kind in a.kinds
        if not a.ready
        or all((POINT / name / key / "best.json").is_file() for name in tree_keys(kind))
        for which in ["typical", "event"]
    ]
    run(todo, job, a.workers)


if __name__ == "__main__":
    main()
