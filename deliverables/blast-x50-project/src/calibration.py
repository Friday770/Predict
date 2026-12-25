"""Compare unseen-E forecasts and paired few-shot within-E calibration on real rows."""

import argparse
from time import monotonic

import numpy as np
import pandas as pd
import torch

from bench import base
from common import RES, arrays, features, load, scores
from fit import device_setup
from recipe import PRIOR, learn, verify_inputs
from weighted import CENTER, predict, predict_members, training

DEST = RES / "exploratory" / "calibration"
COLUMNS = ["local", "xgb", "equal", "mean"]
K = [0, 1, 2, 3, 5]
ROUNDS = 6


def fit(train, test, device):
    assert set(train.group).isdisjoint(test.group)
    x, y = arrays(train)
    v = arrays(test)[0]
    m, _, _ = learn(train, device)
    p = predict(m, v)
    g = (
        base("paper")
        .fit(features(x, "phys"), y)
        .predict(features(v, "phys"))
        .astype(float)
    )
    q = np.stack([CENTER, CENTER])
    q[0, 9] = 0
    a, b = predict_members(training(x, y, train.n.to_numpy(), q, PRIOR), v)
    table = test[["group", "members", "source", "e_gpa", "x50_m"]].copy()
    table["local"] = p
    table["xgb"] = g
    table["equal"] = (g + a + b) / 3
    table["mean"] = y.mean()
    return table


def collect_level(d, e, device):
    ids = d.group[d.e_gpa == e].to_numpy()
    base_idx = d.group[d.e_gpa != e].to_numpy()
    assert len(ids) + len(base_idx) == 98 and np.array_equal(d.group, d.index)
    initial = fit(d.loc[base_idx], d.loc[ids], device)
    if len(ids) <= max(K):
        return initial, None
    rng = np.random.default_rng(72701 + int(100 * e))
    rows = []
    for r in range(ROUNDS):
        order = rng.permutation(ids)
        for shift in range(len(ids)):
            seq = np.roll(order, shift)
            v = seq[max(K) :]
            for k in K:
                t = np.r_[base_idx, seq[:k]]
                if not k:
                    frame = initial.loc[v].copy()
                else:
                    frame = fit(d.loc[np.sort(t)], d.loc[v], device)
                frame["draw"] = r
                frame["shift"] = shift
                frame["k"] = k
                frame["support"] = "|".join(map(str, seq[:k]))
                assert len(v) == len(ids) - 5 and not np.isin(v, t).any()
                rows.append(frame)
    return initial, pd.concat(rows, ignore_index=True)


def pooled_scores(d, col):
    # Give every unique test condition unit mass, even across different E sizes.
    err = d[col] - d.x50_m
    obs = (
        d.assign(sq=err**2, ab=err.abs())
        .groupby("group")
        .agg(sq=("sq", "mean"), ab=("ab", "mean"), truth=("x50_m", "first"))
    )
    mse = obs.sq.mean()
    return {
        "n": len(obs),
        "rmse": mse**0.5,
        "mae": obs.ab.mean(),
        "r2": 1 - mse / obs.truth.var(ddof=0),
    }


def summarize(zero, paired):
    assert len(zero) == 98 and zero.group.nunique() == 98
    assert paired.groupby(["draw", "shift", "group"]).k.nunique().eq(len(K)).all()
    assert not paired.duplicated(["draw", "shift", "group", "k"]).any()
    assert paired.group.nunique() == 96
    result = []
    for model in COLUMNS:
        result.append(
            {
                "study": "unseen_e",
                "k": 0,
                "model": model,
                "n": 98,
                **scores(zero.x50_m, zero[model]),
            }
        )
        for k, z in paired.groupby("k"):
            result.append(
                {"study": "matched", "k": k, "model": model, **pooled_scores(z, model)}
            )
        a = paired[paired.k == 0].groupby("group")[model].mean()
        np.testing.assert_allclose(a, zero.set_index("group").loc[a.index, model])
    table = pd.DataFrame(result)
    table.to_csv(DEST / "metrics.csv", index=False)
    bylevel = []
    for (e, k), z in paired.groupby(["e_gpa", "k"]):
        for col in COLUMNS:
            bylevel.append({"e_gpa": e, "k": k, "model": col, **pooled_scores(z, col)})
    pd.DataFrame(bylevel).to_csv(DEST / "by_e.csv", index=False)
    print(table.round(6).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    opts = ap.parse_args()
    verify_inputs()
    device = device_setup(opts.cpu)
    d = load(False)
    cache = DEST / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    zero = []
    paired = []
    start = monotonic()
    for e in sorted(d.e_gpa.unique()):
        target = cache / f"{e:.2f}.csv.gz"
        if not target.exists():
            a, b = collect_level(d, e, device)
            a = a.assign(k=0, shift=-1, draw=-1, support="")
            full = pd.concat([a, b], ignore_index=True) if b is not None else a
            tmp = target.with_suffix(".tmp.gz")
            full.to_csv(tmp, index=False)
            tmp.replace(target)
        frame = pd.read_csv(target, keep_default_na=False)
        zero.append(frame[frame["draw"] == -1])
        sub = frame[frame["draw"] >= 0]
        if len(sub):
            paired.append(sub)
        print(
            "E", e, "observations", len(frame), "elapsed", round(monotonic() - start, 1)
        )
    baseline = pd.concat(zero, ignore_index=True).sort_values("group")
    sim = pd.concat(paired, ignore_index=True)
    baseline.to_csv(DEST / "unseen_e.csv", index=False)
    sim.to_csv(DEST / "paired_predictions.csv.gz", index=False)
    summarize(baseline, sim)
    if device == "cuda":
        print("peak MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
