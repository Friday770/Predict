"""Replay all original 78/20 quotas and inspect label sensitivity without reselection."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from retrain.base import FIELDS, RESULTS, arr, csv, plans, read, scores, write
from retrain.clean import reduce
from retrain.components import design, material
from retrain.methods import booster, six

DEST = RESULTS / "replay"
MODELS = ["observed_xgb", "observed_material", "bounded_xgb", "bounded_material"]


def repeats(d):
    idx = np.arange(len(d))
    clusters = d.cluster.to_numpy()
    for seed in range(91000, 91200):
        rng = np.random.default_rng(seed)
        v = []
        for c in sorted(np.unique(clusters)):
            members = idx[clusters == c]
            nv = (d.split.to_numpy()[members] == "test").sum()
            v.extend(rng.choice(members, nv, replace=False))
        val = np.sort(v)
        tr = np.setdiff1d(idx, val)
        assert len(tr) == 78 and len(val) == 20 and len(set(val)) == 20
        yield seed, tr, val


def fit(x, y, n, v):
    tree = booster().fit(six(x), y)
    q = tree.predict(six(v)).astype(float)
    # Only the 500-tree column is used by material.
    return q, material(design(x, y, n, v, np.column_stack([q] * 3)))


def job(q):
    x, y, n, v = q
    b = reduce(x, y, n, "bounded")
    return np.column_stack((*fit(x, y, n, v), *fit(x, b, n, v)))


def revert(q):
    x, b, v, i, z = q
    y = b.copy()
    y[i] = z
    return booster().fit(six(x), y).predict(six(v)).astype(float)


def run(workers):
    DEST.mkdir(parents=True, exist_ok=True)
    raw, d = read()
    x, y, n, _ = arr(d)
    suite, _, _, t, v = plans(d)[-2]
    assert suite == "replay"
    parts = list(repeats(d)) + [(-1, t, v)]
    b = reduce(x[t], y[t], n[t], "bounded")
    with ProcessPoolExecutor(workers) as pool:
        res = list(pool.map(job, [(x[a], y[a], n[a], x[h]) for _, a, h in parts]))
        sensitivity = list(
            pool.map(revert, [(x[t], b, x[v], i, z) for i, z in enumerate(y[t])])
        )
    tab = []
    rows = []
    for (seed, a, h), pred in zip(parts, res):
        assert not set(a) & set(h)
        f = (
            d.iloc[h][["group", "members", *FIELDS, "n", "y"]]
            .copy()
            .rename(columns={"y": "observed"})
        )
        f["bounded"] = reduce(x[h], y[h], n[h], "bounded")
        f["seed"] = seed
        f[MODELS] = pred
        rows.append(f)
        for ref in ["observed", "bounded"]:
            for m in MODELS:
                tab.append(
                    dict(
                        seed=seed,
                        reference=ref,
                        model=m,
                        above70cm=int((y[h] > 0.70).sum()),
                        **scores(f[ref], f[m]),
                    )
                )
    a = pd.DataFrame(tab)
    rng = a[a.seed != -1]
    csv(rng, DEST / "all_200_scores.csv")
    csv(pd.concat(rows[:-1], ignore_index=True), DEST / "all_200_predictions.csv.gz")
    table = []
    for (name, ref), f in rng.groupby(["model", "reference"]):
        for col in ["rmse", "mae", "r2"]:
            r = f[col]
            cur = a.loc[
                (a.model == name) & (a.seed == -1) & (a.reference == ref), col
            ].iloc[0]
            table.append(
                {
                    "reference": ref,
                    "model": name,
                    "metric": col,
                    "replay": cur,
                    "mean": r.mean(),
                    "sd": r.std(),
                    "p10": r.quantile(0.10),
                    "median": r.median(),
                    "p90": r.quantile(0.90),
                    "at_or_better": int((r >= cur if col == "r2" else r <= cur).sum()),
                    "total": len(r),
                }
            )
    m = pd.DataFrame(table)
    csv(m, DEST / "summary_200.csv")
    g = rng[rng.reference == "observed"].pivot(
        index="seed", columns="model", values=["r2", "rmse", "mae"]
    )
    comparisons = []
    for k in ["xgb", "material"]:
        for key, direction in [("rmse", -1), ("mae", -1), ("r2", 1)]:
            diff = g[key, "bounded_" + k] - g[key, "observed_" + k]
            comparisons.append(
                {
                    "model": k,
                    "metric": key,
                    "mean_change": diff.mean(),
                    "median_change": diff.median(),
                    "improved": int((diff * direction > 0).sum()),
                    "total": len(diff),
                }
            )
    csv(pd.DataFrame(comparisons), DEST / "paired_200.csv")
    one = rows[-1].drop(columns="seed").copy()
    for z in MODELS:
        one[z + "_error_m"] = one[z] - one.observed
    one["abs_error_gain_m"] = (
        one.observed_xgb_error_m.abs() - one.bounded_xgb_error_m.abs()
    )
    one["squared_error_gain_m2"] = (
        one.observed_xgb_error_m**2 - one.bounded_xgb_error_m**2
    )
    csv(one, DEST / "replay_20.csv")
    test = (
        d.iloc[t][["group", "members", *FIELDS, "n", "y"]]
        .copy()
        .rename(columns={"y": "observed"})
    )
    test["bounded"] = b
    test["delta_m"] = b - y[t]
    test["limit_m"] = 0.10 / np.sqrt(n[t])
    test["clipped"] = np.isclose(abs(test.delta_m), test.limit_m)
    csv(test, DEST / "replay_training_78.csv")
    before = scores(y[v], one.bounded_xgb)
    influence = []
    for i, p in enumerate(sensitivity):
        met = scores(y[v], p)
        influence.append(
            dict(
                group=t[i],
                members=d.members.iloc[t[i]],
                observed=y[t[i]],
                bounded=b[i],
                delta_m=b[i] - y[t[i]],
                **met,
                delta_rmse_after_restoration_m=met["rmse"] - before["rmse"],
                delta_mae_after_restoration_m=met["mae"] - before["mae"],
                avg_movement_m=np.mean(abs(one.bounded_xgb - p)),
            )
        )
    csv(
        pd.DataFrame(influence).sort_values(
            "delta_rmse_after_restoration_m", ascending=False
        ),
        DEST / "restore_one.csv",
    )
    np.savez_compressed(
        DEST / "restore_one.npz", pred=sensitivity, training=t, validation=v
    )
    event = raw[raw.group.isin(v)].merge(
        one[["group", *MODELS]], on="group", how="left"
    )
    csv(event, DEST / "replay_events.csv")
    write(
        DEST / "audit.json",
        {
            "seeds": [91000, 91199],
            "test_groups": v,
            "test_events": len(event),
            "train_n": len(t),
            "train_modified": int((abs(b - y[t]) > 1e-10).sum()),
            "mean_adjustment_m": np.mean(abs(b - y[t])),
            "improved": int((one.abs_error_gain_m > 0).sum()),
            "n_replays": len(res) - 1,
        },
    )
    print(m[m.reference == "observed"].round(5).to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))
    print(
        one[["members", "observed", "observed_xgb", "bounded_xgb", "abs_error_gain_m"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    run(ap.parse_args().workers)
