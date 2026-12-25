"""Paired comparison of sample size, labels and monotone projections."""

import argparse
from time import monotonic

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from sklearn.model_selection import KFold

from bench import base
from common import DATA, RES, arrays, features, load, scores
from fit import device_setup
from recipe import learn, verify_inputs
from src.shape import ORDER, isotone, sample, surfaces
from weighted import CENTER, distances, predict, predict_members

DEST = RES / "exploratory" / "size"
KEYS = ["local", "xgb", "equal", "monotone", "weighted_projection"]


def support(model, contexts, pf, u):
    train = model["x"]
    a = distances(train, contexts)
    dx = (
        a[:, :, 2] / CENTER[2] ** 2
        + a[:, :, 3] / CENTER[3] ** 2
        + a[:, :, 4] * CENTER[4] ** 2
        + a[:, :, 5]
    )
    logits = -CENTER[5] * np.log1p(dx) - CENTER[6] * dx + CENTER[7] * np.log(model["n"])
    mass = np.exp(logits - logits.max(1, keepdims=True))
    mass /= mass.sum(1, keepdims=True)

    def marginal(grid, axis, scale):
        density = mass @ np.exp(-0.5 * ((grid - train[:, axis, None]) / scale) ** 2)
        return 0.05 + density / density.max(1, keepdims=True)

    return marginal(pf, 4, CENTER[1] / 2), marginal(u, 5, CENTER[0])


def projected(grid, wp, wu):
    def axis(a, w):
        return np.stack([isotonic_regression(v, weights=w).x for v in a])

    return 0.5 * (axis(axis(grid, wu).T, wp).T + axis(axis(grid.T, wp).T, wu))


def shape_pair(m, query):
    _, indices, inv = np.unique(
        query[:, ORDER], axis=0, return_index=True, return_inverse=True
    )
    inv = inv.ravel()
    result = np.empty((2, len(query)))
    for start in range(0, len(indices), 24):
        geom = query[indices[start : start + 24]]
        pf, u, s = surfaces(m, geom)
        wp, wu = support(m, geom, pf, u)
        for j, grid in enumerate(s):
            rows = inv == j + start
            w = projected(grid, wp[j], wu[j])
            assert (
                np.min(np.diff(w, axis=0)) > -1e-10
                and np.min(np.diff(w, axis=1)) > -1e-10
            )
            for k, h in enumerate([isotone(grid), w]):
                result[k, rows] = sample(h, pf, u, query[rows])
    return result


def test_fold(train, test, device):
    x, y = arrays(train)
    v = arrays(test)[0]
    m, _, _ = learn(train, device)
    g = (
        base("paper")
        .fit(features(x, "phys"), y)
        .predict(features(v, "phys"))
        .astype(float)
    )
    q = np.stack([CENTER, CENTER])
    q[0, -1] = 0.0
    c, t = predict_members({**m, "q": q}, v)
    unweighted, weighted = shape_pair(m, v)
    rows = test[["group", "members", "n", "x50_m"]].copy()
    rows["local"] = predict(m, v)
    rows["xgb"] = g
    rows["equal"] = (c + t + g) / 3
    rows["monotone"] = (2 * unweighted + g) / 3
    rows["weighted_projection"] = (2 * weighted + g) / 3
    return rows


def build(d, folds, r, device):
    parts = []
    for i, (t, v) in enumerate(
        KFold(folds, shuffle=True, random_state=612071 + r).split(d)
    ):
        assert not len(np.intersect1d(t, v))
        rows = test_fold(d.iloc[t], d.iloc[v], device)
        rows["train_n"] = len(t)
        rows["fold"] = i
        rows["repeat"] = r
        rows["folds"] = folds
        parts.append(rows)
    z = pd.concat(parts).sort_values("group")
    np.testing.assert_array_equal(z.group, d.group)
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    device = device_setup(ap.parse_args().cpu)
    verify_inputs()
    start = monotonic()
    d = load(False)
    calc = DEST / "cache"
    calc.mkdir(parents=True, exist_ok=True)
    bundle = []
    for nf in [3, 5, 10, 98]:
        for r in range(20 if nf != 98 else 1):
            path = calc / f"fold{nf}_{r:02}.csv"
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                build(d, nf, r, device).to_csv(tmp, index=False)
                tmp.replace(path)
            z = pd.read_csv(path)
            bundle.append(z)
            if r % 5 == 0:
                print(
                    "Folds", nf, "repeat", r, "elapsed", round(monotonic() - start, 1)
                )
    pred = pd.concat(bundle, ignore_index=True)
    assert not pred.duplicated(["folds", "repeat", "group"]).any()
    comp = pd.read_csv(RES / "evaluation" / "loo" / "predictions.csv").sort_values(
        "group"
    )
    for our, old in [("local", "predicted_m"), ("xgb", "paper_m")]:
        np.testing.assert_allclose(
            pred.loc[pred.folds == 98, our], comp[old], atol=1e-5, rtol=1e-4
        )
    equal = (
        pd.read_csv(RES / "exploratory" / "predictions.csv")
        .query("suite=='repeat'")
        .sort_values(["repeat", "group"])
    )
    np.testing.assert_allclose(
        pred.loc[pred.folds == 5, "equal"], equal.equal, atol=1e-10, rtol=0
    )
    pred.to_csv(DEST / "predictions.csv", index=False)
    events = pred.drop(columns="x50_m").merge(
        pd.read_csv(DATA / "records.csv")[["group", "sample_id", "x50_m"]],
        on="group",
        how="inner",
    )
    rows = []
    for unit, group in [("condition", pred), ("event", events)]:
        for folds, sub in group.groupby("folds"):
            for key in KEYS:
                rows.append(
                    {
                        "unit": unit,
                        "folds": folds,
                        "repeats": sub["repeat"].nunique(),
                        "min_train": sub.train_n.min(),
                        "max_train": sub.train_n.max(),
                        "model": key,
                        **scores(sub.x50_m, sub[key]),
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(DEST / "metrics.csv", index=False)
    print(df[df.unit == "condition"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
