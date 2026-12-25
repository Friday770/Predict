"""Exploratory, paired out-of-fold input sensitivity. Never label perturbed rows."""

import argparse
from time import monotonic

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, LeaveOneGroupOut

from bench import base
from common import FIELDS, RES, arrays, features, load, scores
from fit import device_setup
from recipe import learn, verify_inputs
from src.smooth import support, transition
from weighted import CENTER, predict, predict_members

DEST = RES / "exploratory" / "input_stability"
ESTIMATORS = ("local", "xgb", "equal", "smooth")
CASES = [(j, "pct1", 0.01) for j in range(7)] + [
    (6, "gpa001", 0.01),
    (6, "pct2", 0.02),
    (6, "pct5", 0.05),
]


def experiment_folds(d):
    for r in range(20):
        for i, (a, b) in enumerate(
            KFold(5, shuffle=True, random_state=612071 + r).split(d)
        ):
            yield "repeat", r, i, a, b
    for i, (a, b) in enumerate(LeaveOneGroupOut().split(d, groups=d.e_gpa)):
        yield "unseen_e", 0, i, a, b


def train_fold(d, test, device, stress):
    x, y = arrays(d)
    z = arrays(test)[0]
    grid = [z]
    for j, kind, size in CASES if stress else ():
        for sign in (-1, 1):
            a = z.copy()
            a[:, j] = (
                z[:, j] + sign * size
                if kind == "gpa001"
                else z[:, j] * (1 + sign * size)
            )
            grid.append(a)
    q = np.vstack(grid)
    model, _, _ = learn(d, device)
    tree = base("paper").fit(features(x, "phys"), y)
    params = np.stack((CENTER, CENTER))
    params[0, -1] = 0.0
    mix = {**model, "q": params}

    def averaged(query):
        g = tree.predict(features(query, "phys")).astype(float)
        a, b = predict_members(mix, query)
        return (g + a + b) / 3, g

    equal, g = averaged(q)
    smooth = transition(x[:, 6], q, equal, lambda v: averaged(v)[0])
    a, w = support(x[:, 6], z[:, 6])
    original = test[["group", "members", "e_gpa", "x50_m"]].copy()
    original["nearest_e"] = a
    original["weight"] = w
    data = {}
    for key, p in zip(ESTIMATORS, (predict(model, q), g, equal, smooth)):
        data[key] = p.reshape(len(grid), len(z))
        original[key] = data[key][0]
    if not stress:
        return original, None
    # Each column is indexed by the original case, scenario, then sign.
    dif = pd.DataFrame({"group": np.tile(test.group, len(grid) - 1)})
    dif["feature"] = np.repeat([FIELDS[j] for j, _, _ in CASES], 2 * len(z))
    dif["change"] = np.repeat([kind for _, kind, _ in CASES], 2 * len(z))
    dif["sign"] = np.tile(np.repeat([-1, 1], len(z)), len(CASES))
    for key in ESTIMATORS:
        dif[key] = (data[key][1:] - data[key][0]).ravel()
    return original, dif


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    device = device_setup(p.parse_args().cpu)
    verify_inputs()
    dest = DEST
    dest.mkdir(exist_ok=True, parents=True)
    d = load(False)
    baseline = []
    deltas = []
    start = monotonic()
    for i, (suite, r, fold, t, v) in enumerate(experiment_folds(d)):
        assert not set(t) & set(v)
        obs, dif = train_fold(d.iloc[t], d.iloc[v], device, suite == "repeat")
        baseline.append(obs.assign(suite=suite, repeat=r, fold=fold))
        if dif is not None:
            deltas.append(dif.assign(repeat=r, fold=fold))
        if i % 20 == 0:
            print("Completed", i + 1, "elapsed", round(monotonic() - start, 1))
    baseline = pd.concat(baseline, ignore_index=True).sort_values(
        ["suite", "repeat", "group"]
    )
    assert len(baseline) == 98 * 21
    for suite in ("repeat", "unseen_e"):
        if suite == "repeat":
            old = pd.read_csv(RES / "exploratory" / "size" / "predictions.csv").query(
                "folds == 5"
            )
            old = old.sort_values(["repeat", "group"])
        else:
            old = pd.read_csv(
                RES / "exploratory" / "calibration" / "unseen_e.csv"
            ).sort_values("group")
        part = baseline[baseline.suite == suite]
        assert np.array_equal(part.group, old.group)
        for key in ("local", "xgb", "equal"):
            np.testing.assert_allclose(
                part[key], old[key], atol=5e-6 if key == "local" else 1e-7, rtol=0
            )
    baseline.to_csv(dest / "predictions.csv", index=False)
    rows = []
    for suite, part in baseline.groupby("suite"):
        for key in ESTIMATORS:
            rows.append(
                dict(
                    suite=suite, model=key, n=len(part), **scores(part.x50_m, part[key])
                )
            )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(dest / "metrics.csv", index=False)
    print(metrics.round(6).to_string(index=False))
    trial = pd.concat(deltas, ignore_index=True)
    assert len(trial) == len(CASES) * 2 * 20 * 98
    trial.to_csv(
        dest / "deltas_m.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    rows = []
    for (feature, change), part in trial.groupby(["feature", "change"]):
        for key in ESTIMATORS:
            delta = part[key].abs()
            rows.append(
                {
                    "feature": feature,
                    "change": change,
                    "model": key,
                    "n": len(part),
                    "mean_m": delta.mean(),
                    "p95_m": delta.quantile(0.95),
                    "max_m": delta.max(),
                    "over_5cm": (delta > 0.05).mean(),
                }
            )
    tab = pd.DataFrame(rows)
    tab.to_csv(dest / "sensitivity.csv", index=False)
    print(tab[tab.feature == "e_gpa"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
