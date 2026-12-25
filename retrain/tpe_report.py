"""Restore and verify TPE scores, and tabulate all out-of-sample predictions."""

import numpy as np
import pandas as pd

from retrain.base import arr, csv, plans, read, scores, write
from retrain.batch_data import trials
from retrain.tpe import BUDGET, DEST, MODELS, SPACE, jobs, task_file


def unpack(values):
    keys = ["label", "family", *SPACE]
    config = {}
    for name, value in zip(keys, values):
        config[name] = type(SPACE[name][0])(value) if name in SPACE else str(value)
    return config


def identification(d):
    for kind, r, k, _, v in plans(d):
        yield kind, r, k, d.y.values[v]
    x, y, n, _ = arr(d)
    for tr in trials(x, y, n):
        for k in range(4 if tr.kind == "spread" and tr.repeat == 0 else 3):
            v = np.flatnonzero(tr.assignment == k)
            yield tr.kind, tr.repeat, k, tr.labels[v, 6]


def loss(pred, y):
    return 0.8 * np.sqrt(np.mean((pred - y) ** 2)) + 0.2 * abs(pred - y).mean()


def verify_task(task, meta):
    i, key, t, v, _x, y, _n, _q, batch, ib, ob, identity = task
    kind, r, k, actual = meta
    assert kind == key
    with np.load(task_file(i)) as pack:
        assert (
            pack["signature"] == identity
            and np.array_equal(pack["train"], t)
            and np.array_equal(pack["test"], v)
        )
        values = pack["objective"]
        ranking = pack["order"]
        selected = pack["inner_best"]
        top = pack["inner_top"]
        fraction = float(pack["fraction"])
        params = pack["params"]
        preds = pack["pred"]
        fits = int(pack["tree_fits"])
        attempts = int(pack["attempts"])
    assert len(values) == len(params) == len(np.unique(params, axis=0)) <= BUDGET
    assert (np.isfinite(preds)).all() and np.min(preds, initial=0) >= 0
    np.testing.assert_array_equal(np.argsort(values, kind="stable")[:8], ranking)
    assert abs(loss(selected, y) - values.min()) < 1e-12
    grid = np.linspace(0, 1, 101)
    cost = np.array([loss(w * top + (1 - w) * ib, y) + 0.005 * w**2 for w in grid])
    assert abs(grid[cost.argmin()] - fraction) < 1e-12
    np.testing.assert_allclose(
        preds[:, 3], 0.5 * (ob + preds[:, 1]), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        preds[:, 4], (1 - fraction) * ob + fraction * preds[:, 1], rtol=0, atol=1e-12
    )
    a = {
        "split": i,
        "suite": kind,
        "repeat": r,
        "fold": k,
        "target": "observed" if batch is None else "robust9",
        "trials": len(values),
        "attempts": attempts,
        "tree_fits": fits,
        "n_train": len(t),
        "n_test": len(v),
        "fraction": fraction,
        "initial": values[0],
        "after_18": values[:18].min(),
        "optimum": values.min(),
        "top8_loss": loss(top, y),
    }
    if batch is None:
        assert set(params[:, 0]) == {"slope_lite", "bounded"}
    else:
        assert set(params[:, 0]) == {"robust9"}
    columns = ["label", "family", *SPACE]
    p = pd.DataFrame(params, columns=columns)
    p.insert(0, "split", i)
    p["trial"] = np.arange(len(p))
    p["loss"] = values
    p["minimum_so_far"] = np.minimum.accumulate(values)
    p["rank"] = np.argsort(np.argsort(values, kind="stable"))
    return {**a, **unpack(params[ranking[0]])}, p, preds, actual


def main():
    raw, d = read()
    meta = list(identification(d))
    parameters = []
    search = []
    frames = []
    for task, m in zip(jobs(), meta, strict=True):
        spec, trace, p, labels = verify_task(task, m)
        parameters.append(spec)
        search.append(trace)
        h = (
            d.iloc[task[3]][["group", "members", "e_gpa", "n", "y"]]
            .copy()
            .rename(columns={"y": "observed"})
        )
        h["target_m"] = labels
        for col in ["split", "suite", "repeat", "fold", "target"]:
            h[col] = spec[col]
        h["base"] = task[-2]
        h[MODELS] = p
        frames.append(h)
    params = pd.DataFrame(parameters)
    obs = pd.concat(frames, ignore_index=True)
    csv(params, DEST / "optima.csv")
    csv(pd.concat(search, ignore_index=True), DEST / "trajectory.csv.gz")
    csv(obs, DEST / "predictions.csv.gz")
    stat = []
    for suite, f in obs.groupby("suite"):
        r = f["repeat"].nunique()
        assert not f.duplicated(["repeat", "group"]).any()
        assert (suite == "replay" and len(f) == 20) or len(f) == r * len(d)
        events = f.merge(raw[["group", "x50_m"]], on="group", how="inner")
        for method in ["base", *MODELS]:
            for name, ix, y in [
                ("target", f, "target_m"),
                ("observed", f, "observed"),
                ("event", events, "x50_m"),
            ]:
                stat.append(
                    dict(
                        suite=suite,
                        model=method,
                        reference=name,
                        target=f.target.iloc[0],
                        n=len(ix),
                        repeats=r,
                        **scores(ix[y], ix[method]),
                    )
                )
    out = pd.DataFrame(stat)
    csv(out, DEST / "metrics.csv")
    write(
        DEST / "audit.json",
        {
            "tasks": len(parameters),
            "trials": int(params.trials.sum()),
            "tree_fits": int(params.tree_fits.sum()),
            "min_trials": int(params.trials.min()),
            "max_trials": int(params.trials.max()),
            "n_predictions": len(obs),
        },
    )
    print(
        out.query(
            "reference=='target' and suite in ['five','ten','spread','random','replay']"
        )
        .round(5)
        .to_string(index=False)
    )
    print("fits", params.tree_fits.sum(), "trials", params.trials.sum())


if __name__ == "__main__":
    main()
