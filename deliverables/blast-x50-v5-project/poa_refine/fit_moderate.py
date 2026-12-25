"""Post-hoc paired evaluation using fixed, separately fitted outer partitions."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, digest, typical, write

from .base import HERE, MODELS, OUT, arrays, inner_sets, tasks
from .bounded import bounded
from .learner import POINT
from .moderate import BASIS, CASES, COMPONENTS, initial, project
from .review import REVIEW, evaluate, views
from .stack import solve

PATH = OUT / "moderate"
BASELINES = [
    "poa",
    "v2",
    "flex",
    "guarded",
    "batch",
    "capped",
    "capmat",
    "caplocal",
    "equal",
    "v2_material_raw",
    "pre_capmat",
]
CANDIDATES = BASELINES + list(CASES)
PROTOCOL = "874efc33a5b476aaad7dfb97dba0cd42964d655eea408c748483c33d792ab2cf"


def scores(frame, raw):
    for scope, role, b in views(frame):
        for target, col in [
            ("typical", "typical"),
            ("mean", "y"),
            ("light", "light"),
            ("event", "x50_m"),
        ]:
            part = (
                b if target != "event" else b.merge(raw[["group", "x50_m"]], on="group")
            )
            yield evaluate(part, CANDIDATES, col, scope, role, target)


def build(arr, q, forecasts, ids):
    # Only the original unsmoothed inputs and training-only estimates reach this calculation.
    material = forecasts[0]
    for df in forecasts:
        np.testing.assert_array_equal(df.group.to_numpy(), ids)
    pre = np.column_stack(
        [(p.offset + p.factor * p.tree).clip(lower=0) for p in forecasts]
    )
    raw = initial(arr, q, material.tree.to_numpy(), pre)
    result = project(q, raw)
    seen = np.isin(q[:, 6], arr[0][:, 6])
    for i, df in enumerate(forecasts):
        np.testing.assert_allclose(
            result["typical"][seen, 4 + i],
            df.prediction.to_numpy()[seen],
            atol=1e-12,
            rtol=0,
        )
    assert np.max(abs(result["light"] - raw)) <= 0.03 + 1.0e-12
    return result


def fit(key):
    t, v = tasks()[key]
    _, _, x, y, n = data()
    inner = [pd.read_csv(POINT / m / key / "inner.csv.gz") for m in BASIS]
    pos = 0
    z = []
    for r, k, a, b in inner_sets(key):
        f = [table.iloc[pos : pos + len(b)] for table in inner]
        ref = typical(b)
        for p in f:
            assert p.repeat.eq(r).all() and p.fold.eq(k).all()
            np.testing.assert_allclose(p.reference, ref, rtol=0, atol=1e-13)
        # b supplies only unlabeled covariates at the base prediction stage.
        result = build(arrays(a), x[b], f, b)
        z.append((result, {"typical": ref, "light": bounded(y[b], ref, n[b])}, b, r, k))
        pos += len(b)
    assert all(pos == len(p) == 3 * len(t) for p in inner)
    np.testing.assert_array_equal(
        np.sort(np.concatenate([j[2] for j in z])), np.repeat(t, 3)
    )
    weights = {}
    rows = []
    checks = {
        "task": key,
        "n": len(t),
        "components": COMPONENTS,
        "weights": weights,
        "protocol": PROTOCOL,
    }
    raw_scores = {}
    for name, (goal, count) in CASES.items():
        inputs = np.vstack([out[goal][:, :count] for out, _, _, _, _ in z])
        response = np.concatenate([truth[goal] for _, truth, _, _, _ in z])
        w, penalty = solve(inputs, response, len(t))
        weights[name] = w.tolist()
        yhat = inputs @ w
        a = inputs - response[:, None]
        # Verify KKT conditions for all weights, including excluded columns.
        grad = a.T @ (a @ w) / len(a) + penalty * w
        offset = w @ grad
        maxv = max(
            abs(grad[w > 1.0e-9] - offset).max(), max(0.0, float(offset - grad.min()))
        )
        assert maxv < 1.0e-11
        rows.append(
            dict(
                task=key,
                method=name,
                goal=goal,
                n=len(t),
                penalty=penalty,
                rmse_inner=np.mean((yhat - response) ** 2) ** 0.5,
                kkt_max=maxv,
                **dict(zip(COMPONENTS[:count], w, strict=True)),
            )
        )
        raw_scores[name] = yhat
    if key in ("fixed", "full"):
        write(MODELS / key / "moderate.json", checks)
    oof = inner[0][["repeat", "fold", "group", "reference"]].copy().assign(task=key)
    oof["light"] = np.concatenate([truth["light"] for _, truth, _, _, _ in z])
    for name, a in raw_scores.items():
        oof[name] = a
    for goal in ["typical", "light"]:
        for j, c in enumerate(COMPONENTS):
            oof[goal + "_" + c] = np.concatenate(
                [out[goal][:, j] for out, _, _, _, _ in z]
            )
    fits = [pd.read_csv(POINT / m / key / "pred.csv") for m in BASIS]
    rows_out = []
    for role, ids in (("train", t), ("test", v)):
        if not len(ids):
            continue
        fit_part = [tb.iloc[ids] for tb in fits]
        assert all(p.role.eq(role).all() for p in fit_part)
        des = build(arrays(t), x[ids], fit_part, ids)
        out = pd.DataFrame({"task": key, "group": ids, "role": role})
        for name, (goal, count) in CASES.items():
            out[name] = des[goal][:, :count] @ weights[name]
        rows_out.append(out)
    return rows, pd.concat(rows_out, ignore_index=True), oof


def run(workers):
    assert digest(HERE / "轻度处理复核.md") == PROTOCOL
    preds, ins, ws = [], [], []
    with ProcessPoolExecutor(workers) as pool:
        for i, (rows, frame, inside) in enumerate(pool.map(fit, tasks()), 1):
            ws.extend(rows)
            preds.append(frame)
            ins.append(inside)
            if i % 50 == 0 or i == 506:
                print(i, "/ 506")
    inner = pd.concat(ins, ignore_index=True)
    assert len(inner) == 117006
    csv(inner, PATH / "inner.csv.gz")
    w = pd.DataFrame(ws)
    csv(w, PATH / "weights.csv")
    key = ["task", "role", "group"]
    old = pd.read_csv(
        REVIEW / "predictions.csv.gz",
        usecols=key
        + [
            "y",
            "typical",
            "members",
            "e_gpa",
            "n",
            "source",
            "repeat",
            "fold",
            "suite",
            *BASELINES,
        ],
    )
    tb = old.merge(pd.concat(preds, ignore_index=True), on=key, validate="one_to_one")
    assert len(tb) == len(old) == 49588
    tb["light"] = bounded(tb.y, tb.typical, tb.n)
    tb["light_shift_m"] = tb.light - tb.y
    csv(tb, PATH / "predictions.csv.gz")
    csv(tb[tb.task.eq("fixed")], PATH / "fixed.csv")
    raw = data()[0]
    df = pd.concat(scores(tb, raw), ignore_index=True)
    csv(df, PATH / "metrics.csv")
    check = df.merge(
        pd.read_csv(REVIEW / "metrics.csv"),
        on=["scope", "target", "role", "method"],
        validate="one_to_one",
    )
    assert len(check) == 11 * 3 * len(BASELINES)
    for col in ["rmse", "mae", "r2", "N"]:
        np.testing.assert_allclose(
            check[col + "_x"], check[col + "_y"], atol=1e-12, rtol=0
        )
    repeats = []
    for (suite, rep), a in tb[tb.role.eq("test")].groupby(["suite", "repeat"]):
        for target, col in [("typical", "typical"), ("mean", "y"), ("light", "light")]:
            repeats.append(
                evaluate(a, CANDIDATES, col, suite, "test", target).assign(repeat=rep)
            )
    csv(pd.concat(repeats, ignore_index=True), PATH / "per_repeat.csv")
    write(
        PATH / "audit.json",
        {
            "protocol": PROTOCOL,
            "partitions": len(preds),
            "weights": len(w),
            "outer_rows": len(tb),
            "inner_validation_rows": len(inner),
            "control_rows": len(check),
            "max_kkt": float(w.kkt_max.max()),
        },
    )
    for goal in ("typical", "light", "mean"):
        print(goal)
        print(
            df[
                (df.target == goal)
                & (df.method.isin(["batch", "guarded", "capmat", *CASES]))
            ]
            .pivot(index=["scope", "role"], columns="method", values="r2")
            .round(5)
            .to_string()
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    run(p.parse_args().workers)
