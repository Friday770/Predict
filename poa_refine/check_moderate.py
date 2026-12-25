"""Rebuild the supplementary weights, directions, single-row and batch predictions."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from poa_typical.base import csv, data, digest, typical, write
from poa_typical.predict import COLUMNS

from .base import HERE, OUT, inner_sets, tasks
from .bounded import parts
from .engine import six
from .fit_moderate import CANDIDATES, PATH, PROTOCOL
from .ice import projected
from .learner import POINT
from .light_score import PATH as LIGHT
from .moderate import BASIS, CASES, COMPONENTS, SINGLE, initial, load, predict
from .review import views
from .validate import evaluate_light
from .verify import near


def ref(ids):
    y, n = data()[3][ids], data()[4][ids]
    a = typical(ids)
    d = 0.03 / np.sqrt(n)
    return a, np.clip(0.30 * y + 0.70 * a, y - d, y + d)


def reconstruct(key):
    idx = []
    for r, k, _, b in inner_sets(key):
        a, u = ref(b)
        idx.append(np.column_stack([np.full(len(b), r), np.full(len(b), k), b, a, u]))
    outer = []
    for ids in tasks()[key]:
        if len(ids):
            outer.append(np.column_stack([ids, *ref(ids)]))
    seed = pd.read_csv(POINT / "capmat" / key / "inner.csv.gz")
    return (
        key,
        np.vstack(idx),
        np.vstack(outer),
        int((seed.tree < 0).sum()),
        seed.tree.min(),
    )


def controls(workers):
    assert digest(HERE / "轻度处理复核.md") == PROTOCOL
    w = pd.read_csv(PATH / "weights.csv").set_index(["task", "method"])
    assert len(w) == 2024 and w.index.is_unique
    z = pd.read_csv(PATH / "inner.csv.gz")
    inside = dict(tuple(z.groupby("task")))
    outer = dict(tuple(pd.read_csv(PATH / "predictions.csv.gz").groupby("task")))
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for key, targets, obs, neg, small in pool.map(reconstruct, tasks()):
            d = inside[key]
            near(
                d[["repeat", "fold", "group", "reference", "light"]].to_numpy(), targets
            )
            b = outer[key]
            near(b[["group", "typical", "light"]].to_numpy(), obs)
            maxerr = 0
            for name, (goal, n) in CASES.items():
                row = w.loc[(key, name)]
                wt = row[COMPONENTS[:n]].to_numpy(float)
                assert min(wt) >= -1.0e-13 and abs(wt.sum() - 1.0) < 1.0e-12
                mat = d[[goal + "_" + c for c in COMPONENTS[:n]]].to_numpy()
                pred = mat @ wt
                near(pred, d[name])
                y = targets[:, 3 if goal == "typical" else 4]
                err = pred - y
                near(np.mean(err * err) ** 0.5, row.rmse_inner)
                penalty = np.mean((mat - y[:, None]) ** 2) / np.sqrt(
                    len(tasks()[key][0])
                )
                near(row.penalty, penalty)
                grad = mat.T @ err / len(err) + penalty * wt
                # On a simplex the gradient at an optimum is constant on active
                # coordinates and at least that constant on all other coordinates.
                optimum = wt @ grad
                assert grad.min() >= optimum - 1.0e-12
                near(grad[wt > 1.0e-9], optimum)
                maxerr = max(maxerr, abs(pred - d[name]).max())
            rows.append(
                {
                    "task": key,
                    "outer": len(b),
                    "inner": len(d),
                    "negative_inner_tree": neg,
                    "tree_min": small,
                    "max_error": maxerr,
                }
            )
    record = pd.DataFrame(rows)
    assert len(record) == 506 and record.inner.sum() == 117006
    csv(record, PATH / "checks.csv")
    print(
        "Verified all 2024 sets of weights",
        record.max_error.max(),
        "negative inner tree components",
        record.negative_inner_tree.sum(),
        record.tree_min.min(),
    )


def separate(x, model):
    mat = xgb.DMatrix(six(x), nthread=1)
    tree = model.trees["capmat"].predict(mat).astype(float)
    raw = []
    for m in BASIS:
        branch = model.trees[m].predict(mat).astype(float)
        o, k = parts(m, model.arr, x)
        raw.append(np.maximum(o + k * branch, 0))
    return initial(model.arr, x, tree, np.column_stack(raw))


def directions(stage, model, weights, original):
    x = data()[2]
    a = separate(x, model)
    companions = a[:, 4:].mean(1)
    tmask = np.isin(np.arange(len(x)), tasks()[stage][0])
    for j, key, s in [(4, "pf", -1), (5, "x_b", 1)]:
        grid = np.unique(np.r_[x[:, j], np.linspace(x[:, j].min(), x[:, j].max(), 201)])
        expanded = np.repeat(x, len(grid), axis=0)
        expanded[:, j] = np.tile(grid, len(x))
        chunks = []
        for start in range(0, len(expanded), 512):
            q = expanded[start : start + 512]
            tr = (
                model.trees["capmat"]
                .predict(xgb.DMatrix(six(q), nthread=1))
                .astype(float)
            )
            chunks.append(initial(model.arr, q, tr, np.zeros((len(q), 2)))[:, :4])
        own = np.vstack(chunks).reshape(len(x), len(grid), 4)
        p = own.copy()
        for i in range(len(x)):
            ix = (x[:, 6] == x[i, 6]) & (tmask == tmask[i]) & (np.arange(len(x)) != i)
            q = expanded[i * len(grid) : (i + 1) * len(grid)]
            for col in range(4):
                p[i, :, col] = projected(
                    q, own[i, :, col], x[ix], companions[ix], guarded=True
                )
        # Verify the separate clip formula and direction on each candidate.
        mild = np.minimum(own + 0.03, np.maximum(own - 0.03, 0.30 * own + 0.70 * p))
        for m, z in [("caporder", p), ("lightorder", mild)]:
            out = z @ weights[m]
            at = out[np.arange(len(x)), np.searchsorted(grid, x[:, j])]
            near(original[m], at)
            rev = (np.maximum.accumulate(s * out, axis=1) - s * out).max(axis=1)
            assert rev.max() <= 1.0e-7
            yield {
                "stage": stage,
                "method": m,
                "field": key,
                "N": len(x),
                "knots": len(grid),
                "reversed": int((rev > 1.0e-7).sum()),
                "max_violation": float(rev.max()),
                "flat": int((np.ptp(out, axis=1) < 1.0e-7).sum()),
            }


def validate_labels(stage, tab):
    observed = data()[0][["sample_id", *COLUMNS, "x50_m"]].copy()
    scores, groups, records = evaluate_light(observed, stage)
    assert len(records) == 110 and len(groups) == 98
    assert len(scores) == (8 if stage == "fixed" else 4)
    np.testing.assert_array_equal(groups.members, tab.members)
    np.testing.assert_array_equal(groups.subset.eq("new"), tab.role.eq("test"))
    near(
        groups[["mean_m", "typical_m", "light_m", "lightmat_m"]].to_numpy(),
        tab[["y", "typical", "light", "lightmat"]].to_numpy(),
    )
    src = pd.read_csv(OUT / "standalone_light/metrics.csv")
    targets = {
        "light_m": "light",
        "mean_m": "mean",
        "typical_m": "typical",
        "x50_m": "event",
    }
    for r in scores.itertuples(index=False):
        role = "test" if r.subset == "new" else "train"
        row = src[
            (src.scope == stage)
            & (src.role == role)
            & (src.target == targets[r.target])
        ]
        assert len(row) == 1
        near(
            [r.N, r.rmse_m, r.mae_m, r.r2],
            row[["N", "rmse", "mae", "r2"]].to_numpy()[0],
        )
    for name, frame in (
        ("scores", scores),
        ("conditions", groups),
        ("observations", records),
    ):
        csv(frame, OUT / "replay" / stage / "lightmat" / (name + ".csv"))
    # Changing known labels, the order, or another batch must not affect a prediction.
    copy = observed.assign(x50_m=observed.x50_m * 1.5, batch_id="extra")
    copy["sample_id"] = "copy_" + copy.sample_id.astype(str)
    combined = pd.concat([observed.assign(batch_id="first"), copy], ignore_index=True)
    _, revised, _ = evaluate_light(combined.sample(frac=1, random_state=3971), stage)
    assert len(revised) == 196
    for batch, part in revised.groupby("batch_id"):
        by_input = part.merge(groups, on=COLUMNS, validate="one_to_one")
        assert len(by_input) == len(groups)
        near(by_input.lightmat_m_x, by_input.lightmat_m_y)
        if batch == "first":
            near(by_input.light_m_x, by_input.light_m_y)
    alone = evaluate_light(observed.iloc[:1], stage)
    assert alone[0].r2.isna().all()
    near(alone[1].mean_m, alone[1].light_m)


def deployments():
    clip = pd.read_csv(PATH / "predictions.csv.gz")
    single = pd.read_csv(OUT / "standalone_light/predictions.csv.gz")
    rows = []
    ix = []
    names = [*SINGLE, *CASES]
    cols = [k + "_m" for k in names]
    for stage in ("fixed", "full"):
        model, weights = load(stage)
        tab = (
            clip[clip.task == stage]
            .merge(
                single.loc[single.task == stage, ["group", "lightmat"]],
                on="group",
                validate="one_to_one",
            )
            .sort_values("group")
        )
        f = pd.DataFrame(data()[2], columns=COLUMNS)
        f["batch_id"] = tab.role.to_numpy()
        f["sample_id"] = tab.members.to_numpy()
        expected = tab[names].to_numpy()
        validate_labels(stage, tab)
        result = predict(f, model, weights)
        near(result[cols].to_numpy(), expected)
        csv(result, PATH / (stage + "_replay.csv"))
        near(predict(f, model, weights, True)[cols[:3]], expected[:, :3])
        near(
            predict(f.drop(columns="batch_id"), model, weights, True)[cols[:3]],
            expected[:, :3],
        )
        order = np.random.default_rng(942170).permutation(len(f))
        many = pd.concat([f, f.iloc[:15]]).assign(x50_m=np.arange(len(f) + 15))
        many = many.iloc[np.r_[order, np.arange(len(f), len(many))]]
        ids = many.index.to_numpy()
        near(predict(many, model, weights)[cols], expected[ids])
        for _, part in f.groupby("batch_id"):
            near(
                predict(part.drop(columns="batch_id"), model, weights)[cols],
                expected[part.index],
            )
        probe = f.iloc[:6].copy()
        probe["e_gpa"] = 123.456
        probe["batch_id"] = "new"
        extra = predict(probe, model, weights)
        assert extra.check.eq("unseen_E").all() and np.isfinite(extra[cols]).all().all()
        rows.append(
            {
                "stage": stage,
                "n": len(expected),
                "maxerr": float(abs(result[cols].to_numpy() - expected).max()),
                "permuted": True,
                "duplicated": True,
                "unknown": True,
                "separate": True,
                "ignore_target": True,
                "labelled_replay": True,
            }
        )
        ix.extend(directions(stage, model, weights, tab))
    csv(pd.DataFrame(ix), PATH / "ice.csv")
    csv(pd.DataFrame(rows), PATH / "replay.csv")
    print("Deployment", rows)
    print(pd.DataFrame(ix).to_string(index=False))


def summary():
    f = pd.read_csv(LIGHT / "predictions.csv.gz")
    table = pd.read_csv(LIGHT / "metrics.csv").set_index(
        ["scope", "role", "target", "method"]
    )
    raw = data()[0][["group", "x50_m"]]
    maximum = 0
    n = 0
    for key, role, block in views(f):
        for goal, col in [
            ("typical", "typical"),
            ("light", "light"),
            ("mean", "y"),
            ("event", "x50_m"),
        ]:
            a = block if goal != "event" else block.merge(raw, on="group")
            for method in [*CANDIDATES, "lightmat"]:
                metrics = table.loc[(key, role, goal, method)]
                assert metrics.N == len(a)
                delta = [
                    root_mean_squared_error(a[col], a[method]) - metrics.rmse,
                    mean_absolute_error(a[col], a[method]) - metrics.mae,
                    r2_score(a[col], a[method]) - metrics.r2,
                ]
                maximum = max(maximum, max(map(abs, delta)))
                n += 1
    assert n == len(table) == 704 and maximum < 1.0e-12
    write(
        LIGHT / "verified.json", {"rows": n, "sklearn_max_difference": float(maximum)}
    )
    print("Scores", n, maximum)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--parts", nargs="+", default=["weights", "deploy", "scores"])
    args = p.parse_args()
    if "weights" in args.parts:
        controls(args.workers)
    if "deploy" in args.parts:
        deployments()
    if "scores" in args.parts:
        summary()
