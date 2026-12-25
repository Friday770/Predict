"""Rebuild independent references and scores, verify search logs, and optionally refit all selected tree models."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations, pairwise

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.integrate import quad
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from . import benchmark, interval, neural, pelican, point, resplit
from .base import (
    DIR,
    FIELDS,
    HASH,
    OUT,
    SEED,
    config,
    data,
    digest,
    group,
    index,
    inner,
    nearby,
    typical,
    write,
)
from .distribution import KAPPAS, LEVELS, QCOLS, TAU
from .predict import METHODS, Model
from .summary import DISTS, PRED, tasks
from .validate import evaluate

if not __debug__:
    raise RuntimeError("Verification requires Python assertions. Omit -O.")
IDS = np.arange(98)
POINTS = (*point.TESTED, "resp_poa", "resp_mixed", *benchmark.SPACES, "bp")


def read(path):
    return pd.read_csv(path, low_memory=False)


def same(a, b, tol=3e-12):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=False)


def equal(a, b):
    np.testing.assert_array_equal(a, b)


@lru_cache(None)
def inputs():
    original = DIR.parent / "blast.csv"
    raw = read(original)
    ids = {}
    tags = [ids.setdefault(tuple(row), len(ids)) for row in raw[FIELDS].to_numpy()]
    n = np.bincount(tags)
    means = np.bincount(tags, weights=raw.x50_m) / n
    return np.asarray(list(ids)), means, np.array(tags), raw.x50_m.to_numpy(), n


@lru_cache(6000)
def smooth_one(ids):
    # Independently build the graph as a sum of edge matrices. No other E or held-out label enters the solve.
    x, y, *_ = inputs()
    size = min(3, len(ids))
    if size == 1:
        return y[list(ids)]
    a = np.asarray(list(combinations(range(len(ids)), size)))
    b = np.array(ids)[a]
    w = x[b, :6] / [0.20, 1.50, 8.0, 0.60, 0.20, 0.30]
    mat = np.broadcast_to(np.eye(size), (len(b), size, size)).copy()
    for i, j in combinations(range(size), 2):
        weight = 9.0 / (size * np.sqrt(1.0 + np.square(w[:, i] - w[:, j]).sum(1)))
        mat[:, i, i] += weight
        mat[:, j, j] += weight
        mat[:, i, j] -= weight
        mat[:, j, i] -= weight
    med = np.median(y[b], 1)[:, None]
    values = med + np.clip(y[b] - med, -0.10, 0.10)
    solved = (np.linalg.inv(mat) @ values[:, :, None]).ravel()
    return np.bincount(a.ravel(), weights=solved) / np.bincount(a.ravel())


def independent(ids):
    e = inputs()[0][ids, 6]
    ref = np.empty(len(ids))
    for level in np.unique(e):
        mask = e == level
        ref[mask] = smooth_one(tuple(ids[mask]))
    return ref


def check_raw():
    x, y, g, obs, n = inputs()
    protocol = config(OUT / "protocol.json")
    assert digest(DIR.parent / "blast.csv") == HASH == protocol["raw_sha256"]
    assert digest(DIR / "方案.md") == protocol["design_sha256"]
    raw, d, *_ = data()
    equal(raw.group, g)
    equal(raw.x50_m, obs)
    equal(d[FIELDS], x)
    same(d.y, y)
    equal(d.n, n)
    assert (
        len(obs) == 110
        and len(y) == 98
        and (n > 1).sum() == 8
        and (d.maximum > d.minimum).sum() == 7
    )
    equal(index()["fixed"][1], protocol["test_groups"])
    equal(protocol["inner_seeds"], [8040, 8041, 8042])
    assert protocol["seed"] == SEED == 20260
    table = read(OUT / "observations.csv")
    equal(table.sample_id, raw.sample_id)
    equal(table[FIELDS], raw[FIELDS])
    equal(table.x50_m, obs)
    equal(table.group, g)
    same(table.y, y[g])
    arms = read(OUT / "conditions.csv")
    same(independent(IDS), arms.full_typical)
    same(arms.full_typical.to_numpy()[g], table.full_typical)
    same(arms.fixed_typical.to_numpy()[g], table.fixed_typical)
    equal(arms.near_component, nearby())
    for ids in index()["fixed"]:
        same(arms.fixed_typical.to_numpy()[ids], independent(ids))
    for name, num in [
        ("cv", 20),
        ("near", 5),
        ("balanced", 20),
        ("source", 1),
        ("elastic", 1),
    ]:
        for repeat in range(num):
            key = name + ("_" if name in ("source", "elastic") else f"_{repeat:02}_")
            test = np.concatenate(
                [v for k, (t, v) in index().items() if k.startswith(key)]
            )
            equal(sorted(test), IDS)
    return {
        "raw_sha256": HASH,
        "design_sha256": protocol["design_sha256"],
        "n_raw": len(obs),
        "groups": len(y),
        "conflicting": 7,
        "near_components": len(np.unique(nearby())),
        "files_checked": ["blast.csv", "方案.md", "conditions.csv", "observations.csv"],
    }


def folds_for(task):
    if task.startswith("ward_"):
        return resplit.make(int(task[5:]))
    return index()[task]


def check_splits(task):
    t, v = folds_for(task)
    equal(np.sort(np.r_[t, v]), IDS)
    kind = group(task)
    raw, d, *_ = data()
    if kind in ("source", "elastic", "near"):
        label = {
            "source": d.source.to_numpy(),
            "elastic": d.e_gpa.to_numpy(),
            "near": nearby(),
        }[kind]
        assert not np.intersect1d(label[t], label[v]).size
    assert raw.group.isin(t).sum() + raw.group.isin(v).sum() == 110
    for ids in (t, v):
        same(typical(ids), independent(ids))
    mapping = list(inner(t, near=kind == "near"))
    assert len(mapping) == 15
    for r in range(3):
        equal(np.sort(np.concatenate([b for j, k, a, b in mapping if j == r])), t)
    for _, _, a, b in mapping:
        equal(np.sort(np.r_[a, b]), t)
        if kind == "near":
            assert not np.intersect1d(nearby()[a], nearby()[b]).size
        for ids in (a, b):
            same(typical(ids), independent(ids))
    return mapping


def targets(ids, method):
    _, y, g, obs, _ = inputs()
    if method == "events":
        mask = np.isin(g, ids)
        return g[mask], obs[mask]
    if method == "means":
        return ids, y[ids]
    return ids, independent(ids)


def check_inner(oof, folds, method):
    parts = []
    for r, k, _, v in folds:
        ids, ref = targets(v, method)
        parts.append(
            np.column_stack([np.full(len(ids), r), np.full(len(ids), k), ids, ref])
        )
    same(oof[["repeat", "fold", "group", "reference"]], np.concatenate(parts))


def refit_point(method, par, train, valid):
    x, means, *_ = inputs()
    ids, y = targets(train, method)
    if method in ("mixed", "resp_mixed"):
        y = 0.70 * y + 0.30 * means[ids]
    z = x.copy()
    if method != "seven":
        z = np.delete(z, 2, 1)
        if method != "nobd":
            z[:, 2] *= x[:, 2]
    m = [0] * z.shape[1]
    if method != "free":
        m[-3:-1] = [-1, 1]
    params = dict(par)
    it = params.pop("n_estimators")
    params.update(
        objective="reg:squarederror",
        device="cpu",
        tree_method="hist",
        seed=2026,
        nthread=1,
        monotone_constraints=tuple(m),
    )
    model = xgb.train(
        params, xgb.DMatrix(z[ids], label=y, nthread=1), num_boost_round=it
    )
    return model.predict(xgb.DMatrix(z[valid], nthread=1))


def check_point(task, method, folds, deep):
    t, v = folds_for(task)
    path = point.where(task, method)
    info = config(path / "best.json")
    equal(info["inner_group_ids"], t)
    assert (info["task"], info["method"], info["budget"], info["seed"]) == (
        task,
        method,
        240,
        SEED,
    )
    assert info["trace_sha256"] == digest(path / "trace.csv")
    df = read(path / "trace.csv")
    equal(df.step, np.arange(1, 241))
    assert df.code.is_unique and df.calls.is_monotonic_increasing
    same(df.objective, df[["r1", "r2", "r3"]].mean(axis=1))
    same(df.best, df.objective.cummin())
    if method.startswith("resp_"):
        selected = df.sort_values(
            ["both", "objective", "step"], ascending=[False, True, True]
        ).iloc[0]
    else:
        selected = df.iloc[df.objective.argmin()]
    same(
        [selected.objective, selected.step, selected.code],
        [info["objective"], info["step"], info["code"]],
    )
    space = benchmark.SPACES.get(
        method, neural.SPACE if method == "bp" else pelican.SPACE
    )
    assert pelican.params(space, int(selected.code)) == info["params"]
    if method == "bp":
        assert info["replay_max_delta"] < 1e-7
    if deep and not method.startswith("resp_"):
        warm = benchmark.INIT.get(
            method, neural.WARM if method == "bp" else pelican.INITIAL
        )
        it = pelican.poa(space, info["seed"], np.array(warm), method == "diverse")
        proposal = next(it)
        for row in df.itertuples():
            assert proposal == (row.code, row.phase, row.calls), (
                path,
                row.step,
                proposal,
            )
            try:
                proposal = it.send(row.objective)
            except StopIteration:
                assert row.step == 240
                proposal = None
        assert proposal is None
    oof = read(path / "inner.csv")
    check_inner(oof, folds, method)
    rmse = [
        np.sqrt(np.square(a.reference - a.prediction).mean())
        for _, a in oof.groupby("repeat")
    ]
    same(
        rmse,
        selected[["r1", "r2", "r3"]].to_numpy(float),
        1e-8 if method == "bp" else 2e-12,
    )
    pred = read(path / "pred.csv")
    equal(pred.group, IDS)
    equal(pred.loc[pred.role == "test", "group"], v)
    equal(pred.loc[pred.role == "train", "group"], t)
    if deep and method not in (*benchmark.SPACES, "bp"):
        same(pred.prediction, refit_point(method, info["params"], t, IDS))
        preds = [
            refit_point(method, info["params"], a, targets(b, method)[0])
            for _, _, a, b in folds
        ]
        same(oof.prediction, np.concatenate(preds))
    return pred.prediction.to_numpy()


def weighted_score(y, q):
    # Independently compute the 4 equal-tail interval scores in paper Eq. (16).
    total = 0.5 * np.abs(y - q[:, 9])
    for level, j in zip(LEVELS, (4, 3, 2, 1)):
        alpha = 1 - level / 100.0
        lo, hi = q[:, j], q[:, -1 - j]
        outside = np.where(y < lo, lo - y, np.where(y > hi, y - hi, 0.0))
        total += alpha / 2 * (hi - lo + 2 * outside / alpha)
    return total / 4.5


def check_interval(task, method, folds, points, deep):
    t, v = folds_for(task)
    path = interval.ROOT / method / task
    first, second, direct = interval.KINDS[method]
    cfg = config(path / "best.json")
    base = config(point.where(task, first) / "best.json")
    assert cfg["stage1_trace_sha256"] == base["trace_sha256"] and cfg[
        "trial_sha256"
    ] == digest(path / "trials.csv")
    assert (cfg["task"], cfg["kind"], cfg["trials"], cfg["startup"]) == (
        task,
        method,
        32,
        10,
    )
    equal(cfg["training_ids"], t)
    trial = read(path / "trials.csv")
    equal(trial.trial, np.arange(1, 33))
    assert not trial.duplicated(list(interval.SPACE)).any()
    assert trial.proposal.is_monotonic_increasing and trial.proposal.is_unique
    matrix = trial[[f"wis_{k:g}" for k in KAPPAS]].to_numpy()
    choice = np.full(len(trial), 1) if direct else np.argmin(matrix, 1)
    equal(trial.kappa, KAPPAS[choice])
    same(trial.WIS, matrix[np.arange(len(trial)), choice])
    same(trial.running_wis, trial.WIS.cummin())
    winner = trial.iloc[trial.WIS.argmin()]
    params = cfg["parameters"]
    assert winner.trial == cfg["winner"]
    for name, val in params.items():
        assert winner[name] == val and val in (
            KAPPAS if name == "kappa" else interval.SPACE[name]
        )
    oof = read(path / "inner.csv.gz")
    check_inner(oof, folds, second)
    q = oof[QCOLS].to_numpy()
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all() and q.min() >= 0
    score = weighted_score(oof.reference.to_numpy(), q).mean()
    same([winner.WIS, cfg["inner_wis"]], [score, score])
    pred = read(path / "pred.csv.gz")
    q = pred[QCOLS].to_numpy()
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all() and q.min() >= 0
    assert set(pred.variant) == (
        {"complete"} if direct else {"complete", *interval.OFF}
    )
    if deep:
        p = base["params"]
        replay = []
        for r, k, a, b in folds:
            item = interval.block(a, b, method, p, r, k)
            replay.append(
                interval.correct(interval.raw_quant(item, params), params["kappa"])
            )
        same(np.concatenate(replay), oof[QCOLS])
        blk = interval.block(t, IDS, method, p, -1, -1, True)
        variants = interval.outer_predictions(blk, params, method)
    for name, part in pred.groupby("variant"):
        equal(part.group, IDS)
        equal(part.loc[part.role == "test", "group"], v)
        equal(part.loc[part.role == "train", "group"], t)
        if not direct:
            same(part.mu, points[first])
        if deep:
            same(part[QCOLS], variants[name])
    if not direct:
        z = pred[pred.variant == "complete"][QCOLS].to_numpy()
        for variant, (param, default) in interval.OFF.items():
            if params[param] == default:
                same(z, pred[pred.variant == variant][QCOLS])
    return len(pred) + len(oof)


def inspect_task(spec):
    task, deep = spec
    try:
        folds = check_splits(task)
        resampled = task.startswith("ward_")
        keys = (
            ["poa", "mixed"] if resampled else [k for k in POINTS if task in tasks(k)]
        )
        points = {k: check_point(task, k, folds, deep) for k in keys}
        dist = [k for k in DISTS if task in tasks(k, True)]
        count = sum(check_interval(task, k, folds, points, deep) for k in dist)
        xgb_count = sum(k not in (*benchmark.SPACES, "bp") for k in points)
        return [
            len(keys),
            sum(not k.startswith("resp_") for k in keys),
            xgb_count,
            len(dist),
            count,
        ]
    except Exception as exc:
        raise RuntimeError(f"Failed while checking {task}") from exc


def check_tasks(deep, workers):
    cases = [*index(), *[f"ward_{seed}" for seed in resplit.SEEDS]]
    total = np.zeros(5, int)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, row in enumerate(
            pool.map(inspect_task, [(case, deep) for case in cases]), 1
        ):
            total += row
            if j % 25 == 0 or j == len(cases):
                print("Checked", j, "/", len(cases), "outer partitions")
    point_count, searches, trees, quantiles, rows = map(int, total)
    assert point_count == 1028 and searches == 994 and quantiles == 586
    return {
        "standard_tasks": len(index()),
        "resampling_tasks": len(resplit.SEEDS),
        "inner_partitions": len(cases) * 15,
        "point_results": point_count,
        "pelican_searches": searches,
        "distinct_trials_per_poa": 240,
        "response_filters": point_count - searches,
        "refitted_xgb_winners": trees * 16 if deep else 0,
        "tpe_searches": quantiles,
        "distinct_trials_per_tpe": 32,
        "ordered_19_quantile_vectors": rows,
        "refitted_interval_winner_folds": quantiles * 16 if deep else 0,
    }


def design_rows(df, design):
    return df[df.suite.isin(["cv", "cv_more"] if design == "five20" else [design])]


def abc(row, y, p):
    assert len(y) == len(p) == row.N
    same(
        [row.rmse, row.mae, row.r2],
        [root_mean_squared_error(y, p), mean_absolute_error(y, p), r2_score(y, p)],
    )
    e = np.asarray(p) - np.asarray(y)
    same([row.mse, row.bias, row.worst], [np.mean(e * e), np.mean(e), np.max(abs(e))])


def check_maps():
    d = read(OUT / "outer_targets.csv.gz")
    b = read(OUT / "inner_targets.csv.gz")
    expect = {}
    for tag, (t, v) in index().items():
        expect[tag] = [(t, v), list(inner(t, near=group(tag) == "near"))]
    assert len(d) == len(index()) * 98 and len(b) == sum(
        len(t) * 15 for t, _ in index().values()
    )
    _, means, *_ = inputs()
    for (tag, role), a in d.groupby(["task", "role"]):
        ids = expect[tag][0][role == "test"]
        equal(a.group, ids)
        same(a.y, means[ids])
        same(a.typical, independent(ids))
    for (tag, r, k, role), a in b.groupby(["task", "repeat", "fold", "role"]):
        ids = expect[tag][1][r * 5 + k][2 + (role == "valid")]
        equal(a.group, ids)
        same(a.mean_m, means[ids])
        same(a.typical_m, independent(ids))
    return {"outer_label_rows": len(d), "inner_label_rows": len(b)}


def check_scores():
    raw = data()[0]
    df = read(PRED / "point_all.csv.gz")
    expected = read(OUT / "outer_targets.csv.gz")
    assert len(df) == len(expected)
    for k in ("group", "task", "role"):
        equal(expected[k], df[k])
    same(df.typical, expected.typical)
    same(df.y, expected.y)
    equal(df.dual.isna(), df.means.isna())
    z = df[df.means.notna()]
    same(z.dual, 0.70 * z.poa + 0.30 * z.means)
    same(df.mixture_label, 0.70 * df.typical + 0.30 * df.y)
    records = read(PRED / "point_metrics.csv")
    for (design, role, target), h in records.groupby(["design", "role", "target"]):
        sub = design_rows(df, design)
        sub = sub[sub.role == role]
        if target == "events":
            sub = sub.merge(raw[["group", "x50_m"]], on="group")
        col = {
            "means": "y",
            "typical": "typical",
            "mixed_label": "mixture_label",
            "events": "x50_m",
        }[target]
        for row in h.itertuples():
            if design == "inner":
                a = read(point.where("fixed", row.method) / "inner.csv")
                abc(row, a.reference, a.prediction)
            else:
                abc(row, sub[col], sub[row.method])
    for task, sub in df.groupby("task"):
        for k in POINTS:
            if task in tasks(k):
                same(
                    sub.sort_values("group")[k],
                    read(point.where(task, k) / "pred.csv").prediction,
                )
    for scheme, count in [("cv", 3), ("five20", 20), ("near", 5), ("balanced", 20)]:
        a = design_rows(df[df.role == "test"], scheme)
        equal(a.groupby("group").size(), np.full(98, count))
    return {"point_score_rows": len(records), "point_prediction_rows": len(df)}


def check_resplits():
    scores = read(resplit.DEST / "scores.csv")
    f = read(resplit.DEST / "predictions.csv.gz")
    assert len(f) == 201 * 20 and len(scores) == 201 * 6
    clusters = data()[1].cluster.to_numpy()
    quota = np.bincount(clusters[index()["fixed"][1]])
    for seed, a in f.groupby("seed"):
        name = "fixed" if seed == 42 else f"ward_{seed}"
        t, v = folds_for(name)
        equal(v, a.group)
        equal(quota, np.bincount(clusters[v]))
        same(independent(v), a.typical)
        same(inputs()[1][v], a.y)
        for m in ("poa", "mixed"):
            df = read(point.where(name, m) / "pred.csv")
            equal(t, df.loc[df.role == "train", "group"])
            same(a[m], df.prediction.to_numpy()[v])
        for row in scores[scores.seed == seed].itertuples():
            abc(row, a[row.target], a[row.method])
    for row in read(resplit.DEST / "summary.csv").itertuples():
        sub = scores[(scores.method == row.method) & (scores.target == row.target)]
        vals = sub.loc[sub.seed != 42, row.metric]
        fixed = sub.loc[sub.seed == 42, row.metric].item()
        ge = (vals >= fixed) if row.metric == "r2" else (vals <= fixed)
        same(
            [row.fixed, row.mean, row.p10, row.median, row.p90, row.at_least_as_good],
            [fixed, vals.mean(), *np.percentile(vals, [10, 50, 90]), ge.sum()],
        )
    return {"repartition_scores": len(scores), "repartition_rows": len(f)}


def check_grids():
    p = OUT / "stability"
    f = read(p / "seeds.csv")
    traces = np.load(p / "traces.npz")
    assert traces["codes"].shape == (320, 240) and len(f) == 320
    for (name, method), sub in f.groupby(["task", "kind"]):
        grid = read(p / f"{name}_{method}.csv.gz")
        equal(grid.code, np.arange(8192))
        vals = grid.objective.to_numpy()
        same(vals, grid[["r1", "r2", "r3"]].mean(axis=1))
        chosen = traces["codes"][sub.index]
        scores = vals[chosen]
        same(traces["running"][sub.index], np.minimum.accumulate(scores, axis=1))
        same(sub.objective, np.min(scores, axis=1))
        same(sub.regret_mm, (sub.objective - vals.min()) * 1000)
        for row in sub.itertuples():
            code = traces["codes"][row.Index]
            assert len(np.unique(code)) == 240 and code[row.best_at - 1] == row.code
            if row.seed == SEED and row.method == "POA":
                table = read(point.where(name, method) / "trace.csv")
                equal(code, table.code)
                same(vals[code], table.objective)
    return {"complete_grid_rows": 4 * 8192, "seed_replays": len(f)}


def numerical(row, y):
    left = max(0.0001, (row[1] - row[0]) / np.log(2.5))
    right = max(0.0001, (row[-1] - row[-2]) / np.log(2.5))

    def cdf_at(x):
        if x < 0:
            return 0.0
        if x < row[0]:
            return 0.01 * np.exp((x - row[0]) / left)
        if x > row[-1]:
            return 1 - 0.01 * np.exp((row[-1] - x) / right)
        return np.interp(x, row, TAU)

    stop = max(y, row[-1] + right * 40)
    # Integrate each piece separately to avoid quadrature stepping over an exponential tail.
    points = np.unique(
        np.r_[0, y, row, stop, max(0, row[0] - left * 40), row[-1] + right * 10]
    )
    ans = sum(
        quad(
            lambda x: (cdf_at(x) - float(x >= y)) ** 2,
            a,
            b,
            epsabs=1.0e-14,
            epsrel=1.0e-12,
        )[0]
        for a, b in pairwise(points)
    )
    return 1 - cdf_at(0.20), ans


def check_distribution():
    from .distribution import crps

    inc = read(PRED / "interval_scores.csv.gz")
    qlist = []
    for method in DISTS:
        for task in tasks(method, True):
            path = interval.ROOT / method / task
            # Same binary-to-decimal parser as used in the released scoring tables.
            df = pd.read_csv(path / "pred.csv.gz")
            if task not in ("fixed", "full"):
                df = df[df.role == "test"]
            qlist.append(df.assign(method=method, task=task))
    keys = ["task", "role", "group", "method", "variant"]
    stacked = pd.concat(qlist, ignore_index=True)
    a = inc[inc.task != "inner"].merge(
        stacked[keys + QCOLS], on=keys, how="left", validate="many_to_one"
    )
    assert len(a) == len(inc[inc.task != "inner"])
    tests = [a]
    for method in DISTS:
        q = pd.read_csv(interval.ROOT / method / "fixed" / "inner.csv.gz")
        x = inc[(inc.task == "inner") & (inc.method == method)].reset_index(drop=True)
        equal(x.group, q.group)
        same(x.ref, q.reference)
        tests.append(pd.concat([x, q[QCOLS]], axis=1))
    full = pd.concat(tests, ignore_index=True)
    ref = full.ref.to_numpy()
    q = full[QCOLS].to_numpy()
    assert np.all(np.isfinite(q)) and len(q) == len(inc)
    same(weighted_score(ref, q), full.wis)
    same(crps(ref, q), full.crps)
    equal((ref > 0.2).astype(int), full.event)
    same((full.prob - full.event) ** 2, full.brier)
    same((full.base - full.event) ** 2, full.brier_base)
    for k, j in zip(LEVELS, (4, 3, 2, 1)):
        lo, hi = q[:, j], q[:, -1 - j]
        equal((lo <= ref) & (hi >= ref), full[f"hit{k}"])
        same(hi - lo, full[f"width{k}"])
    rows = read(PRED / "interval_metrics.csv")
    for name, t in rows.groupby("design"):
        records = design_rows(full, name).groupby(
            ["role", "method", "target", "variant"]
        )
        for row in t.itertuples():
            h = records.get_group((row.role, row.method, row.target, row.variant))
            assert row.N == len(h)
            same(
                [
                    row.wis,
                    row.crps,
                    row.brier,
                    row.base,
                    row.actual_freq,
                    row.pred_prob,
                ],
                h[["wis", "crps", "brier", "brier_base", "event", "prob"]]
                .mean()
                .to_numpy(),
            )
            for k in LEVELS:
                same(
                    [getattr(row, f"picp{k}"), getattr(row, f"mpiw{k}")],
                    [h[f"hit{k}"].mean(), h[f"width{k}"].mean()],
                )
    idx = np.unique(
        np.r_[
            np.linspace(0, len(q) - 1, 300, dtype=int),
            full.groupby(["method", "variant"]).head(1).index,
            full[
                (full.method == "rq")
                & (full.target == "typical")
                & (full.role == "test")
                & (full.task == "fixed")
            ].index,
        ]
    )
    values = np.array([numerical(q[k], ref[k]) for k in idx])
    diff = abs(full.loc[idx, ["prob", "crps"]].to_numpy() - values)
    assert diff.max() < 3.0e-10, diff.max()
    return {
        "interval_metrics": len(rows),
        "interval_score_rows": len(q),
        "independent_quadrature_cases": len(idx),
        "max_numerical_CDF_gap": float(diff[:, 0].max()),
        "max_numerical_CRPS_gap_m": float(diff[:, 1].max()),
    }


def check_augmentation():
    nrows = 0
    for file in PRED.glob("augmented_*.csv"):
        _, task, method = file.stem.split("_")
        info = config(interval.ROOT / method / task / "best.json")
        t, _ = index()[task]
        a = read(file)
        ids, ref = targets(t, info["stage2"])
        n = info["train_N"]
        assert len(a) == info["train_aug_N"] and len(ids) == n
        reps = len(a) // n
        equal(a.group, np.tile(ids, reps))
        same(a.target, np.tile(ref, reps))
        same(a.target - a.mu, a.residual)
        same(a.z, a.residual / np.maximum(0.02, a.mu) ** info["parameters"]["beta"])
        same(a.weight, 1.0 / reps)
        x = inputs()[0][ids]
        z = np.c_[x[:, 0:2], x[:, 2] * x[:, 3], x[:, 4:]]
        copies = (
            a[["s_b", "h_b", "t_d", "pf", "x_b", "e_gpa"]]
            .to_numpy()
            .reshape(reps, n, 6)
        )
        same(copies[0], z)
        same(copies[:, :, 5], np.tile(z[:, 5], (reps, 1)))
        assert np.max(abs(copies / z - 1.0)) <= info["parameters"]["jitter"] + 1.0e-13
        nrows += len(a)
    return {"augmented_rows_checked": nrows}


def check_bootstrap():
    b = read(PRED / "bootstrap.csv")
    metrics = read(PRED / "point_metrics.csv")
    q = read(PRED / "interval_metrics.csv")
    p = metrics[(metrics.design == "cv") & (metrics.role == "test")].set_index(
        ["target", "method"]
    )
    h = q[(q.design == "cv") & (q.role == "test")].set_index(
        ["target", "method", "variant"]
    )
    for row in b.itertuples():
        if row.scope == "point":
            diff = (
                p.loc[(row.target, row.first), row.metric]
                - p.loc[(row.target, row.second), row.metric]
            )
        else:
            alt = (
                (row.first, "complete")
                if row.first.startswith("direct")
                else (row.second, row.first)
            )
            diff = (
                h.loc[(row.target, *alt), row.metric]
                - h.loc[(row.target, row.second, "complete"), row.metric]
            )
        same(diff, row.observed)
        assert row.low <= row.median <= row.high and row.n_valid <= 50000
    # Independent CPU verification of all 50,000 paired draws for the E-only comparison.
    scores = read(PRED / "point_all.csv.gz")
    scores = scores[(scores.suite == "cv") & (scores.role == "test")]
    g = scores.assign(
        err1=(scores.poa - scores.typical) ** 2,
        err2=(scores.typical_e - scores.typical) ** 2,
        n0=1,
    )
    for level in ["group", "source", "e_gpa"]:
        m = g.groupby(level)[["err1", "err2", "n0"]].sum().to_numpy()
        u = len(m)
        draws = np.random.default_rng(814173 + u).multinomial(
            u, np.full(u, 1 / u), size=50000
        )
        p1, p2, n = (draws @ m).T
        delta = np.sqrt(p1 / n) - np.sqrt(p2 / n)
        row = b[
            (b.scope == "point")
            & (b.target == "typical")
            & (b["second"] == "typical_e")
            & (b.cluster == level)
            & (b.metric == "rmse")
        ].iloc[0]
        same([row.low, row["median"], row.high], np.percentile(delta, [2.5, 50, 97.5]))
    return {"paired_differences": len(b), "cpu_draws_checked": 150000}


def check_released_tables():
    metrics = read(PRED / "point_metrics.csv").set_index(
        ["design", "role", "method", "target"]
    )
    band = read(PRED / "interval_metrics.csv").set_index(
        ["design", "role", "method", "target", "variant"]
    )
    raw = data()[0]
    names = {"typical_m": "typical", "mean_m": "means", "x50_m": "events"}
    rows = read(OUT / "core/scores.csv")

    def compare(row, stage, role, method, typ, evt):
        key = names[row.target]
        ref = metrics.loc[(stage, role, method, key)]
        same([row.N, row.rmse_m, row.mae_m, row.r2], [ref.N, ref.rmse, ref.mae, ref.r2])
        if key != "means":
            variant = typ if key == "typical" else evt
            q = band.loc[(stage, role, variant, key, "complete")]
            same([row.wis_m, row.crps_m, row.brier], [q.wis, q.crps, q.brier])
            for level in LEVELS:
                same(
                    [getattr(row, f"picp{level}"), getattr(row, f"mpiw{level}_m")],
                    [q[f"picp{level}"], q[f"mpiw{level}"]],
                )

    assert len(rows) == 12
    for row in rows.itertuples():
        compare(row, row.stage, row.subset, "poa", "rq", "actual")
    cases = 0
    for stage in ("fixed", "full"):
        for method, (tree, typ, evt) in METHODS.items():
            tab, g, events = evaluate(raw, Model(stage, method))
            equal(g.loc[g.subset == "new", "group"], index()[stage][1])
            equal(events.sample_id, raw.sample_id)
            for row in tab.itertuples():
                role = "train" if row.subset == "seen" else "test"
                compare(row, stage, role, tree, typ, evt)
                cases += 1
            if method == "poa":
                for part, d in g.groupby("subset"):
                    role = "train" if part == "seen" else "test"
                    src = read(OUT / "adjusted" / f"{stage}_{role}_{len(d)}.csv")
                    assert list(src.columns) == ["sample_id", *FIELDS, "x50_typical_m"]
                    equal(src.sample_id, d.members)
                    same(src[FIELDS], d[FIELDS])
                    same(src.x50_typical_m, d.typical_m)
    return {
        "core_table_rows_checked": len(rows),
        "portable_metric_checks": cases,
        "derived_tables": 3,
    }


def check_portable():
    _raw, d, *_ = data()
    maximum = 0.0
    for task in ("fixed", "full"):
        for method, (tree, typ, evt) in METHODS.items():
            model = Model(task, method)
            f = d[FIELDS].copy()
            scores = model.predict(f, details=True)
            equal(scores.index[scores.match == "new"], index()[task][1])
            equal(scores.index[scores.match == "seen_original"], index()[task][0])
            train_row = f.iloc[[index()[task][0][0]]].copy()
            train_row["b_d"] *= 2.0
            train_row["t_b"] /= 2.0
            assert model.predict(train_row).match.item() == "seen_effective"
            pred = read(point.where(task, tree) / "pred.csv")
            same(scores.x50_typical_m, pred.prediction)
            for label, name in [("typical", typ), ("event", evt)]:
                tab = read(interval.ROOT / name / task / "pred.csv.gz")
                q = tab[tab.variant == "complete"][QCOLS].to_numpy()
                actual = scores[[label + "_" + col + "_m" for col in QCOLS]].to_numpy()
                same(actual, q)
                maximum = max(maximum, np.max(abs(actual - q)))
            chosen = [18, 7, 61, 20]
            no_label = model.predict(f.iloc[chosen].assign(x50_m=1.0e5), details=True)
            pd.testing.assert_frame_equal(
                no_label.drop(columns="sample_id"),
                scores.iloc[chosen].reset_index(drop=True).drop(columns="sample_id"),
            )
            assert (
                model.predict(f.iloc[:1].assign(e_gpa=28.79)).check.item() == "unseen_E"
            )
            if task == "full" and method == "poa":
                assert (~scores.pf_used).all()
            for bad in (0.0, np.nan, -1.0, np.inf):
                try:
                    model.predict(f.iloc[:1].assign(pf=bad))
                except ValueError:
                    continue
                raise AssertionError("An invalid input reached the fitted model.")
    return {
        "portable_variants": len(METHODS) * 2,
        "portable_inputs": 98,
        "max_quantile_reload_error_m": maximum,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Also replay POA proposals and refit each selected XGBoost and interval winner.",
    )
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    report = {"deep": args.deep}
    report.update(check_raw())
    report.update(check_tasks(args.deep, args.workers))
    for check in [
        check_maps,
        check_scores,
        check_resplits,
        check_grids,
        check_distribution,
        check_augmentation,
        check_bootstrap,
        check_portable,
        check_released_tables,
    ]:
        results = check()
        print(check.__name__, results, flush=True)
        report.update(results)
    report["passed"] = True
    filename = "verification.json" if args.deep else "verification_quick.json"
    write(OUT / filename, report)
    print("All checks passed.", filename)


if __name__ == "__main__":
    main()
