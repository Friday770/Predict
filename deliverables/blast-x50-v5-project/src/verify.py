"""Independent checks of the data lineage, validation results and exported inference."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

from common import MODELS, RES, arrays, load, write_json
from predict import BlastPredictor, matrix, read_table
from prepare import DATA, FIELDS, HASH, RAW, ROOT

EV = RES / "evaluation"
SUM = RES / "summary"
SEARCH = RES / "paper_grid"
EXP = RES / "exploratory"
ALG = {"local": "predicted_m", "xgb": "paper_m"}


def close(a, b, atol=1e-11):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0)


def score(row, y, p, tol=1e-11):
    close(
        [root_mean_squared_error(y, p), mean_absolute_error(y, p), r2_score(y, p)],
        [row.rmse, row.mae, row.r2],
        tol,
    )


def verify_data(d, raw):
    for line in (DATA / "locked.sha256").read_text().splitlines():
        checksum, path = line.split()
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == checksum, path
    assert hashlib.sha256(RAW.read_bytes()).hexdigest() == HASH
    src = pd.read_csv(RAW)
    pd.testing.assert_frame_equal(src, raw[src.columns], check_dtype=False)
    assert len(raw) == 110 and raw.sample_id.is_unique and len(d) == 98
    assert not d.duplicated(FIELDS).any()
    assert d.n.sum() == 110 and (d.n > 1).sum() == 8 and (d.spread > 0).sum() == 7
    assert d["group"].tolist() == list(range(98))
    assert (
        len(d[d.split == "test"]) == 20 and d[d.split == "test"].cluster.nunique() == 9
    )
    pd.testing.assert_frame_equal(
        d[d.split == "dev"].reset_index(drop=True), load(), check_dtype=False
    )
    pd.testing.assert_frame_equal(
        d[d.n > 1].reset_index(drop=True),
        pd.read_csv(DATA / "duplicates.csv"),
        check_dtype=False,
    )
    for j, g in raw.groupby("group"):
        r = d.loc[j]
        assert len(g) == r.n and g.split.nunique() == 1 and g.split.iloc[0] == r.split
        assert "|".join(g.sample_id) == r.members
        close(g[FIELDS], np.tile(r[FIELDS].to_numpy(float), (len(g), 1)))
        close(
            [g.x50_m.mean(), g.x50_m.median(), g.x50_m.max() - g.x50_m.min()],
            [r.x50_m, r["median"], r.spread],
        )
        close(g.x50_m, np.fromstring(r.observations, sep="|"))
        close(g.within_error, g.x50_m - r.x50_m)
    audit = json.loads((DATA / "audit.json").read_text())
    close(np.mean(raw.within_error**2) ** 0.5, audit["same_input_min_rmse"])
    for r in range(5):
        fold = d[f"outer_{r}"].to_numpy()
        for j, (_, v) in enumerate(
            KFold(5, shuffle=True, random_state=r + 42101).split(d)
        ):
            np.testing.assert_array_equal(np.where(fold == j)[0], v)


def members(s):
    return set(map(int, str(s).split("|")))


def verify_splits(d):
    x = arrays(d)[0]
    near = (
        np.maximum(x[:, None, :] / x[None, :, :], x[None, :, :] / x[:, None, :]).max(2)
        <= 1.05 + 1e-12
    )
    pairs = set(zip(*np.where(np.triu(near, 1))))
    sheet = pd.read_csv(DATA / "near_pairs.csv")
    assert set(zip(sheet.a_group, sheet.b_group)) == pairs and len(pairs) == 14
    for name, n in {
        "nested": 25,
        "near": 25,
        "prefix": 10,
        "loo": 98,
        "resampling": 200,
    }.items():
        f = pd.read_csv(EV / name / "folds.csv")
        p = pd.read_csv(EV / name / "predictions.csv")
        assert len(f) == n and not p.duplicated(["repeat", "group"]).any()
        assert not f.duplicated(["repeat", "fold"]).any()
        assert len(p) == f.n_eval.sum()
        assert (np.diff(np.load(EV / name / "convergence.npy"), axis=1) <= 1e-8).all()
        for a in f.itertuples():
            t, v = members(a.train_groups), members(a.test_groups)
            assert t.isdisjoint(v) and t | v == set(range(98))
            assert len(t) == a.n_train and len(v) == a.n_eval
            b = p[(p["repeat"] == a.repeat) & (p.fold == a.fold)]
            assert set(b.group) == v
            if name == "nested":
                assert set(d.index[d[f"outer_{a.repeat}"] == a.fold]) == v
            if name == "near":
                assert all((i in v) == (j in v) for i, j in pairs)
            if name == "prefix":
                assert set(d.index[d.source == a.fold]) == v
            if name == "resampling":
                assert len(v) == 20 and 91000 <= a.repeat < 91200
                assert (
                    d.loc[list(v)].cluster.value_counts().to_dict()
                    == d[d.split == "test"].cluster.value_counts().to_dict()
                )
                score(a, b.x50_m, b.predicted_m)
                close(root_mean_squared_error(b.x50_m, b.paper_m), a.paper_rmse)
    ps = pd.read_csv(EV / "pso_check.csv")
    assert len(ps) == 27 and ps.gap_m.abs().max() < 2e-6


def verify_metrics(d, raw):
    summary = pd.read_csv(SUM / "scores.csv")
    assert (
        len(summary) == 20
        and not summary.duplicated(["evaluation", "unit", "model"]).any()
    )
    for name, group in summary.groupby("evaluation"):
        tab = pd.read_csv(EV / name / "predictions.csv")
        if name == "heldout":
            tab["repeat"] = 0
            assert set(tab.group) == set(d.group[d.split == "test"])
        close(tab.x50_m, d.x50_m.loc[tab.group])
        rec = pd.read_csv(EV / name / "raw_predictions.csv")
        assert not rec.duplicated(["sample_id", "repeat"]).any()
        close(rec.x50_m, raw.set_index("sample_id").x50_m.loc[rec.sample_id])
        merged = tab[["group", "repeat", *ALG.values()]].merge(
            raw, on="group", how="inner"
        )
        cols = ["sample_id", "repeat", "x50_m", *ALG.values()]

        def align(q, cols=cols):
            return q[cols].sort_values(["repeat", "sample_id"]).reset_index(drop=True)

        pd.testing.assert_frame_equal(align(merged), align(rec), atol=1e-12, rtol=0)
        for row in group.itertuples():
            p = tab if row.unit == "condition" else rec
            assert len(p) == row.n * row.repetitions
            assert p.groupby("repeat").size().eq(row.n).all()
            score(row, p.x50_m, p[ALG[row.model]])
            err = abs(p.x50_m - p[ALG[row.model]])
            close(
                [np.median(err), np.quantile(err, 0.9), (err <= 0.05).mean()],
                [row.median_absolute_error, row.absolute_error_p90, row.within_5cm],
            )
    assert len(pd.read_csv(EV / "nested" / "raw_predictions.csv")) == 550


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f"Invalid input was accepted by {fn}")


def verify_models(d):
    for stage, file, train in [
        ("final", "blast_x50", d),
        ("heldout", "holdout_78", load()),
    ]:
        m = BlastPredictor(stage)
        j = json.loads((MODELS / (file + ".json")).read_text())
        assert (
            j["sha256"]
            == hashlib.sha256((MODELS / (file + ".npz")).read_bytes()).hexdigest()
        )
        np.testing.assert_array_equal(m.local["groups"], train.group)
        close(m.local["x"], train[FIELDS])
        close(m.local["y"], train.x50_m)
        close(m.local["n"], train.n)
        assert j["train_groups"] == len(train)
        # A float32 round trip must not turn a known E into an unseen level.
        original = arrays(d)[0]
        reference = m.forecast(original, "all")
        notes = list(m.checks(original))
        for x in (original.astype(np.float32), np.nextafter(original, np.inf)):
            trial = m.forecast(x, "all")
            for method in reference:
                np.testing.assert_array_equal(trial[method], reference[method])
            assert list(m.checks(x)) == notes
        changed = original.copy()
        changed[:, -1] = np.round(changed[:, -1] + 0.01, 2)
        np.testing.assert_array_equal(m._inputs(changed), changed)
        assert all("未见过" in a for a in m.checks(changed))
        if stage == "heldout":
            z = pd.read_csv(EV / "heldout" / "predictions.csv")
            for model, col in ALG.items():
                close(m.predict(z[FIELDS], model), z[col], 1e-7)
            reject(m.predict, z[FIELDS], "equal")
    m = BlastPredictor()
    ids, x = read_table(ROOT / "examples" / "inputs.csv")
    z = m.forecast(x, "all")
    shuffled = m.forecast(x[::-1], "all")
    for name, p in z.items():
        close(p, shuffled[name][::-1])
        close(p, [m.predict(row, name)[0] for row in x])
        assert np.isfinite(p).all() and (p > 0).all()
    for j, sgn in [(4, -1), (5, 1)]:
        v = np.repeat(x, 73, 0)
        v[:, j] = np.tile(
            np.linspace(d[FIELDS[j]].min(), d[FIELDS[j]].max(), 73), len(x)
        )
        for name in ("xgb", "grid", "monotone"):
            pred = m.predict(v, name).reshape(len(x), -1)
            assert (sgn * np.diff(pred, axis=1) >= -1e-9).all()
    assert "未见过" in list(m.checks(x))[-1]
    assert all("训练集已有" in s for s in m.checks(arrays(d)[0]))
    for bad in [
        [],
        np.ones(6),
        np.ones(8),
        *[np.full(7, value) for value in (0, -1, np.inf, np.nan)],
    ]:
        reject(matrix, bad)
    with TemporaryDirectory() as temp:
        out = Path(temp) / "result.csv"
        cmd = [sys.executable, str(ROOT / "predict.py")]
        for prefix, stage in [("", "final"), ("heldout_", "heldout")]:
            subprocess.run(
                [
                    *cmd,
                    str(ROOT / "examples" / (prefix + "inputs.csv")),
                    "--stage",
                    stage,
                    "--model",
                    "all",
                    "-o",
                    str(out),
                ],
                cwd=temp,
                check=True,
            )
            a = pd.read_csv(out, keep_default_na=False)
            expected = pd.read_csv(
                ROOT / "examples" / (prefix + "outputs.csv"), keep_default_na=False
            )
            pd.testing.assert_frame_equal(a, expected, rtol=0, atol=1e-8)
            if stage == "heldout":
                for model, col in ALG.items():
                    close(
                        a["x50_" + model + "_m"],
                        pd.read_csv(EV / "heldout" / "predictions.csv")[col],
                        1e-7,
                    )
            else:
                assert list(a.sample_id) == ids
        for txt in [
            "x,y\n1,2\n",
            ",".join(FIELDS) + "\n",
            ",".join(FIELDS) + "\n1,2,,4,5,6,7\n",
            "a,a\n1,1\n",
        ]:
            out.write_text(txt)
            reject(read_table, out)
        path = ROOT / "examples" / "inputs.csv"
        out.write_bytes(path.read_bytes())
        run = subprocess.run(
            [*cmd, str(out), "-o", str(out)], cwd=temp, capture_output=True, check=False
        )
        assert run.returncode != 0 and out.read_bytes() == path.read_bytes()


def verify_grid(d):
    losses = np.load(SEARCH / "scores.npy")
    assert losses.shape == (26, 8192, 5) and np.isfinite(losses).all()
    close(losses[:, :, 0], losses[:, :, 2:].mean(2))
    log = pd.read_csv(SEARCH / "searches.csv")
    assert (
        len(log) == 26 * 5 * 12 and not log.duplicated(["task", "method", "run"]).any()
    )
    assert (
        not pd.read_csv(SEARCH / "configs.csv").drop(columns="index").duplicated().any()
    )
    mins = losses[:, :, 0].min(1)
    close(mins, pd.read_csv(SEARCH / "grid_best.csv").sort_values("task").inner_rmse)
    starts = {}
    for row in log.itertuples():
        assert 0 <= row.task <= 25 and 0 <= row.run < 12
        ind = np.load(
            SEARCH / "traces" / f"{row.task:02}_{row.method}_{row.run:02}.npy"
        )
        assert (
            len(ind) == len(np.unique(ind)) == 240
            and ind.max() < 8192
            and ind.min() >= 0
        )
        s = starts.setdefault((row.task, row.run), ind[:12])
        np.testing.assert_array_equal(s, ind[:12])
        loss = losses[row.task, ind, 0]
        close(loss.min(), row.inner_rmse)
        close(row.inner_rmse - mins[row.task], row.gap)
        assert row.index == ind[loss.argmin()]
        for j in (12, 30, 60, 120, 180, 240):
            close(getattr(row, "at_" + str(j)), loss[:j].min())
    out = pd.read_csv(SEARCH / "outer_predictions.csv")
    assert (
        len(out) == 490 * 63
        and not out.duplicated(["repeat", "group", "method", "run"]).any()
    )
    for r, h in out.groupby("repeat"):
        np.testing.assert_array_equal(h.fold, d[f"outer_{r}"].loc[h.group])
    close(d.x50_m.loc[out.group], out.x50_m)
    for r in pd.read_csv(SEARCH / "by_run.csv").itertuples():
        p = out[(out.method == r.method) & (out.run == r.run)]
        score(r, p.x50_m, p.predicted_m)
    old = pd.read_csv(EV / "nested" / "predictions.csv")
    new = out[out.method == "paper"].sort_values(["repeat", "group"])
    close(old.paper_m, new.predicted_m, 1e-7)


def verify_exploration(d):
    for base, file, table, field in [
        (EXP, "predictions", "metrics", "estimator"),
        (EXP, "shape_oof", "shape_metrics", "model"),
        (EXP / "context", "predictions", "metrics", "model"),
    ]:
        p = pd.read_csv(base / (file + ".csv"))
        assert not p.duplicated(["suite", "repeat", "group"]).any()
        assert p.groupby(["suite", "repeat"]).size().eq(len(d)).all()
        assert p[p.suite == "repeat"]["repeat"].nunique() == 20
        close(p.x50_m, d.x50_m.loc[p.group])
        for a in pd.read_csv(base / (table + ".csv")).itertuples():
            part = p[p.suite == a.suite]
            name = getattr(a, field)
            pred = part[name]
            # XGBoost stores float32 predictions, CSV uses their shortest decimals.
            if name == "xgb":
                pred = pred.astype(np.float32).astype(np.float64)
            score(a, part.x50_m, pred)
        if "split_id" in p:
            for a in pd.read_csv(base / "splits.csv").itertuples():
                t = members(a.train_groups)
                v = members(a.eval_groups)
                assert t.isdisjoint(v) and t | v == set(range(98))
                assert v == set(p.group[p.split_id == a.split_id])
    compare = pd.read_csv(EXP / "evolution" / "predictions.csv")
    hist = pd.read_csv(EXP / "evolution" / "history.csv")
    assert hist.split_id.nunique() == 136
    assert (hist.groupby("split_id").mean_best.diff().dropna() <= 1e-7).all()
    assert hist[hist["last"]].generation.between(10, 40).all()
    assignment = pd.read_csv(EXP / "predictions.csv")
    np.testing.assert_array_equal(
        assignment[["group", "repeat", "split_id"]],
        compare[["group", "repeat", "split_id"]],
    )
    close(compare.equal, assignment.equal)
    for a in pd.read_csv(EXP / "evolution" / "metrics.csv").itertuples():
        subset = compare[compare.suite == a.suite]
        score(a, subset.x50_m, subset[a.model])
    extrap = pd.read_csv(EXP / "transfer" / "predictions.csv")
    for a in pd.read_csv(EXP / "transfer" / "metrics.csv").itertuples():
        part = extrap[extrap.domain == a.outer]
        assert part.groupby(a.outer).fold.nunique().eq(1).all()
        assert len(part) == part.group.nunique() == 98
        score(a, part.x50_m, part[a.inner + "_inner"])
    cal = EXP / "calibration"
    z = pd.read_csv(cal / "unseen_e.csv")
    assert z.group.nunique() == len(z) == 98
    p = pd.read_csv(cal / "paired_predictions.csv.gz", keep_default_na=False)
    assert not p.duplicated(["group", "draw", "shift", "k"]).any()
    assert p.groupby(["group", "draw", "shift"]).k.nunique().eq(5).all()
    assert set(p.k) == {0, 1, 2, 3, 5} and p.group.nunique() == 96
    for (e, r, s, k), v in p.groupby(["e_gpa", "draw", "shift", "k"]):
        assert v.support.nunique() == 1
        a = members(v.support.iloc[0]) if k else set()
        assert (
            len(a) == k and a.isdisjoint(v.group) and d.e_gpa.loc[list(a)].eq(e).all()
        )
        assert len(v) == (d.e_gpa == e).sum() - 5
    for row in pd.read_csv(cal / "metrics.csv").itertuples():
        if row.study == "unseen_e":
            score(row, z.x50_m, z[row.model])
        else:
            sub = p[p.k == row.k]
            weight = 1 / sub.groupby("group").group.transform("size")
            y = sub.x50_m
            pred = sub[row.model]
            close(
                [
                    f(y, pred, sample_weight=weight)
                    for f in [root_mean_squared_error, mean_absolute_error, r2_score]
                ],
                [row.rmse, row.mae, row.r2],
            )


def verify_size(d, raw):
    path = EXP / "size"
    p = pd.read_csv(path / "predictions.csv")
    assert len(p) == 61 * 98 and not p.duplicated(["folds", "repeat", "group"]).any()
    for (nf, r), group in p.groupby(["folds", "repeat"]):
        assert len(group) == 98
        for i, (t, v) in enumerate(
            KFold(nf, shuffle=True, random_state=612071 + r).split(d)
        ):
            sub = group[group.fold == i]
            assert set(sub.group) == set(v) and sub.train_n.eq(len(t)).all()
    for a in pd.read_csv(path / "metrics.csv").itertuples():
        sub = p[p.folds == a.folds]
        if a.unit == "event":
            sub = sub.drop(columns=["x50_m"]).merge(raw[["group", "x50_m"]], on="group")
        assert len(sub) == a.repeats * (98 if a.unit == "condition" else 110)
        score(a, sub.x50_m, sub[a.model])
    ref = (
        pd.read_csv(EXP / "shape_oof.csv")
        .query("suite=='repeat'")
        .sort_values(["repeat", "group"])
    )
    close(p.loc[p.folds == 5, "monotone"], ref.monotone_mix)


def verify_tail():
    study = EXP / "large"
    results = pd.read_csv(study / "predictions.csv")
    reference = pd.read_csv(EXP / "predictions.csv")
    np.testing.assert_array_equal(
        results[["suite", "group", "repeat", "split_id"]],
        reference[["suite", "group", "repeat", "split_id"]],
    )
    close(results.power_0, reference.equal)
    options = pd.read_csv(study / "inner.csv")
    assert options.groupby("split_id").selected.sum().eq(1).all()
    for i, g in options.groupby("split_id"):
        opt = g.loc[g.inner_loss.idxmin()]
        assert opt.selected
        z = results[results.split_id == i]
        close(z.nested_power, z[f"power_{opt.power:g}"])
    for a in pd.read_csv(study / "metrics.csv").itertuples():
        subset = results[results.suite == a.suite]
        y = subset.x50_m
        p = subset[a.model]
        score(a, y, p)
        large = y > 0.70
        assert subset[large].group.nunique() == 5
        close(
            [
                root_mean_squared_error(y[large], p[large]),
                (p[large] - y[large]).mean(),
                root_mean_squared_error(y[~large], p[~large]),
                (p[large] > 0.7).mean(),
                (p[~large] > 0.7).mean(),
            ],
            [a.large_rmse, a.large_bias, a.rest_rmse, a.hit_fraction, a.false_fraction],
        )
    bysize = pd.read_csv(SUM / "by_size.csv")
    for key, part in bysize.groupby("model"):
        assert part.conditions.sum() == 98
        close(part.share_sse.sum(), 1)
        p = pd.read_csv(EV / "nested" / "predictions.csv")
        close(
            np.average(part.rmse**2, weights=part.conditions),
            np.mean((p.x50_m - p[ALG[key]]) ** 2),
        )


def verify_stability(d):
    path = EXP / "input_stability"
    estimators = ["local", "xgb", "equal", "smooth"]
    p = pd.read_csv(path / "predictions.csv")
    assert len(p) == 21 * len(d)
    assert not p.duplicated(["suite", "repeat", "group"]).any()
    close(p.x50_m, d.x50_m.loc[p.group])
    close(p.e_gpa, d.e_gpa.loc[p.group])
    a = p[p.suite == "repeat"].reset_index(drop=True)
    b = p[p.suite == "unseen_e"]
    ref = pd.read_csv(EXP / "size" / "predictions.csv").query("folds == 5")
    assert len(a) == 1960 and len(b) == 98
    assert b.groupby("e_gpa").fold.nunique().eq(1).all() and b.fold.nunique() == 9
    assert (b.nearest_e != b.e_gpa).all()
    assert p.weight.between(0, 1).all()
    for key in ["group", "repeat", "fold", "xgb", "equal", "local"]:
        close(a[key], ref[key], 5e-6 if key == "local" else 1e-7)
    unmodified = (p.nearest_e == p.e_gpa) | (p.weight == 0)
    close(p.smooth[unmodified], p.equal[unmodified])
    for (_, _, _), test in p.groupby(["suite", "repeat", "fold"]):
        levels = d.loc[~d.group.isin(test.group), "e_gpa"].unique()
        gaps = abs(np.log(test.e_gpa.to_numpy()[:, None] / levels))
        close(abs(np.log(test.e_gpa / test.nearest_e)), gaps.min(1))
        assert test.nearest_e.isin(levels).all()
    metrics = pd.read_csv(path / "metrics.csv")
    assert len(metrics) == 8 and not metrics.duplicated(["suite", "model"]).any()
    for row in metrics.itertuples():
        sub = p[p.suite == row.suite]
        assert len(sub) == row.n
        score(row, sub.x50_m, sub[row.model])
    trials = pd.read_csv(path / "deltas_m.csv.gz")
    assert len(trials) == 39200 and "x50_m" not in trials
    assert not trials.duplicated(["group", "repeat", "feature", "change", "sign"]).any()
    assert set(trials.sign) == {-1, 1}
    assert set(trials.feature) == set(FIELDS)
    assert set(trials.query("feature != 'e_gpa'").change) == {"pct1"}
    assert set(trials.query("feature == 'e_gpa'").change) == {
        "pct1",
        "pct2",
        "pct5",
        "gpa001",
    }
    mapped = trials.merge(
        a[["group", "repeat", "fold"]],
        on=["group", "repeat", "fold"],
        validate="many_to_one",
    )
    assert len(mapped) == len(trials) and np.isfinite(trials[estimators]).all().all()
    summary = pd.read_csv(path / "sensitivity.csv")
    assert (
        len(summary) == 40
        and not summary.duplicated(["model", "change", "feature"]).any()
    )
    for r in summary.itertuples():
        t = trials[(trials.feature == r.feature) & (trials.change == r.change)]
        diff = np.abs(t[r.model].to_numpy())
        assert len(diff) == r.n == 3920
        close(
            [diff.mean(), np.percentile(diff, 95), diff.max(), np.mean(diff > 0.05)],
            [r.mean_m, r.p95_m, r.max_m, r.over_5cm],
        )
    # Independently check the deployed interpolation at every observed level.
    model = BlastPredictor()
    x = arrays(d)[0]
    z = x.copy()
    z[:, 6] = np.round(z[:, 6] + 0.01, 2)
    levels = np.unique(x[:, 6])
    h = np.array(
        [
            min(np.log(1.05), min(abs(np.log(levels[levels != e] / e))) / 2)
            for e in x[:, 6]
        ]
    )
    u = np.clip(np.log(z[:, 6] / x[:, 6]) / h, 0, 1)
    w = 1 - 3 * u**2 + 2 * u**3
    expected = w * model.predict(x, "equal") + (1 - w) * model.predict(z, "equal")
    close(expected, model.predict(z, "smooth"))
    assert all("未见过" in note for note in model.checks(z))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also check the grid, optimizer traces and post-hoc studies.",
    )
    opts = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without Python's -O switch to enable the checks.")
    d = load(False)
    raw = pd.read_csv(DATA / "records.csv")
    checks = [
        (verify_data, (d, raw)),
        (verify_splits, (d,)),
        (verify_metrics, (d, raw)),
        (verify_models, (d,)),
    ]
    if opts.full:
        from verify_iteration2 import (
            verify_approaches,
            verify_batch,
            verify_iteration2,
            verify_search2,
            verify_support,
        )

        checks.extend(
            [
                (verify_grid, (d,)),
                (verify_exploration, (d,)),
                (verify_size, (d, raw)),
                (verify_tail, ()),
                (verify_stability, (d,)),
                (verify_iteration2, (d, raw)),
                (verify_search2, (d,)),
                (verify_approaches, (d,)),
                (verify_support, (d,)),
                (verify_batch, ()),
            ]
        )
    ok = []
    for func, args in checks:
        func(*args)
        ok.append(func.__name__)
        print("PASS", func.__name__)
    dest = SUM / ("verification_full.json" if opts.full else "verification.json")
    write_json(
        dest,
        {
            "passed": ok,
            "raw_sha256": HASH,
            "scores_sha256": hashlib.sha256(
                (SUM / "scores.csv").read_bytes()
            ).hexdigest(),
        },
    )


if __name__ == "__main__":
    main()
