"""Independent audit of post-selection experiments and prospective scoring."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from common import MODELS, RES, ROOT, arrays
from extra_folds import OUT
from material_basis import code_hash
from material_cache import DEST, plans
from material_fit import refit_surface
from pareto_gp import digest
from predict import MODELS as KINDS
from predict import BlastPredictor
from recipe import PRIOR
from rock_cache import stamp
from src.material import predict
from validate_batch import run
from weighted import CENTER, training


def close(a, b, tol=2e-11):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def verify_iteration2(d, raw):
    jobs = plans(d)
    assert len(jobs) == 528
    expected = []
    for i, (suite, r, _, t, v) in enumerate(jobs):
        np.testing.assert_array_equal(np.sort(np.r_[t, v]), np.arange(len(d)))
        if suite == "unseen_e":
            assert set(d.e_gpa.iloc[t]).isdisjoint(d.e_gpa.iloc[v])
        if suite == "prefix":
            assert set(d.source.iloc[t]).isdisjoint(d.source.iloc[v])
        expected.extend((i, suite, r, int(g)) for g in v)
    keys = ["split_id", "suite", "repeat", "group"]
    check = pd.DataFrame(expected, columns=keys)
    assert len(check) == 7154
    assert not check.duplicated(keys[1:]).any()
    expected = check.sort_values(keys[1:]).reset_index(drop=True)
    tables = {}
    for folder in [
        "forests",
        "hier_gp",
        "rock",
        "calibration_search",
        "material",
        "domain",
        "trend",
        "neighbors",
    ]:
        data = pd.read_csv(OUT / folder / "predictions.csv")
        tables[folder] = data
        metrics = pd.read_csv(OUT / folder / "metrics.csv")
        subset = (
            expected
            if folder in ("material", "domain", "trend", "neighbors")
            else expected[expected.split_id < 267].reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(data[keys], subset)
        close(data.x50_m, d.x50_m.to_numpy()[data.group])
        np.testing.assert_array_equal(data.members, d.members.to_numpy()[data.group])
        names = (
            set(data.columns)
            - set(keys)
            - {"x50_m", "members", "source", "n", "matched", "seen_e"}
        )
        assert len(metrics) == 2 * len(names) * data.suite.nunique()
        assert not metrics.duplicated(["unit", "suite", "model"]).any()
        assert names == set(metrics.model)
        event = data.drop(columns="x50_m").merge(raw[["group", "x50_m"]], on="group")
        for unit, frame in [("event", event), ("condition", data)]:
            for suite, part in frame.groupby("suite"):
                tab = metrics[(metrics.suite == suite) & (metrics.unit == unit)]
                assert set(tab.model) == names and (tab.n == len(part)).all()
                pred = part[tab.model.tolist()].to_numpy()
                assert np.isfinite(pred).all()
                truth = np.broadcast_to(part.x50_m.to_numpy()[:, None], pred.shape)
                for fn, col in [
                    (root_mean_squared_error, "rmse"),
                    (mean_absolute_error, "mae"),
                    (r2_score, "r2"),
                ]:
                    close(fn(truth, pred, multioutput="raw_values"), tab[col])
    base = tables["material"]
    sub = base.loc[base.split_id < 267]
    for key, tab in tables.items():
        if key in ("domain", "trend", "neighbors"):
            close(tab.material, base.material)
        elif key != "material":
            close(tab.equal, sub.equal)
    close(tables["trend"].fixed, base.fixed_log)
    tag = tables["domain"]
    close(tag.loc[tag.seen_e, "top10"], base.loc[tag.seen_e, "material"])
    assert not tag.loc[tag.suite == "unseen_e", "seen_e"].any()
    close(sub.fixed_log, tables["calibration_search"].hps_both)
    close(tables["calibration_search"].rock, tables["rock"].equal_3_hps)
    selected = base[base.suite == "repeat"]
    cond = pd.read_csv(DEST / "conditions.csv").sort_values("group")
    e = selected.material.to_numpy().reshape(20, 98) - d.x50_m.to_numpy()
    close(cond.rmse, np.sqrt(np.square(e).mean(0)))
    close(cond.mae, np.abs(e).mean(0))
    close(cond.share, np.square(e).sum(0) / np.square(e).sum())
    reps = pd.read_csv(DEST / "by_repeat.csv")
    mean = (
        pd.read_csv(DEST / "metrics.csv")
        .query('unit=="condition"')
        .set_index(["suite", "model"])
    )
    for k, z in reps.groupby(["suite", "model"]):
        close(
            [np.sqrt(np.mean(z.rmse**2)), z.mae.mean(), z.r2.mean()],
            mean.loc[k, ["rmse", "mae", "r2"]].astype(float),
        )
    for row in pd.read_csv(DEST / "paired.csv").itertuples():
        truth = (
            mean.loc[(row.suite, row.model), row.metric]
            - mean.loc[(row.suite, row.reference), row.metric]
        )
        close(row.delta, truth)
        assert 0 <= row.fraction_better <= 1 and row.lower <= row.upper
    diffs = pd.read_csv(DEST / "deltas_m.csv.gz")
    assert len(diffs) == 1960 * 12 and set(diffs) == {
        "split_id",
        "group",
        "field",
        "change",
        "sign",
        "material",
        "continuous",
    }
    assert not diffs.duplicated(["split_id", "group", "field", "change", "sign"]).any()
    assert len(
        diffs.merge(
            selected[["split_id", "group"]],
            on=["split_id", "group"],
            validate="many_to_one",
        )
    ) == len(diffs)
    for row in pd.read_csv(DEST / "stability.csv").itertuples():
        a = diffs.loc[
            (diffs.field == row.feature) & (diffs.change == row.change), row.model
        ].abs()
        assert row.n == len(a) == 3920
        close(
            [row.mean_m, row.p95_m, row.max_m, row.over_5cm],
            [a.mean(), a.quantile(0.95), a.max(), (a > 0.05).mean()],
        )


def verify_search2(d):
    forest = hashlib.sha256((ROOT / "src" / "forest_oob.py").read_bytes()).hexdigest()
    gp = digest()
    code = stamp()
    history = pd.read_csv(OUT / "hier_gp" / "history.csv")
    by_fold = {i: z for i, z in history.groupby("split_id")}
    with np.load(OUT / "calibration_search" / "search.npz") as pack:
        hist = pack["histories"]
        theta = pack["params"]
        assert hist.shape == (268, 32, 64) and theta.shape == (268, 64, 3)
        assert (np.diff(hist, axis=1) <= 1e-12).all() and (abs(theta) <= 1).all()
    grid = np.arange(101) / 100
    cost = 0.003 * ((grid[:, None] - 0.65) ** 2 + grid[None, :] ** 2)
    with np.load(DEST / "surface.npz") as file:
        z = file["loss"]
        close(file["grid"], grid)
    assert z.shape == (528, 101, 101) and np.isfinite(z).all()
    assert code_hash() == json.loads((DEST / "parameters.json").read_text())["code"]
    params = pd.read_csv(DEST / "selected.csv").set_index(["split_id", "model"])
    assert len(params) == 528 * 6 and params.index.is_unique
    preds = {
        i: a.sort_values("group")
        for i, a in pd.read_csv(DEST / "predictions.csv").groupby("split_id")
    }
    assert len(preds) == 527
    x, y = arrays(d)
    n = d.n.to_numpy()
    config = json.loads((MODELS / "material.json").read_text())
    assert config["training_groups"] == len(d)
    for i, (suite, _, _, t, v) in enumerate(plans(d)):
        for folder, key, tag, count in [
            ("forests", "stamp", forest, 267),
            ("hier_gp", "stamp", gp, 268),
            ("calibration_search", "code", code, 268),
            ("material", "code", code, 528),
        ]:
            if i >= count:
                continue
            with np.load(OUT / folder / "cache" / f"{i:03}.npz") as pack:
                np.testing.assert_array_equal(pack["t"], t)
                np.testing.assert_array_equal(pack["v"], v)
                assert pack[key] == tag
                if folder == "forests":
                    top = pack["keys"][np.argsort(pack["loss"])[:3]]
                    close(np.mean([pack[k] for k in top], axis=0), pack["top3_oob"])
                elif folder == "hier_gp":
                    log = pack["log"]
                    close(log, by_fold[i].iloc[:, :6])
                    assert 13 <= len(log) <= 33 and log[-1, 0] == len(log) - 1
                    assert len(log) == 33 or log[-1, -1] >= 7
                    obj = pack["obj"]
                    risk = 0.8 * obj[:, 0] + 0.2 * obj[:, 1]
                    close(risk.min(), log[-1, 1])
                    close(pack["z_nsga16"], pack["pop"][risk.argsort()[:16]])
                elif folder == "calibration_search":
                    assert pack["inner"].shape == (5, len(t), 10)
                    if len(v):
                        close(pack["outer"][:, 0], preds[i].xgb)
                else:
                    assert pack["inner"].shape == (5, len(t))
                    assert np.isfinite(pack["inner"]).all()
                    tree = pack["outer"]
        idx = np.unravel_index((z[i] + cost).argmin(), cost.shape)
        free = np.unravel_index(z[i].argmin(), cost.shape)
        choices = {
            "fixed_log": (65, 0),
            "fixed_linear": (65, 100),
            "fixed_average": (65, 50),
            "rho_log": ((z[i] + cost)[:, 0].argmin(), 0),
            "material": idx,
            "free_grid": free,
        }
        if len(v):
            m = training(x[t], y[t], n[t], CENTER, PRIOR)
            close(tree, preds[i].xgb)
        else:
            assert suite == "full"
            close(z[i], refit_surface(d, "cpu"))
        for name, (a, b) in choices.items():
            row = params.loc[(i, name)]
            assert row.suite == suite
            close(
                [row.rho, row["lambda"], row["inner"]], [grid[a], grid[b], z[i, a, b]]
            )
            if len(v) and name in ("material", "free_grid"):
                close(predict(m, x[v], tree, grid[a], grid[b]), preds[i][name])
            if not len(v) and name in ("material", "free_grid"):
                close([config[name]["rho"], config[name]["blend"]], [grid[a], grid[b]])
    api = BlastPredictor()
    assert set(api.forecast(x, "all")) == set(KINDS)
    close(api.predict(x, "continuous"), api.predict(x, "material"))
    for name in ["material", "free_grid"]:
        close(
            api.predict(x, name),
            predict(api.local, x, api.predict(x, "xgb"), **config[name]),
        )


def verify_batch():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        held = RES / "evaluation" / "heldout" / "raw_predictions.csv"
        tab, meta = run(held, folder / "audit", stage="heldout")
        assert (
            meta["observations"],
            meta["new_conditions"],
            meta["seen_conditions"],
        ) == (21, 20, 0)
        original = pd.read_csv(RES / "summary" / "scores.csv").query(
            'evaluation=="heldout"'
        )
        assert len(tab) == len(original) == 4
        cols = ["rmse", "mae", "r2", "n"]
        close(
            tab.sort_values(["unit", "model"])[cols],
            original.sort_values(["unit", "model"])[cols],
            1e-7,
        )
        # Previously used identifiers are forbidden, even if relabelled data
        # would be marked as 'seen' based on features alone.
        for path, dest in [(held, folder / "invalid"), (held, folder / "audit")]:
            try:
                run(path, dest)
            except ValueError:
                continue
            raise AssertionError("Reused ID or destination accepted")
        a = pd.read_csv(held).head(3)
        a["sample_id"] = ["0001", "0002", "0003"]
        a.loc[2, "e_gpa"] += 0.01
        a.to_csv(folder / "inputs.csv", index=False)
        tab, meta = run(folder / "inputs.csv", folder / "new")
        assert (
            meta["observations"] == 3
            and meta["new_conditions"] == meta["seen_conditions"] == 1
        )
        assert set(tab.model) == set(KINDS)
        assert tab[tab.unit == "condition"].r2.isna().all()
        assert pd.read_csv(
            folder / "new" / "observations.csv", dtype={"sample_id": str}
        ).sample_id.tolist() == list(a.sample_id)


def verify_approaches(d):
    """Cross-check trend selection and the constrained global power laws."""
    from scipy.optimize import lsq_linear

    from domain_train import KEYS, all_masks, options, solve
    from src.domain import PRIORS, RIDGES
    from trend_search import FIXED, GRID, PEN

    with np.load(OUT / "trend" / "search.npz") as pack:
        close(pack["penalty"], PEN)
        close(pack["grid"], GRID)
        loss = pack["loss"]
    assert loss.shape == (528, 2240) and np.isfinite(loss).all()
    with np.load(DEST / "surface.npz") as pack:
        close(loss[:, FIXED], pack["loss"][:, 65, 0])
    for row in pd.read_csv(OUT / "trend" / "selected.csv").itertuples():
        z = loss[row.split_id]
        assert row.best == z.argmin()
        close([row.raw_loss, row.reg_loss], [z.min(), (z + PEN).min()])
        np.testing.assert_array_equal(
            np.fromstring(row.regular16, dtype=int, sep="|"),
            (z + PEN).argsort(kind="stable")[:16],
        )
    with np.load(OUT / "domain" / "search.npz") as pack:
        loss = pack["loss"]
        coef = pack["coef"]
    assert loss.shape == (528, 2, 140) and np.isfinite(loss).all()
    assert coef.shape == (528, 140, 8) and np.isfinite(coef).all()
    assert coef[:, :, 5].max() < 1e-10 and coef[:, :, 6].min() > -1e-10
    for row in pd.read_csv(OUT / "domain" / "selected.csv").itertuples():
        risk = loss[row.split_id]
        np.testing.assert_array_equal(
            np.fromstring(row.top10, dtype=int, sep="|"),
            risk[0].argsort(kind="stable")[:10],
        )
        close(row.best_loss, risk[0].min())
    # Compare representative active-set fits with a separate SciPy solver.
    x, y = arrays(d)
    for i in [0, 260, 267, 527]:
        t = plans(d)[i][3]
        a = x[t]
        par = solve(a, y[t], all_masks(a), "cpu")
        close(par[0], coef[i], 1e-10)
        _, u, b = options(a, y[t], par)
        close(loss[i], [u, b], 1e-10)
        vals = np.log(a)
        lhs = np.column_stack([np.ones(len(t)), vals])
        xyz = np.column_stack([np.zeros(7), np.eye(7)])
        low, high = np.full(8, -np.inf), np.full(8, np.inf)
        high[5] = 0.0
        low[6] = 0.0
        for j in [0, 8, 24, 52, 76, 92, 120, 126]:
            equal_e, ridge, prior, _ = KEYS[j]
            w = (
                1 / (a[:, None, 6] == a[None, :, 6]).sum(1)
                if equal_e
                else np.ones(len(t))
            )
            mass = np.sqrt(w * len(t) / w.sum())
            z = np.sqrt(RIDGES[ridge])
            A = np.vstack([lhs * mass[:, None], z * xyz])
            b = np.r_[np.log(y[t]) * mass, z * PRIORS[prior]]
            ref = lsq_linear(A, b, bounds=(low, high), method="bvls", tol=1e-13)
            assert ref.success
            close(ref.x, coef[i, j], 1e-9)


def verify_support(d):
    from support_study import CACHE, fingerprint, make_plan

    path = OUT / "support"
    tab = pd.read_csv(path / "predictions.csv.gz", keep_default_na=False)
    plan, jobs = make_plan(d)
    pd.testing.assert_frame_equal(tab[plan.columns], plan, check_like=True)
    assert len(jobs) == 1727
    assert len(tab) == 28860 and tab.group.nunique() == 96
    stamp = fingerprint()
    groups = {i: z for i, z in tab.groupby("split_id")}
    cols = ["xgb", "material", "fixed", "equal"]
    x, y = arrays(d)
    for i, (t, v) in enumerate(jobs):
        z = groups[i]
        test = z.group.to_numpy()
        assert np.isin(test, v).all() and not np.isin(test, t).any()
        e = x[test[0], 6]
        assert np.all(x[test, 6] == e)
        assert np.all((x[t, 6] == e).sum() == z.k)
        close(z.x50_m, y[test])
        with np.load(CACHE / f"{i:04}.npz") as pack:
            assert pack["code"] == stamp
            np.testing.assert_array_equal(pack["t"], t)
            np.testing.assert_array_equal(pack["v"], v)
            order = np.searchsorted(v, test)
            close(z[cols], np.column_stack([pack[c][order] for c in cols]))
            close(z.rho, pack["rho"])
            close(z.blend, pack["blend"])
    assert set(tab.policy) == {"random", "nearest", "cover"}
    assert tab.groupby(["policy", "k"]).group.nunique().eq(96).all()
    assert tab[tab.k == 0].groupby("group").material.nunique().max() == 1
    for row in pd.read_csv(path / "metrics.csv").itertuples():
        a = tab[(tab.policy == row.policy) & (tab.k == row.k)]
        w = 1 / a.groupby("group").group.transform("size")
        truth = a.x50_m
        pred = a[row.model]
        close(
            [
                fn(truth, pred, sample_weight=w)
                for fn in [root_mean_squared_error, mean_absolute_error, r2_score]
            ],
            [row.rmse, row.mae, row.r2],
        )
