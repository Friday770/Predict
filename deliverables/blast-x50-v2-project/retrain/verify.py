"""Independent checks on the source, fold isolation, optimization, exports and reader tables."""

import json
import re
from itertools import combinations
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from retrain import sanity, workbook
from retrain.base import DATA, RESULTS, ROOT, arr, plans, read
from retrain.batch_data import trials
from retrain.clean import VERSIONS, reduce, variants
from retrain.consensus import labels
from retrain.consensus_search import configs, fold_type
from retrain.crossfit import REPS, inner_plan, stamp
from retrain.export import check_batch, check_replay
from retrain.factors import signature
from retrain.recheck import checks
from retrain.strata import adjust
from retrain.tpe import jobs as tpe_jobs
from retrain.tpe_report import identification, verify_task


def close(x, y, atol=1e-11):
    np.testing.assert_allclose(x, y, atol=atol, rtol=0)


def table(path):
    return pd.read_csv(RESULTS / path)


def info(path):
    return json.loads((RESULTS / path).read_text(encoding="utf8"))


def triple_check(x, y):
    # Scalar enumeration independent of the vectorized implementation.
    count = np.zeros(len(y), dtype=int)
    total = np.zeros(len(y))
    k = 0
    for e in np.unique(x[:, 6]):
        ix = np.flatnonzero(x[:, 6] == e)
        size = min(len(ix), 3)
        for subset in combinations(ix, size):
            ids = list(subset)
            centered = np.clip(
                y[ids], np.median(y[ids]) - 0.10, np.median(y[ids]) + 0.10
            )
            lap = np.zeros((size, size))
            for i, j in combinations(range(size), 2):
                dx = (x[ids[i], :6] - x[ids[j], :6]) / [0.2, 1.5, 8, 0.6, 0.2, 0.3]
                w = 1 / (size * np.sqrt(1 + dx @ dx))
                lap[i, i] += w
                lap[j, j] += w
                lap[i, j] -= w
                lap[j, i] -= w
            total[ids] += np.linalg.solve(np.eye(size) + 9 * lap, centered)
            count[ids] += 1
            k += 1
    assert k == 3525
    return total / count, count


def data_check(raw, d):
    x, y, n, _ = arr(d)
    z = pd.read_csv(DATA / "conditions_98.csv")
    c = pd.read_csv(DATA / "changes_110.csv")
    pd.testing.assert_frame_equal(raw, c[raw.columns])
    close(z.observed_m, y)
    close(z.n, n)
    np.testing.assert_array_equal(z.members, d.members)
    assert (d.n > 1).sum() == 8 and (d.minimum < d.maximum).sum() == 7
    close((d.maximum - d.minimum).max(), 0.16)
    close(
        np.sqrt(np.sum((raw.x50_m - y[raw.group]) ** 2) / 12),
        info("audit.json")["pooled_within_sd_m"],
    )
    pred, multi = triple_check(x, y)
    close(pred, z.consensus_m)
    close(multi, z.n_combinations)
    close(z.lite_m, adjust(x, y, n)["slope_lite"])
    close(z.bounded_m, reduce(x, y, n, "bounded"))
    assert np.all(np.abs(z.bounded_m - y) <= 0.10 / np.sqrt(n) + 1e-12)
    assert (y > 0.70).sum() == 5 and (pred > 0.70).sum() == 0
    close(c.target_group_m, y[raw.group])
    for label in ("lite", "bounded", "consensus", "typical"):
        flat = pd.read_csv(DATA / "adjusted_only" / f"blast_{label}_98.csv")
        np.testing.assert_array_equal(flat.sample_id, d.members)
        assert flat.columns.tolist() == raw.columns[:-1].tolist()
        close(flat.iloc[:, 1:-1], x)
        close(flat.x50_m, z[label + "_m"])
        close(z[label + "_delta_m"], flat.x50_m - y)
        target = flat.x50_m.values[raw.group]
        close(c[f"target_{label}_m"], target)
        prefix = "" if label == "bounded" else label + "_"
        close(c[prefix + "event_delta_m"], target - c.x50_m)
        close(c[prefix + "group_delta_m"], target - c.target_group_m)
    for row in table("review/adjustment_summary.csv").itertuples():
        col = z[row.model + "_m"]
        within = np.sqrt(
            sum(np.sum((g - g.mean()) ** 2) for _, g in col.groupby(z.e_gpa)) / (98 - 9)
        )
        close(row.within_e_sd, within)
        close(row.mean_abs_change, np.mean(abs(col - y)))
        close(row.max_abs_change, np.max(abs(col - y)))
        close(row.over_10cm, (abs(col - y) > 0.10 + 1e-10).sum())
    print("PASS 110 original events, 98 conditions, 4 adjustments, 3525 combinations")


def inner_checks(d):
    x, y, n, med = arr(d)
    orig = table("splits.csv").fillna("")
    items = plans(d)
    assert len(items) == len(orig) == 446
    key1, key2 = stamp(), signature()
    for i, (name, r, k, t, v) in enumerate(items):
        rec = orig.iloc[i]
        assert (rec.suite, rec["repeat"], rec.fold) == (name, r, k)
        for col, ix in [("train", t), ("test", v)]:
            assert rec[col] == "|".join(map(str, ix))
        np.testing.assert_array_equal(np.sort(np.r_[t, v]), np.arange(98))
        if name in ["unseen_e", "prefix"]:
            col = d.e_gpa if name == "unseen_e" else d.source
            assert not set(col[t]) & set(col[v])
        with (
            np.load(RESULTS / "crossfit" / f"{i:03}.npz") as a,
            np.load(RESULTS / "factors" / f"{i:03}.npz") as b,
        ):
            assert a["stamp"] == key1 and b["sign"] == key2
            for z, ta, tb in [(a, "t", "v"), (b, "train", "test")]:
                np.testing.assert_array_equal(z[ta], t)
                np.testing.assert_array_equal(z[tb], v)
                for part in ("inner", "outer"):
                    assert np.isfinite(z[part]).all()
            tgt = a["targets"]
            seen = np.zeros((REPS, len(t)), int)
            for j, sub, val in inner_plan(x[t, 6], name):
                assert not np.intersect1d(t[sub], t[val]).size
                seen[j, val] += 1
                u = t[val]
                refs = variants(x[u], y[u], n[u], med[u])[0]
                close(tgt[j, val], np.column_stack([refs[z] for z in VERSIONS]))
            assert (seen == 1).all()
    print("PASS 446 partitions, train / test groups, inner folds, graph targets")


def consensus_checks(d):
    x, y, n, _ = arr(d)
    out = table("consensus/swarm_predictions.csv.gz")
    items = configs(x, y, n, d)
    assert len(items) == 566
    offset = 0
    for i, (name, r, k, t, v) in enumerate(items):
        np.testing.assert_array_equal(np.sort(np.r_[t, v]), np.arange(98))
        block = out.iloc[offset : offset + len(v)]
        offset += len(v)
        if len(v):
            assert (
                (block.suite == name) & (block["repeat"] == r) & (block.fold == k)
            ).all()
            np.testing.assert_array_equal(block.group, v)
            close(block.observed, y[v])
            close(block.consensus, labels(x[v], y[v], n[v])[0]["consensus"])
        with np.load(RESULTS / "consensus" / "inner" / f"{i:03}.npz") as f:
            np.testing.assert_array_equal(f["train"], t)
            np.testing.assert_array_equal(f["test"], v)
            assert np.isfinite(f["inner"]).all() and np.isfinite(f["outer"]).all()
            ref = f["ref"]
            seen = np.zeros_like(ref)
            for j, sub, val in inner_plan(x[t, 6], fold_type(name)):
                assert not np.intersect1d(t[sub], t[val]).size
                u = t[val]
                seen[j, val] += 1
                close(ref[j, val], labels(x[u], y[u], n[u])[0]["consensus"])
            assert (seen == 1).all()
    assert offset == len(out)
    with np.load(RESULTS / "batch" / "folds.npz") as pack:
        label, assignment = pack["labels"], pack["assignment"]
        for j, trial in enumerate(trials(x, y, n)):
            np.testing.assert_array_equal(trial.assignment, assignment[j])
            close(label[j], trial.labels)
            if trial.kind == "spread" and trial.repeat == 0:
                z = pd.read_csv(DATA / "conditions_98.csv")
                close(trial.labels[:, 6], z.typical_m)
                np.testing.assert_array_equal(
                    np.array(list("ABC"))[trial.assignment], z.batch
                )
        assert len(label) == j + 1 == 60
    print(
        "PASS 566 combination fits, all inner and outer references, 60 batch assignments"
    )


def search_checks(d):
    reported = info("review/gpu_evaluations.json")
    total = 0
    for folder in ("swarm", "factors", "batch", "consensus"):
        root = RESULTS / folder
        summary = {"swarm": "configuration", "factors": "search"}.get(
            folder, "swarm_run"
        )
        run = info(f"{folder}/{summary}.json")
        parts = [root / "search.npz"]
        if folder == "swarm":
            parts = [
                root / f"progress_{i}_{run['shards']}.npz" for i in range(run["shards"])
            ]
        count = 0
        indexes = []
        for part in parts:
            with np.load(part) as f:
                hist, theta = f["path"], f["theta"]
                assert (
                    np.isfinite(hist).all() and np.max(np.diff(hist, axis=-1)) <= 1e-10
                )
                assert np.all((theta >= 0) & (theta <= 1))
                if "indexes" in f.files:
                    indexes.extend(f["indexes"])
                count += hist.size * run["particles"]
        assert count == run["eval"] == reported[f"{folder}/{summary}"]
        if indexes:
            np.testing.assert_array_equal(sorted(indexes), np.arange(446))
        total += count
        weights = pd.read_csv(
            root
            / ("coefficients.csv" if folder in ("swarm", "factors") else "weights.csv")
        )
        w = weights.filter(regex=r"^w[0-9]+$").to_numpy()
        assert w.min() >= -1e-11
        close(w.sum(1), np.ones(len(w)))
    assert total == reported["total"] == 158064640
    print(
        "PASS PSO weights, monotone best-loss trajectories,",
        total,
        "candidate evaluations",
    )
    audit = info("tpe/audit.json")
    curves = table("tpe/trajectory.csv.gz")
    specs = table("tpe/optima.csv")
    check = 0
    for i, (job, meta) in enumerate(zip(tpe_jobs(), identification(d), strict=True)):
        spec, curve, _, _ = verify_task(job, meta)
        assert spec["split"] == i and spec["trials"] == 80
        pred = curves.iloc[check : check + len(curve)]
        close(pred.loss, curve.loss)
        close(pred.minimum_so_far, curve.minimum_so_far)
        close(specs.optimum.iloc[i], spec["optimum"])
        check += len(curve)
    assert i + 1 == len(specs) == audit["tasks"] == 627
    assert check == len(curves) == audit["trials"] == 50160
    assert specs.tree_fits.sum() == audit["tree_fits"]
    print("PASS 627 TPE tasks,", check, "trials,", audit["tree_fits"], "fitted trees")


def independent_scores(row, y, p):
    y, p = np.array(y), np.array(p)
    assert len(y) == row.n == len(p)
    expected = [
        root_mean_squared_error(y, p),
        mean_absolute_error(y, p),
        r2_score(y, p),
        (p - y).mean(),
    ]
    close(expected, [row.rmse, row.mae, row.r2, row.bias_m])
    # Some files are serialized twice. Treat only exact threshold ties as ambiguous.
    e = abs(p - y)
    assert (
        np.mean(e < 0.05 - 1e-12) - 1e-12
        <= row.within_5cm
        <= np.mean(e <= 0.05 + 1e-12) + 1e-12
    )


def recompute(raw, d):
    ablation = table("ablation/predictions.csv.gz")
    refit = table("recheck/predictions.csv.gz")
    compare = table("review/predictions.csv.gz")
    cons = table("consensus/swarm_predictions.csv.gz").rename(
        columns={
            "consensus": "typical_ref",
            "fixed": "consensus",
            "pure": "consensus_only",
            "strong": "consensus_pso",
        }
    )
    batch = (
        table("batch/predictions.csv.gz")
        .query("target=='robust9'")
        .rename(
            columns={
                "design": "suite",
                "fixed": "typical",
                "pso": "typical_pso",
                "observed_m": "observed",
                "adjusted_m": "batch_ref",
            }
        )
    )
    tpe = table("tpe/predictions.csv.gz")
    first = (
        pd.read_csv(ROOT / "results/evaluation/nested/predictions.csv")
        .rename(columns={"predicted_m": "first_pso", "x50_m": "observed"})
        .assign(suite="previous")
    )
    checks_list = list(checks(d))
    robust = table("robust/predictions.csv.gz")
    for f in (refit, ablation, robust):
        assert not f.duplicated(["suite", "repeat", "group"]).any()
        assert len(checks_list) == 768
        start = 0
        for name, r, k, t, v in checks_list:
            a = f.iloc[start : start + len(v)]
            assert ((a.suite == name) & (a["repeat"] == r) & (a.fold == k)).all()
            np.testing.assert_array_equal(a.group, v)
            assert not np.intersect1d(t, v).size
            start += len(v)
        assert len(f) == start
    with np.load(RESULTS / "ablation" / "views.npz") as z:
        close(ablation.xgb_mix, z["pred"][:, 1:, :].mean((1, 2)))
        close(ablation.original_views, z["pred"][:, 0, :].mean(1))
    tables = {
        "first_pso": (first, "first_pso"),
        "point_pso": (compare, "point_pso"),
        "tpe_xgb": (tpe, "top8"),
        "typical_tpe": (tpe, "top8"),
        **{k: (refit, k) for k in ("continuous", "old_material")},
        **{k: (batch, k) for k in ("typical", "typical_pso")},
        **{k: (cons, k) for k in ("consensus", "consensus_only", "consensus_pso")},
    }
    scores = table("scorecard.csv")
    assert (
        len(scores) == 359
        and not scores.duplicated(["suite", "model", "reference"]).any()
    )
    for row in scores.itertuples():
        z, key = tables.get(row.model, (ablation, row.model))
        if row.reference == "bounded":
            z = compare
        f = z.loc[z.suite == row.suite]
        assert len(f) and not f.duplicated(["repeat", "group"]).any()
        close(f.observed, d.y.values[f.group])
        target = {
            "observed": "observed",
            "bounded": "bounded",
            "event": "x50_m",
            "consensus": "typical_ref",
            "robust9": "target_m" if row.model == "typical_tpe" else "batch_ref",
        }[row.reference]
        if row.reference == "event":
            f = f.merge(raw[["group", "x50_m"]], on="group")
        independent_scores(row, f[target], f[key])
    samples = table("ablation/scores_200.csv")
    assert len(samples) == 1600
    subset = ablation[ablation.suite == "resampling"].groupby("repeat")
    for seed, g in samples.groupby("seed"):
        f = subset.get_group(seed)
        assert len(f) == 20 and f.group.is_unique
        assert np.array_equal(
            np.bincount(d.cluster.values[f.group]),
            np.bincount(d.cluster[d.split == "test"]),
        )
        for row in g.assign(n=20).itertuples():
            independent_scores(row, f.observed, f[row.model])
    contrast = table("contrast/predictions.csv.gz")
    for row in table("contrast/metrics.csv").itertuples():
        block = contrast.loc[contrast.suite == row.suite]
        y = block["observed" if row.reference == "observed" else "typical_ref"]
        independent_scores(row, y, block[row.model])
        close(
            row.sse_reduction_vs_mean_e,
            1 - ((block[row.model] - y) ** 2).sum() / ((block.mean_e - y) ** 2).sum(),
        )
    print(
        "PASS 359 scorecard results, 1600 resampling scores, 140 controlled comparisons"
    )
    close(robust.point, refit.point)
    for row in table("robust/metrics.csv").itertuples():
        block = robust.loc[robust.suite == row.suite]
        if row.reference == "large":
            block = block[block.observed > 0.70]
        elif row.reference == "event":
            block = block.merge(raw[["group", "x50_m"]], on="group")
        y = block.x50_m if row.reference == "event" else block.observed
        independent_scores(row, y, block[row.model])
    print("PASS matched robust regression and large-size subsets")


def reader_checks():
    path = workbook.FILE
    with ZipFile(path) as zipped:
        assert zipped.testzip() is None
    book = load_workbook(path, read_only=True, data_only=True)
    assert [s.max_row for s in book] == [31, 102, 114, 24, 1964, 1964, 204, 102, 363]
    source = workbook.main_sources()
    summary = book["概览"]
    for i, (mode, ref, k) in enumerate(workbook.LINES, workbook.START + 1):
        a = source[mode]
        y = a["observed" if ref == "observed" else "typical_ref"]
        p = a[k]
        cells = next(
            summary.iter_rows(min_row=i, max_row=i, min_col=3, values_only=True)
        )
        assert cells[0] == k
        close(
            cells[1:],
            [
                len(y),
                root_mean_squared_error(y, p),
                mean_absolute_error(y, p),
                r2_score(y, p),
                (p - y).mean(),
            ],
        )
    for mode, sheet in workbook.SOURCES.items():
        z = source[mode]
        names = next(book[sheet].iter_rows(min_row=4, max_row=4, values_only=True))
        vals = pd.DataFrame(
            book[sheet].iter_rows(min_row=5, values_only=True), columns=names
        )
        close(z.observed, vals["实测均值"])
        np.testing.assert_array_equal(z.members, vals["原始编号"])
        for block, target, key in workbook.LINES:
            if mode == block:
                close(z[key], vals[key])
                if target == "consensus":
                    close(z.typical_ref, vals["典型参考"])
    book.close()
    formulas = load_workbook(path, read_only=True)
    assert (
        sum(cell.data_type == "f" for cells in formulas["概览"] for cell in cells) == 70
    )
    formulas.close()
    pdf = (RESULTS / "X50重训简报.pdf").read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page\b", pdf))
    assert pages >= 5 and pdf.startswith(b"%PDF-") and b"%%EOF" in pdf[-64:]
    for i in range(1, pages + 1):
        assert (RESULTS / "figures" / f"panel_{i}.png").read_bytes()[
            :8
        ] == b"\x89PNG\r\n\x1a\n"
    print(
        "PASS 9 Excel sheets, cached values for 70 formulas,",
        pages,
        "PDF pages and PNG files",
    )


def run():
    if not __debug__:
        raise RuntimeError("请使用未设置 -O 的 Python 进行验证。")
    raw, d = read()
    data_check(raw, d)
    inner_checks(d)
    consensus_checks(d)
    search_checks(d)
    recompute(raw, d)
    verified = {"replay": check_replay(d), **check_batch(d)}
    print(
        "PASS exported models, largest absolute prediction gap",
        max(max(u.values()) for u in verified.values()),
    )
    sanity.run()
    reader_checks()
    print("All X50 V2 checks passed.")


if __name__ == "__main__":
    run()
