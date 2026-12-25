"""Replay searches from inner scores, independently check label construction and selected fits.
No model files are written. Each completed split has a small resumable verification record.
"""

import argparse
import os
from collections import Counter
from time import monotonic

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from poa_refine import verify as fourth
from poa_refine.interval import build as batch_block
from poa_typical import benchmark, neural, point
from poa_typical import interval as q
from poa_typical import verify as third
from poa_typical.base import config, csv, data, digest, transform, typical, write
from poa_typical.distribution import QCOLS, correct

from .ablate_point import predict as point_removals
from .common import (
    ABLATE,
    ALL,
    COMPARE,
    FRESH,
    OUT,
    V3,
    V4,
    check_input,
    interval_path,
    point_path,
    selected,
    tasks,
)
from .interval import best_config, checked
from .score_interval import SCORES

AUDIT = OUT / "audit"
if not __debug__:
    raise RuntimeError("Run checks without -O.")


def verify_control(kind, cfg, t, splits, folder, pred):
    z = transform(data()[2])
    ids = np.arange(98)
    old = fourth.read(folder / "inner.csv")
    if kind == "bp":
        import torch

        torch.set_num_threads(1)
        options = [(cfg["width"], cfg["step_size"], cfg["l2"])]

        def do(pairs):
            a = [neural.setup(i, j, z) for i, j in pairs]
            return neural.train(a, options, [cfg["epochs"]], "cpu")[0, 0]

        ref = do([(t, ids)])[0]
        cv = do([(a, b) for r, k, a, b in splits])
        inner = np.concatenate(
            [row[: len(b)] for row, (_, _, _, b) in zip(cv, splits, strict=True)]
        )
        tol = 1e-7
    else:
        # Equality of independently computed references is checked in check_splits.
        # For refitting use the exact original FP64 label vector, since CART tie-breaking can
        # change with machine-epsilon changes to a response. Keep the alternative as a diagnostic.
        def fit(i, j):
            return benchmark.fit_predict(kind, z[i], typical(i), z[j], cfg)

        ref = fit(t, ids)
        inner = np.concatenate([fit(a, b) for r, k, a, b in splits])
        tol = 2e-12
    third.same(pred, ref, tol)
    third.same(old.prediction, inner, tol)
    return max(float(abs(pred - ref).max()), float(abs(old.prediction - inner).max()))


def points(key):
    t, _v = tasks()[key]
    third.index = tasks
    third.read = fourth.read
    mapping = third.check_splits(key)
    comparisons = []
    base = np.empty(98)
    for m in ("poa", *COMPARE, *ABLATE):
        path = point_path(key, m)
        point.ROOT = path.parents[1]
        pred = third.check_point(key, m, mapping, True)
        if m == "poa":
            base = pred
        row = config(path / "best.json")
        err = (
            verify_control(m, row["params"], t, mapping, path, pred)
            if m in COMPARE
            else None
        )
        comparisons.append(
            {
                "task": key,
                "method": m,
                "inner_N": len(t) * 3,
                "budget": row["budget"],
                "trace_sha256": row["trace_sha256"],
                "refit_control": err,
                "device": row.get("device", "cpu"),
                "bp_replay": row.get("replay_max_delta"),
            }
        )
    check = fourth.check_point((key, "batch", True))
    comparisons.append(
        {
            "task": key,
            "method": "batch",
            "inner_N": len(t) * 3,
            "budget": check["budget"],
            "trace_sha256": check["trace_sha256"],
            "refit_control": check["max_refit_error"],
            "device": "cpu",
        }
    )
    tab = point_removals(key)
    saved = fourth.read(OUT / "batch_point" / (key + ".csv"))
    for c in tab.columns:
        if c in ("role", "task", "seen_E", "group"):
            third.equal(tab[c], saved[c])
        else:
            third.same(tab[c], saved[c])
    rf = config(point_path(key, "rf") / "best.json")
    z = transform(data()[2])
    alt = benchmark.fit_predict("rf", z[t], third.independent(t), z, rf["params"])
    default = xgb.train(
        point.PARAMS,
        point.matrix(transform(data()[2][t]), typical(t)),
        num_boost_round=100,
    )
    return {
        "rows": comparisons,
        "alternative_rf": alt,
        "reference_delta": float(abs(typical(t) - third.independent(t)).max()),
        "default": default.predict(point.matrix(transform(data()[2]))),
        "poa": base,
    }


def replay_direct(trials):
    # Same TPE proposal sequence and duplicate-handling rule, using logged WIS only.
    names = [k for k in q.SPACE if k not in q.FIX]

    def sampler(**kwargs):
        return optuna.samplers.TPESampler(
            n_startup_trials=q.STARTUP, multivariate=True, **kwargs
        )

    opt = optuna.create_study(direction="minimize", sampler=sampler(seed=q.SEED))
    seen = set()
    for attempt in range(1, int(trials.proposal.max()) + 1):
        if attempt == 513:
            opt.sampler = sampler(seed=q.SEED + 1, n_ei_candidates=2)
        trial = opt.ask()
        choice = tuple(trial.suggest_categorical(k, q.SPACE[k]) for k in names)
        if choice in seen:
            opt.tell(trial, state=optuna.trial.TrialState.FAIL)
            continue
        row = trials.iloc[len(seen)]
        assert row.proposal == attempt and choice == tuple(row[names])
        seen.add(choice)
        opt.tell(trial, float(row.WIS))
    assert len(seen) == 32


def direct(key, kind, folds):
    t, v = tasks()[key]
    folder = interval_path(key, kind)
    log = fourth.read(folder / "trials.csv")
    trial_hash = digest(folder / "trials.csv")
    assert len(log) == log.trial.nunique() == 32 and log.kappa.eq(1).all()
    third.same(log.WIS, log.wis_1)
    third.same(log.running_wis, log.WIS.cummin())
    replay_direct(log)
    cases = [q.block(a, b, kind, None, r, k) for r, k, a, b in folds]
    test = q.block(t, np.arange(98), kind, None, -1, -1, True)
    errors = []
    for calibrated, source in [
        (False, folder),
        (True, OUT / "interval" / (kind + "_cal") / key),
    ]:
        meta = config(source / "best.json")
        np.testing.assert_array_equal(meta["training_ids"], t)
        assert meta["trial_sha256"] == trial_hash
        params, i, wis = best_config(log, calibrated)
        assert params == meta["parameters"] and meta["winner"] == i
        third.same(meta["inner_wis"], wis)
        vals = fourth.read(source / "inner.csv.gz")
        third.check_inner(vals, folds, q.KINDS[kind][1])
        third.same(
            third.weighted_score(
                vals.reference.to_numpy(), vals[QCOLS].to_numpy()
            ).mean(),
            wis,
        )
        inn = np.concatenate(
            [correct(q.raw_quant(b, params), params["kappa"]) for b in cases]
        )
        out = correct(q.raw_quant(test, params), params["kappa"])
        check = checked(fourth.read(source / "pred.csv.gz"), t, v)
        third.same(inn, vals[QCOLS])
        third.same(out, check)
        errors.append(
            max(
                float(abs(inn - vals[QCOLS].to_numpy()).max()),
                float(abs(out - check).max()),
            )
        )
    return {
        "task": key,
        "method": kind,
        "budget": len(log),
        "trial_sha256": trial_hash,
        "refit_error": max(errors),
    }


def intervals(key):
    t, v = tasks()[key]
    third.index = tasks
    third.read = fourth.read
    folds = third.check_splits(key)
    info = []
    prior = point_path(key, "poa")
    frozen = fourth.read(prior / "pred.csv").prediction.to_numpy()
    point.ROOT = prior.parents[1]
    q.ROOT = (OUT if key in FRESH else V3) / "interval"
    for form, direct_name, residual in [
        ("typical", "direct", "rq"),
        ("event", "direct_events", "actual"),
    ]:
        info.append(direct(key, direct_name, folds))
        folder = q.ROOT / residual / key
        third.check_interval(key, residual, folds, {"poa": frozen}, True)
        fourth.replay_tpe(fourth.read(folder / "trials.csv"))
        info.append(
            {
                "task": key,
                "method": residual,
                "budget": 32,
                "trial_sha256": digest(folder / "trials.csv"),
            }
        )
        rec = fourth.check_interval((key, "batch", form, True))
        original = interval_path(key, form)
        options = config(original / "best.json")["parameters"]
        params = config(point_path(key, "batch") / "best.json")["params"]
        step = batch_block("batch", form, t, v, {"batch": params}, -1, -1, True)
        ref = fourth.read(OUT / "interval" / ("batch_" + form) / key / "pred.csv.gz")
        rebuilt = 0.0
        for variant in ["complete", *q.OFF]:
            cfg = options.copy()
            if variant in q.OFF:
                field, value = q.OFF[variant]
                cfg[field] = value
            a = correct(q.raw_quant(step, cfg), cfg["kappa"])
            b = checked(ref[ref.variant == variant], t, v)
            third.same(a, b)
            rebuilt = max(rebuilt, float(abs(a - b).max()))
        info.append(
            {
                "task": key,
                "method": "batch_" + form,
                "budget": 32,
                "trial_sha256": digest(original / "trials.csv"),
                "refit_error": max(rec.get("max_refit_error", 0.0), rebuilt),
            }
        )
    return {"rows": info}


def job(pair):
    kind, key = pair
    dest = AUDIT / kind / (key + ".json")
    if dest.is_file():
        return kind, key, "cached"
    t0 = monotonic()
    result = (points if kind == "point" else intervals)(key)
    write(dest, result)
    return kind, key, round(monotonic() - t0, 1)


def combine(kind):
    vals = [config(AUDIT / kind / (key + ".json")) for key in ALL]
    df = pd.DataFrame([r for d in vals for r in d["rows"]])
    assert df.groupby("method").size().eq(201).all()
    assert len(df) == 201 * (10 if kind == "point" else 6)
    assert df.budget.eq(240 if kind == "point" else 32).all()
    if kind == "point":
        p = pd.read_csv(
            V4 / "review/predictions.csv.gz",
            usecols=["task", "group", "poa", "default"],
        )
        frames = {k: g.sort_values("group") for k, g in p.groupby("task")}
        for key, result in zip(ALL, vals, strict=True):
            third.same(frames[key]["poa"], result["poa"])
            # Historical default predictions were serialized as shortest FP32
            # decimals. Verify both the exact model output and its CSV form.
            saved = frames[key]["default"].to_numpy()
            rebuilt = np.array(result["default"], dtype=np.float64)
            np.testing.assert_array_equal(saved.astype(np.float32), rebuilt)
            np.testing.assert_array_equal(
                saved, rebuilt.astype(np.float32).astype(str).astype(np.float64)
            )
        alt = []
        for key, d in zip(ALL, vals, strict=True):
            _t, v = tasks()[key]
            original = fourth.read(
                point_path(key, "rf") / "pred.csv"
            ).prediction.to_numpy()[v]
            alt.append(
                pd.DataFrame(
                    {
                        "task": key,
                        "group": v,
                        "typical": typical(v),
                        "original": original,
                        "alternative": np.array(d["alternative_rf"])[v],
                        "ref_max": d["reference_delta"],
                    }
                )
            )
        csv(pd.concat(alt, ignore_index=True), SCORES / "rf_rounding.csv")
    csv(df, SCORES / (kind + "_audit.csv"))
    print("Verified", kind, len(df), "searches,", int(df.budget.sum()), "valid queries")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--kind", choices=["point", "interval", "both"], default="both")
    parser.add_argument("--subset", default="all")
    parser.add_argument("--ready", action="store_true")
    args = parser.parse_args()
    check_input()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    kinds = ["point", "interval"] if args.kind == "both" else [args.kind]
    pairs = []
    for k in selected(args.subset):
        for family in kinds:
            if (AUDIT / family / (k + ".json")).exists():
                continue
            if args.ready:
                if family == "point" and not all(
                    (point_path(k, m) / "best.json").exists() for m in COMPARE + ABLATE
                ):
                    continue
                if family == "interval" and not all(
                    (OUT / "interval" / m / k / "best.json").exists()
                    for m in ["direct_cal", "direct_events_cal"]
                    + (["rq", "actual"] if k in FRESH else [])
                ):
                    continue
            pairs.append((family, k))
    print("Available tasks", Counter(m for m, k in pairs))
    if pairs:
        point.run(pairs, job, args.workers)
    if not args.ready and args.subset == "all":
        for family in kinds:
            combine(family)
