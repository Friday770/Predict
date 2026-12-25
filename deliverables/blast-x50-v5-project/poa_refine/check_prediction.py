"""Audit deployed estimates and intervals, input separation, and defensive validation."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, index, write
from poa_typical.distribution import QCOLS
from retrain.consensus import labels

from .base import OUT
from .batch import forward
from .engine import BATCH, METHODS
from .predict import COLUMNS, MODELS, Model
from .validate import evaluate


def expect_error(fn):
    try:
        fn()
    except (ValueError, ArithmeticError):
        return
    raise AssertionError("Expected invalid input to be rejected")


def run(source, output, benchmark=True, plus=False):
    raw, _d, x, y, _n = data()
    ref = pd.read_csv(OUT / "core" / "predictions.csv.gz")
    dist = pd.read_csv(OUT / "core" / "quantiles.csv.gz")
    from .experimental import MODELS_OUT, compare

    checks = []
    timings = []
    rng = np.random.default_rng(143520)
    q = pd.DataFrame(x, columns=COLUMNS)
    X = np.vstack([x, x[:21]])
    Y = np.r_[y, y[:21]]
    big = forward(X, Y)
    np.testing.assert_allclose(
        big, labels(X, Y, np.ones(len(Y)))[0]["consensus"], rtol=0, atol=5.0e-15
    )
    for stage in ["fixed", "full"]:
        train, val = index()[stage]
        subset = ref[ref.task.eq(stage)].sort_values("group")
        for ids in [train, val]:
            if not len(ids):
                continue
            control = compare(q.iloc[ids], stage, source)
            for key in MODELS_OUT:
                if key not in subset and not plus:
                    continue
                np.testing.assert_allclose(
                    control[key + "_m"], subset.iloc[ids][key], atol=1.0e-12, rtol=0
                )
        for kind in METHODS + (["capmat"] if plus else []):
            model = Model(stage, kind, source)
            rows, groups, events = evaluate(raw, model)
            np.testing.assert_array_equal(np.where(groups["subset"] == "new")[0], val)
            np.testing.assert_array_equal(groups.group, subset.group)
            err = np.max(abs(groups.x50_typical_m.to_numpy() - subset[kind].to_numpy()))
            np.testing.assert_allclose(
                groups.typical_m, subset.typical, rtol=0, atol=2.0e-14
            )
            assert err < 1.0e-12
            qerr = 0.0
            for typ in ["typical", "event"]:
                match = dist[
                    dist.task.eq(stage) & dist.method.eq(kind) & dist.target.eq(typ)
                ].sort_values("group")
                predicted = groups[[f"{typ}_{j}_m" for j in QCOLS]].to_numpy()
                qerr = max(qerr, np.max(abs(predicted - match[QCOLS].to_numpy())))
                assert qerr < 1.0e-12
                np.testing.assert_allclose(
                    groups[typ + "_p_gt"], match.p_gt_020, rtol=0, atol=2.0e-11
                )
                assert (
                    (groups[typ + "_p_gt"] >= 0) & (groups[typ + "_p_gt"] <= 1)
                ).all()
            framed = q.copy()
            framed["batch_id"] = 1
            framed.loc[train, "batch_id"] = 2
            framed["sample_id"] = np.arange(len(x))
            framed["x50_m"] = rng.normal(size=len(q))
            full = model.predict(framed)
            np.testing.assert_allclose(
                full.x50_typical_m, groups.x50_typical_m, rtol=0, atol=1.0e-13
            )
            reordered = pd.concat([framed, framed.iloc[:15], framed.iloc[-4:]]).sample(
                frac=1, random_state=71
            )
            p = model.predict(reordered)
            np.testing.assert_allclose(
                p.x50_typical_m,
                full.x50_typical_m.iloc[p.sample_id.to_numpy()],
                rtol=0,
                atol=3.0e-14,
            )
            if kind not in BATCH:
                np.testing.assert_allclose(
                    model.point(x)[0], full.x50_typical_m, rtol=0, atol=1.0e-13
                )
            raw_new = raw.copy()
            raw_new.loc[raw_new.group.isin(val), "x50_m"] *= 2
            _, g2, _ = evaluate(raw_new, model)
            np.testing.assert_allclose(
                g2.x50_typical_m, groups.x50_typical_m, rtol=0, atol=0
            )
            np.testing.assert_allclose(
                g2.iloc[train].typical_m, groups.iloc[train].typical_m, rtol=0, atol=0
            )
            unknown = q.iloc[[0]].copy()
            unknown["e_gpa"] = 17.8
            assert model.predict(unknown).check.iloc[0] == "unseen_E"
            expect_error(lambda model=model: model.predict(q.drop(columns="pf")))
            expect_error(lambda model=model: model.predict(q.iloc[:0]))
            for bad in [0, -1, np.nan, np.inf]:
                expect_error(
                    lambda model=model, bad=bad: model.predict(
                        q.iloc[:2].assign(pf=bad)
                    )
                )
            expect_error(lambda model=model: model.predict(q.iloc[:3], threshold=-1))
            expect_error(
                lambda model=model: model.predict(q.iloc[:3].assign(batch_id=""))
            )
            expect_error(
                lambda model=model: evaluate(raw.assign(sample_id="repeated"), model)
            )
            checks.append(
                {
                    "stage": stage,
                    "method": kind,
                    "n": len(groups),
                    "events": len(events),
                    "new": len(val),
                    "max_point_error": err,
                    "max_quantile_error": qerr,
                }
            )
            note = output / "replay" / stage / kind
            for name, values in [
                ("scores", rows),
                ("conditions", groups),
                ("observations", events),
            ]:
                csv(values, note / (name + ".csv"))
            if stage == "full" and benchmark:
                for size, ids in [
                    (1, np.arange(1)),
                    (20, index()["fixed"][1]),
                    (98, index()["full"][0]),
                ]:
                    for tag, fn in [
                        ("point", lambda model=model, ids=ids: model.point(x[ids])),
                        (
                            "point_and_interval",
                            lambda model=model, ids=ids: model.predict(q.iloc[ids]),
                        ),
                    ]:
                        fn()
                        times = []
                        for _ in range(31):
                            start = perf_counter()
                            fn()
                            times.append(1.0e3 * (perf_counter() - start))
                        timings.append(
                            {
                                "stage": stage,
                                "method": kind,
                                "n": size,
                                "task": tag,
                                "repeats": len(times),
                                "median_ms": np.median(times),
                                "p90_ms": np.quantile(times, 0.9),
                                "median_per_row_ms": np.median(times) / size,
                            }
                        )
            print(kind, stage, "point", err, "quantile", qerr)
    csv(pd.DataFrame(checks), output / "deploy_check.csv")
    if benchmark:
        csv(pd.DataFrame(timings), output / "inference_ms.csv")
    write(
        output / "deploy_check.json",
        {
            "replays": len(checks),
            "labels_excluded": True,
            "validation_partition": True,
            "explicit_batch": True,
            "permutation_and_duplicate_invariance": True,
            "large_batch_filter": True,
            "unknown_E": True,
            "invalid_input_rejected": True,
            "maximum_point_error": max(a["max_point_error"] for a in checks),
            "maximum_quantile_error": max(a["max_quantile_error"] for a in checks),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--models", type=Path, default=MODELS)
    cli.add_argument("--output", type=Path, default=OUT)
    cli.add_argument("--no-benchmark", action="store_true")
    cli.add_argument("--plus", action="store_true")
    opt = cli.parse_args()
    run(opt.models, opt.output, not opt.no_benchmark, opt.plus)
