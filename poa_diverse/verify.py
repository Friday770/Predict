"""Replay all proposal streams, refit the winning models and compare with historical runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from unittest.mock import patch

import numpy as np
import pandas as pd

from comparison_v4 import ablate_point
from comparison_v4.common import OUT as PRIOR_RUNS
from comparison_v4.common import PRIOR
from poa_refine import verify as v
from poa_refine.base import arrays, tasks
from poa_refine.interval import build
from poa_typical import interval as rq
from poa_typical.base import config, csv, data, digest, typical, write
from poa_typical.distribution import QCOLS

from .train import FORMS, INTERVAL, KEYS, METHOD, OPTIMIZER, OUT, POINT, ROOT, SEED

DEST = OUT / "verified"
SCORES = OUT / "scores"
SELECTED = "poa_diverse"
CHECKS = PRIOR_RUNS / "scores"


def frozen():
    for line in (OUT / "frozen.sha256").read_text().splitlines():
        expect, path = line.split("  ", 1)
        assert digest(ROOT.parent / path) == expect, path
    assert len(data()[0]) == 110 and len(data()[1]) == 98
    assert len(KEYS) == 202 and set(KEYS) <= tasks().keys()


def history():
    def select(file):
        f = v.read(CHECKS / file)
        return f[
            (f.model == METHOD)
            & (f.method == OPTIMIZER)
            & (f.budget == 240)
            & (f.seed == SEED)
        ]

    previous = select("optimizer_predictions.csv.gz")
    winners = select("optimizer_winners.csv").set_index("task")
    assert len(winners) == len(PRIOR) == 16 and set(winners.index) == set(PRIOR)
    rows = []
    for key in PRIOR:
        run = POINT / METHOD / key
        trace = v.read(run / "trace.csv")
        saved = PRIOR_RUNS / "optimizer" / METHOD / key / f"{SEED}.npz"
        with np.load(saved, allow_pickle=False) as d:
            assert d["seed"] == SEED
            i = d["methods"].tolist().index(OPTIMIZER)
            v.same(trace.code, d["codes"][i])
            losses = d["loss"][i]
            v.near(trace.objective, losses)
        val = previous.loc[previous.task.eq(key)].sort_values("group")
        b = config(run / "best.json")
        pre = v.read(run / "pred.csv").query('role=="test"').sort_values("group")
        v.same(pre.group, val.group)
        v.near(pre.prediction, val.prediction)
        v.near(typical(pre.group.to_numpy()), val.typical)
        win = winners.loc[key]
        assert (
            b["code"] == win.code
            and b["step"] == win.step
            and val.code.eq(win.code).all()
        )
        v.near(b["objective"], win.loss)
        rows.append(
            {
                "task": key,
                "optimizer": OPTIMIZER,
                "seed": SEED,
                "code": b["code"],
                "step": b["step"],
                "proposals": len(trace),
                "predictions": len(val),
                "max_loss_delta": float(abs(trace.objective - losses).max()),
                "max_pred_delta": float(
                    abs(pre.prediction.to_numpy() - val.prediction.to_numpy()).max()
                ),
                "reference_sha256": digest(saved),
            }
        )
    f = pd.DataFrame(rows)
    assert f.predictions.sum() == 314 and f.proposals.sum() == 3840
    csv(f, SCORES / "historical_match.csv")
    print(
        "Historical predictions matched", len(rows), f.max_pred_delta.max(), flush=True
    )


def variants(key, p):
    t, test = tasks()[key]
    with patch.object(
        ablate_point, "point_path", lambda key, method: POINT / method / key
    ):
        pt = ablate_point.predict(key).rename(columns={"batch": SELECTED})
    d = data()[1]
    for name in ("members", "source", "e_gpa", "n", "y"):
        pt[name] = d[name]
    pt["typical"] = np.nan
    for ids in (t, test):
        if len(ids):
            pt.loc[ids, "typical"] = typical(ids)
    pt["tree_train_m"] = np.nan
    pt["local_train_m"] = np.nan
    pt.loc[t, "tree_train_m"] = arrays(t)[4]
    pt.loc[t, "local_train_m"] = 0.70 * pt.loc[t, "typical"] + 0.30 * pt.loc[t, "y"]
    assert pt.typical.notna().all()
    csv(pt, DEST / key / "point.csv.gz")
    tab = []
    take = np.arange(98) if key == "fixed" else test
    for form in FORMS:
        folder = INTERVAL / METHOD / form / key
        cfg = config(folder / "best.json")["parameters"]
        block = build(METHOD, form, t, test, {METHOD: p}, -1, -1, True)
        q = rq.outer_predictions(block, cfg, "rq" if form == "typical" else "actual")
        v.near(q["complete"], v.read(folder / "pred.csv.gz")[QCOLS].to_numpy())
        for variant, values in q.items():
            method = SELECTED if variant == "complete" else variant
            tab.append(
                pd.DataFrame(values[take], columns=QCOLS).assign(
                    group=take,
                    role=pt.role.to_numpy()[take],
                    method=method,
                    task=key,
                    target=form,
                )
            )
    csv(pd.concat(tab, ignore_index=True), DEST / key / "interval.csv.gz")


def verify(key):
    t, test = tasks()[key]
    v.same(np.sort(np.r_[t, test]), np.arange(98))
    for _, _, a, b in v.inner(key):
        v.same(np.sort(np.r_[a, b]), t)
    path = POINT / METHOD / key
    b = config(path / "best.json")
    assert b["optimizer"] == OPTIMIZER and b["diverse"] is True
    with (
        patch.multiple(v, POINT=POINT, INTERVAL=INTERVAL),
        patch.object(v.pelican, "poa", partial(v.pelican.poa, diverse=True)),
    ):
        pt = v.check_point((key, METHOD, True))
        qs = [v.check_interval((key, METHOD, form, True)) for form in FORMS]
    n = int(v.read(path / "trace.csv").phase.eq("diverse").sum())
    assert n > 0
    pt.update(code=b["code"], optimizer=OPTIMIZER, diverse_steps=n)
    if key != "full":
        variants(key, b["params"])
    report = {"point": pt, "interval": qs}
    write(DEST / key / "audit.json", report)
    return key


def summarize():
    checks = [config(DEST / key / "audit.json") for key in KEYS]
    points = pd.DataFrame([c["point"] for c in checks])
    quantiles = pd.DataFrame([q for c in checks for q in c["interval"]])
    assert list(points.task) == list(KEYS)
    assert len(quantiles) == 404 and not quantiles.duplicated(["task", "target"]).any()
    assert points.replayed.all() and quantiles.replayed.all()
    assert points.budget.sum() == 48480 and quantiles.trials.sum() == 12928
    csv(points, SCORES / "point_parameters.csv")
    csv(quantiles, SCORES / "interval_parameters.csv")
    stats = {
        "optimizer": OPTIMIZER,
        "point_searches": len(points),
        "point_configs": points.budget.sum(),
        "tpe_searches": len(quantiles),
        "tpe_configs": quantiles.trials.sum(),
        "point_max_refit_error": points.max_refit_error.max(),
        "quantile_max_refit_error": quantiles.max_refit_error.max(),
        "diverse_steps": points.diverse_steps.sum(),
    }
    write(OUT / "verified.json", stats)
    print(stats)


def main():
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--ready", action="store_true", help="Only check completed runs.")
    p.add_argument(
        "--resume", action="store_true", help="Reuse audits in this unchanged run."
    )
    p.add_argument("--keys", nargs="+")
    args = p.parse_args()
    frozen()
    keys = args.keys or KEYS
    assert len(set(keys)) == len(keys) and set(keys) <= set(KEYS)
    if args.ready:
        keys = [
            k
            for k in keys
            if all((INTERVAL / METHOD / f / k / "best.json").is_file() for f in FORMS)
        ]
    if args.resume:
        keys = [k for k in keys if not (DEST / k / "audit.json").is_file()]
    if all((POINT / METHOD / k / "best.json").is_file() for k in PRIOR):
        history()
    print("Auditing", len(keys), flush=True)
    if keys:
        with ProcessPoolExecutor(min(args.workers, len(keys))) as pool:
            for i, name in enumerate(pool.map(verify, keys), 1):
                if i % 10 == 0 or i == len(keys):
                    print("Checked", i, len(keys), name, flush=True)
    if all((DEST / k / "audit.json").is_file() for k in KEYS):
        summarize()


if __name__ == "__main__":
    main()
