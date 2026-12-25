"""Rebuild the batch quantiles and perform the four one-component removals.
Direct regressions are independent of all first-stage estimates.
"""

import argparse
from time import monotonic

import numpy as np
import pandas as pd

from poa_refine.interval import build
from poa_refine.verify import read as exact_read
from poa_typical import interval as q
from poa_typical.base import config, csv, digest, inner, write
from poa_typical.distribution import KAPPAS, QCOLS, correct, wis
from poa_typical.point import run

from .common import (
    DIRECT,
    OUT,
    PRIOR,
    check_input,
    interval_path,
    point_path,
    selected,
    tasks,
)


def checked(frame, t, v):
    assert len(frame) == 98 and frame.group.is_unique
    np.testing.assert_array_equal(frame.group, np.arange(98))
    np.testing.assert_array_equal(frame.group[frame.role == "train"], t)
    np.testing.assert_array_equal(frame.group[frame.role == "test"], v)
    a = frame[QCOLS].to_numpy()
    assert np.isfinite(a).all() and a.min() >= 0 and np.diff(a, axis=1).min() >= 0
    return a


def best_config(trials, calibrated):
    cols = [f"wis_{k:g}" for k in KAPPAS] if calibrated else ["wis_1"]
    arr = trials[cols].to_numpy()
    i, j = np.unravel_index(int(arr.argmin()), arr.shape)
    cfg = {k: trials[k].iat[i].item() for k in q.SPACE}
    cfg["kappa"] = float(KAPPAS[j]) if calibrated else 1.0
    return cfg, int(i) + 1, float(arr[i, j])


def fit_selected(blocks, cfg, expected):
    frame = pd.concat(
        [
            q.predict_frame(b, correct(q.raw_quant(b, cfg), cfg["kappa"]), True)
            for b in blocks
        ],
        ignore_index=True,
    )
    score = wis(frame.reference.to_numpy(), frame[QCOLS].to_numpy()).mean()
    assert abs(score - expected) < 1e-12, (score, expected)
    return frame


def direct(key, kind):
    path = interval_path(key, kind)
    alt = OUT / "interval" / (kind + "_cal") / key
    if (alt / "best.json").exists() and (path / "best.json").exists():
        return key, kind, "cached"
    start = monotonic()
    t, v = tasks()[key]
    blocks = [q.block(a, b, kind, None, r, k) for r, k, a, b in inner(t)]
    outer = q.block(t, np.arange(98), kind, None, -1, -1, True)
    assert outer.direct and outer.ynew is None
    if key in PRIOR or (path / "best.json").exists():
        info = config(path / "best.json")
        np.testing.assert_array_equal(info["training_ids"], t)
        assert info["trial_sha256"] == digest(path / "trials.csv")
        trials = exact_read(path / "trials.csv")
    else:
        path.mkdir(parents=True, exist_ok=True)
        trials = pd.DataFrame(q.tune(blocks, kind))
        trials["running_wis"] = trials.WIS.cummin()
        csv(trials, path / "trials.csv")
    assert len(trials) == len(trials[list(q.SPACE)].drop_duplicates()) == 32
    assert (trials.kappa == 1.0).all() and (trials[list(q.FIX)] == 0.0).all().all()
    np.testing.assert_array_equal(trials.WIS, trials.wis_1)
    for calibrated, folder in ((False, path), (True, alt)):
        cfg, ix, score = best_config(trials, calibrated)
        dist = correct(q.raw_quant(outer, cfg), cfg["kappa"])
        pred = q.predict_frame(outer, dist)
        pred["role"] = np.where(np.isin(pred.group, t), "train", "test")
        pred["variant"] = "complete"
        checked(pred, t, v)
        if (folder / "best.json").exists():
            hist = config(folder / "best.json")
            assert hist["parameters"] == cfg and hist["winner"] == ix
            old = checked(pd.read_csv(folder / "pred.csv.gz"), t, v)
            np.testing.assert_allclose(old, dist, atol=2e-12, rtol=0)
            continue
        assert calibrated or key not in PRIOR
        folder.mkdir(exist_ok=True, parents=True)
        inner_pred = fit_selected(blocks, cfg, score)
        csv(inner_pred, folder / "inner.csv.gz")
        csv(pred, folder / "pred.csv.gz")
        write(
            folder / "best.json",
            {
                "task": key,
                "kind": kind,
                "direct": True,
                "scope": "inner_kappa_reselection" if calibrated else "kappa_1",
                "training_ids": t,
                "train_N": outer.n,
                "seed": q.SEED,
                "parameters": cfg,
                "inner_wis": score,
                "winner": ix,
                "trial_sha256": digest(path / "trials.csv"),
                "trials": len(trials),
                "seconds": monotonic() - start,
            },
        )
    return key, kind, round(monotonic() - start, 2), int(max(trials.proposal))


def ablate(key, form):
    dest = OUT / "interval" / ("batch_" + form) / key
    if (dest / "best.json").exists():
        return key, form, "cached"
    start = monotonic()
    t, v = tasks()[key]
    src = interval_path(key, form)
    point = point_path(key, "batch")
    tree = config(point / "best.json")
    info = config(src / "best.json")
    for ids in (info["train_ids"], tree["inner_group_ids"]):
        np.testing.assert_array_equal(t, ids)
    assert info["tree_sha256"] == tree["trace_sha256"]
    assert info["trial_sha256"] == digest(src / "trials.csv")
    grid = exact_read(src / "trials.csv")
    assert len(grid) == len(grid[list(q.SPACE)].drop_duplicates()) == 32
    win = grid.loc[grid.WIS.idxmin()].to_dict()
    cfg = info["parameters"]
    assert int(win["trial"]) == info["winner"] and all(
        win[k] == val for k, val in cfg.items()
    )
    block = build("batch", form, t, v, {"batch": tree["params"]}, -1, -1, True)
    assert block.ynew is None
    old = pd.read_csv(src / "pred.csv.gz")
    truth = checked(old, t, v)
    np.testing.assert_allclose(block.mu, old.mu, atol=2e-12, rtol=0)
    out = q.outer_predictions(block, cfg, "rq")
    delta = float(abs(out["complete"] - truth).max())
    assert delta < 2e-12, (key, form, delta)
    records = []
    for name, array in out.items():
        if name != "complete":
            field, off = q.OFF[name]
            if cfg[field] == off:
                np.testing.assert_array_equal(array, out["complete"])
        frame = q.predict_frame(block, array)
        frame["role"] = old.role
        frame["variant"] = name
        checked(frame, t, v)
        records.append(frame)
    dest.mkdir(parents=True, exist_ok=True)
    csv(pd.concat(records, ignore_index=True), dest / "pred.csv.gz")
    write(
        dest / "best.json",
        {
            "task": key,
            "target": form,
            "method": "batch",
            "train_ids": t,
            "parameters": cfg,
            "train_N": block.n,
            "rebuilt_max_error": delta,
            "trial_sha256": info["trial_sha256"],
            "disabled": q.OFF,
            "seconds": monotonic() - start,
        },
    )
    return key, form, round(monotonic() - start, 2), delta


def job(pair):
    key, name = pair
    return direct(key, name) if name in DIRECT else ablate(key, name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["direct", "ablate"], required=True)
    parser.add_argument("--subset", default="all")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    check_input()
    kinds = DIRECT if args.mode == "direct" else ("typical", "event")
    run([(k, m) for k in selected(args.subset) for m in kinds], job, args.workers)


if __name__ == "__main__":
    main()
