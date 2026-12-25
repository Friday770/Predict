"""Equations 10-16: train 19 LightGBM quantiles. No outer test targets in either search."""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from time import monotonic

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from .base import (
    MODELS,
    OUT,
    config,
    csv,
    data,
    digest,
    group,
    index,
    inner,
    parts,
    sample,
    transform,
    write,
)
from .distribution import KAPPAS, QCOLS, TAU, combine, correct, features, scale, wis
from .point import fit_point, matrix, run, where

warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
optuna.logging.set_verbosity(optuna.logging.ERROR)
ROOT = OUT / "interval"
TRIALS = 32
STARTUP = 10
SEED = 48160
SPACE = {
    "max_depth": [1, 2, 3],
    "iterations": [60, 120, 200],
    "learning_rate": [0.03, 0.05, 0.08],
    "minimum": [6, 10, 15, 20],
    "lambda_l2": [0, 1, 5, 20],
    "beta": [0.0, 0.5],
    "jitter": [0.0, 0.02],
    "omega": [0.0, 0.25, 0.5],
}
FIX = {"beta": 0.0, "jitter": 0.0, "omega": 0.0}
# (first-stage labels, second-stage targets, direct quantile regression)
KINDS = {
    "rq": ("poa", "poa", False),
    "means": ("means", "means", False),
    "actual": ("poa", "events", False),
    "mixed": ("mixed", "poa", False),
    "mixed_actual": ("mixed", "events", False),
    "events": ("events", "events", False),
    "resp": ("resp_mixed", "poa", False),
    "resp_actual": ("resp_mixed", "events", False),
    "direct": ("poa", "poa", True),
    "direct_events": ("events", "events", True),
}
OFF = {
    "no_scale": ("beta", 0.0),
    "no_augmentation": ("jitter", 0.0),
    "no_shrink": ("omega", 0.0),
    "no_correction": ("kappa", 1.0),
}


@dataclass
class Block:
    X: np.ndarray  # precomputed features including the unperturbed training rows first
    y: np.ndarray  # raw residuals, or raw responses for direct method
    base: np.ndarray
    mu: np.ndarray
    Xnew: np.ndarray
    ynew: np.ndarray | None
    ids: np.ndarray
    n: int
    direct: bool
    r: int
    k: int


def block(a, b, kind, p, r, k, outer=False):
    first, second, direct = KINDS[kind]
    z = transform(data()[2])
    train, yy = sample(a, second)
    if outer:
        # All 98 query rows for audit. New outputs are never pulled into this block.
        val = b
        truth = None
    else:
        val, truth = sample(b, second)
    n = len(train)
    x = z[train]
    if direct:
        return Block(
            features(x),
            yy,
            np.zeros(n),
            np.zeros(len(val)),
            features(z[val]),
            truth,
            val,
            n,
            True,
            r,
            k,
        )
    i, target = sample(a, first.removeprefix("resp_"))
    mod = fit_point(matrix(z[i], target), p)
    # Use common, pre-generated perturbations for all TPE trials within one training fold.
    rng = np.random.default_rng(114003 + (r + 1) * 10 + k + 1)
    a3 = np.tile(x, (3, 1))
    a3[n:, :5] *= rng.uniform(0.98, 1.02, (2 * n, 5))
    np.testing.assert_array_equal(a3[:, 5], np.tile(x[:, 5], 3))
    mu = mod.predict(matrix(a3)).astype(float)
    pred = mod.predict(matrix(z[val])).astype(float)
    return Block(
        features(a3, mu),
        np.tile(yy, 3) - mu,
        mu,
        pred,
        features(z[val], pred),
        truth,
        val,
        n,
        False,
        r,
        k,
    )


def train(b, p, export=None):
    """Fit independent pinball regressions. The Dataset is shared only across identical inputs."""
    copies = 3 if p["jitter"] > 0 else 1
    n = b.n * copies
    target = b.y[:n] / scale(b.base[:n], p["beta"])
    ref = np.quantile(target[: b.n], TAU)
    params = {
        "objective": "quantile",
        "metric": "None",
        "verbosity": -1,
        "num_threads": 1,
        "force_col_wise": True,
        "deterministic": True,
        "seed": 2026,
        "max_depth": p["max_depth"],
        "num_leaves": 2 ** p["max_depth"],
        "learning_rate": p["learning_rate"],
        "min_data_in_leaf": p["minimum"] * copies,
        "lambda_l2": p["lambda_l2"],
        "feature_pre_filter": False,
    }
    ds = lgb.Dataset(
        b.X[:n], label=target, weight=np.full(n, 1.0 / copies), params=params
    )
    learn = np.empty((len(b.mu), len(TAU)))
    for j, tau in enumerate(TAU):
        model = lgb.train(
            {**params, "alpha": float(tau)},
            ds,
            num_boost_round=p["iterations"],
            keep_training_booster=True,
        )
        learn[:, j] = model.predict(b.Xnew, num_threads=1)
        if export is not None:
            export.mkdir(exist_ok=True, parents=True)
            model.save_model(export / (QCOLS[j] + ".txt"))
    if export is not None:
        write(
            export / "config.json",
            {
                "parameters": p,
                "quantiles": TAU,
                "reference": ref,
                "direct": b.direct,
                "n": b.n,
            },
        )
    return learn, ref


def raw_quant(b, p, export=None):
    learn, ref = train(b, p, export)
    return combine(b.mu, learn, ref, p["beta"], p["omega"], b.direct)


def tune(blocks, kind):
    # 32 different vectors. Adjusting kappa never re-fits a quantile tree.
    direct = KINDS[kind][2]
    space = {k: v for k, v in SPACE.items() if not (direct and k in FIX)}
    sampler = optuna.samplers.TPESampler(
        seed=SEED, n_startup_trials=STARTUP, multivariate=True
    )
    study = optuna.create_study(direction="minimize", sampler=sampler)
    seen = set()
    rows = []
    all_y = np.concatenate([b.ynew for b in blocks])
    attempts = 0
    while len(rows) < TRIALS:
        if attempts == 512:
            # Repeated discrete proposals do not count. Keep the same study, reduce
            # candidates per TPE proposal to explore while preserving all trial scores.
            study.sampler = optuna.samplers.TPESampler(
                seed=SEED + 1,
                n_startup_trials=STARTUP,
                multivariate=True,
                n_ei_candidates=2,
            )
        trial = study.ask()
        param = {
            k: trial.suggest_categorical(k, choices) for k, choices in space.items()
        }
        attempts += 1
        if attempts > 2000:
            raise RuntimeError("Excessive repeated TPE proposals")
        key = tuple(param.values())
        if key in seen:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            continue
        seen.add(key)
        cfg = {**FIX, **param}
        q = np.concatenate([raw_quant(b, cfg) for b in blocks])
        assert q.shape == (len(all_y), len(TAU))
        losses = wis(all_y, correct(q[None, :, :], KAPPAS[:, None, None])).mean(axis=1)
        opt = int(np.flatnonzero(KAPPAS == 1)[0]) if direct else int(losses.argmin())
        study.tell(trial, float(losses[opt]))
        rows.append(
            dict(
                trial=len(rows) + 1,
                proposal=attempts,
                **cfg,
                kappa=float(KAPPAS[opt]),
                WIS=float(losses[opt]),
                **{f"wis_{u:g}": float(v) for u, v in zip(KAPPAS, losses)},
            )
        )
    return rows


def predict_frame(b, q, inner=False):
    f = pd.DataFrame(q, columns=QCOLS)
    f.insert(0, "group", b.ids)
    if not b.direct:
        f["mu"] = b.mu
    if inner:
        f["repeat"] = b.r
        f["fold"] = b.k
        f["reference"] = b.ynew
    return f


def outer_predictions(b, p, kind, export=None):
    learned, emp = train(b, p, export)
    a = combine(b.mu, learned, emp, p["beta"], p["omega"], b.direct)
    out = {"complete": correct(a, p["kappa"])}
    if not b.direct:
        out["no_correction"] = correct(a, 1.0)
        out["no_shrink"] = correct(
            combine(b.mu, learned, emp, p["beta"], 0.0), p["kappa"]
        )
        for key in ("no_scale", "no_augmentation"):
            name, default = OFF[key]
            out[key] = (
                out["complete"]
                if p[name] == default
                else correct(raw_quant(b, {**p, name: default}), p["kappa"])
            )
    return out


def job(spec):
    task, kind, clobber = spec
    start = monotonic()
    t, v = index()[task]
    first, second, direct = KINDS[kind]
    path = ROOT / kind / task
    path.mkdir(exist_ok=True, parents=True)
    f = path / "best.json"
    if not clobber and f.exists():
        return task, kind, 0, "cached"
    step1 = where(task, first)
    pre = config(step1 / "best.json")
    np.testing.assert_array_equal(pre["inner_group_ids"], t)
    param = pre["params"]
    blocks = [
        block(a, b, kind, param, r, k)
        for r, k, a, b in inner(t, near=group(task) == "near")
    ]
    # Strict match against point-stage crosspredictions when responses have the same units.
    if (
        first == second or (first in ("mixed", "resp_mixed") and second == "poa")
    ) and not direct:
        a = pd.read_csv(step1 / "inner.csv")
        np.testing.assert_allclose(
            a.prediction, np.concatenate([b.mu for b in blocks]), atol=2e-14, rtol=0
        )
        np.testing.assert_allclose(
            a.reference, np.concatenate([b.ynew for b in blocks]), atol=2e-14, rtol=0
        )
    rows = tune(blocks, kind)
    df = pd.DataFrame(rows)
    df["running_wis"] = df.WIS.cummin()
    csv(df, path / "trials.csv")
    win = min(rows, key=lambda row: row["WIS"])
    p = {k: win[k] for k in [*SPACE, "kappa"]}
    cases = pd.concat(
        [predict_frame(b, correct(raw_quant(b, p), p["kappa"]), True) for b in blocks],
        ignore_index=True,
    )
    cv = wis(cases.reference.to_numpy(), cases[QCOLS].to_numpy()).mean()
    assert abs(cv - win["WIS"]) < 1e-12
    csv(cases, path / "inner.csv.gz")
    z = block(t, np.arange(len(t) + len(v)), kind, param, -1, -1, True)
    if not direct:
        np.testing.assert_allclose(
            z.mu, pd.read_csv(step1 / "pred.csv").prediction, atol=2e-14, rtol=0
        )
    export = MODELS / task / kind if task in ("fixed", "full") else None
    out = outer_predictions(z, p, kind, export)
    dest = []
    for variant, q in out.items():
        assert np.isfinite(q).all() and q.min() >= 0 and (np.diff(q, axis=1) >= 0).all()
        d = predict_frame(z, q)
        d["role"] = np.where(np.isin(d.group, t), "train", "test")
        d["variant"] = variant
        dest.append(d)
    csv(pd.concat(dest, ignore_index=True), path / "pred.csv.gz")
    seconds = monotonic() - start
    write(
        f,
        {
            "task": task,
            "suite": group(task),
            "kind": kind,
            "stage1": first,
            "stage2": second,
            "direct": direct,
            "trials": TRIALS,
            "startup": STARTUP,
            "seed": SEED,
            "training_ids": t,
            "parameters": p,
            "inner_wis": cv,
            "winner": win["trial"],
            "train_N": z.n,
            "train_aug_N": z.n * (3 if p["jitter"] else 1),
            "stage1_trace_sha256": pre["trace_sha256"],
            "trial_sha256": digest(path / "trials.csv"),
            "seconds": seconds,
        },
    )
    return task, kind, round(seconds, 2), round(cv, 6)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--suites", nargs="+", default=["fixed", "full", "cv"])
    pa.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    pa.add_argument("--workers", type=int, default=24)
    pa.add_argument("--redo", action="store_true")
    opt = pa.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    write(
        ROOT / "space.json",
        {
            "params": SPACE,
            "tau": TAU,
            "kappa": KAPPAS,
            "seed": SEED,
            "trials": TRIALS,
            "startup": STARTUP,
        },
    )
    jobs = [
        (j, k, opt.redo) for s in opt.suites for j, _, _ in parts(s) for k in opt.kinds
    ]
    run(jobs, job, opt.workers)


if __name__ == "__main__":
    main()
