"""Audit fold isolation, point and quantile searches, and independent refits."""

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import optuna
import pandas as pd

from poa_typical import interval as rq
from poa_typical import pelican
from poa_typical.base import (
    HASH,
    SEED,
    config,
    csv,
    data,
    digest,
    nearby,
    sample,
    transform,
    write,
)
from poa_typical.distribution import KAPPAS, QCOLS, correct, wis
from poa_typical.point import fit_point, matrix

from .base import HERE, OUT, arrays, inner_sets, tasks
from .bounded import LIMITS
from .engine import tree_keys
from .extended import plan
from .interval import INTERVAL, build, target
from .learner import POINT, block, estimate
from .prepare import one as refs
from .review import REVIEW, V4

DEST = OUT / "verified"


def near(a, b, tol=2e-12):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol, equal_nan=True)


def same(a, b):
    np.testing.assert_array_equal(a, b)


def read(path):
    # Decimal values are replayed as observations of the original POA/TPE run.
    # Preserve exact floating point ties even on older versions of pandas.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="The 'float_precision' argument is deprecated.*"
        )
        return pd.read_csv(path, float_precision="round_trip")


@lru_cache(maxsize=16)
def inner(key):
    t, v = tasks()[key]
    z = list(inner_sets(key))
    for r in range(3):
        same(np.sort(np.concatenate([b for i, _, _, b in z if i == r])), t)
    if key.startswith("near_"):
        for a, b in [(t, v)] + [(a, b) for _, _, a, b in z]:
            assert not np.intersect1d(nearby()[a], nearby()[b]).size
    return z


@lru_cache(maxsize=16)
def tables(key, form):
    rows = []
    for r, k, a, b in inner(key):
        if form == "light":
            pos, a = target(b, "typical")
            observed, repeats = data()[3][b], data()[4][b]
            bound = 0.03 / np.sqrt(repeats)
            y = np.clip(0.30 * observed + 0.70 * a, observed - bound, observed + bound)
        else:
            pos, y = target(b, form)
        rows.append(
            np.column_stack([np.full(len(y), r), np.full(len(y), k), b[pos], y])
        )
    return np.vstack(rows)


def split(key):
    t, v = tasks()[key]
    same(np.sort(np.r_[t, v]), np.arange(98))
    if key.startswith(("elastic_", "source_")):
        field = data()[1].e_gpa if key.startswith("elastic_") else data()[1].source
        assert not np.intersect1d(field.iloc[t], field.iloc[v]).size
    inner(key)
    _, outer, mat = refs(key)
    return key, outer, mat


def check_limited(source, key):
    """Verify the direct bound independently of the training implementation."""
    folder = OUT / "limited"
    audit = config(folder / "audit.json")
    assert digest(HERE / "追补.md") == audit["protocol_sha256"]
    df = read(folder / (key + ".csv.gz"))
    columns = ["task", "group", "n", "y", "typical"]
    if key == "outer":
        columns.append("role")
        mask = df.role.eq("train")
    else:
        columns.extend(["repeat", "fold", "is_train"])
        mask = df.is_train.eq(1)
    pd.testing.assert_frame_equal(
        source[columns].reset_index(drop=True),
        df[columns],
        check_dtype=False,
        atol=2e-13,
        rtol=0,
    )
    changed = ["u", "shift_from_mean_m", "bound_from_mean_m", "at_limit"]
    assert df.loc[~mask, changed].isna().all().all()
    assert df.loc[mask, changed].notna().all().all()
    fit = df[mask]
    cap = 0.03 / np.sqrt(fit.n.to_numpy())
    wanted = 0.30 * fit.y + 0.70 * fit.typical
    check = np.minimum(fit.y + cap, np.maximum(fit.y - cap, wanted))
    near(fit.u, check)
    near(fit.bound_from_mean_m, cap)
    near(fit.shift_from_mean_m, fit.u - fit.y)
    at = fit.at_limit.astype(bool)
    gap = abs(wanted - fit.y) - cap
    assert (gap[at] >= -1e-13).all() and (gap[~at] <= 1e-13).all()
    assert (abs(fit.u - fit.y) <= cap + 1e-13).all()
    if key == "outer":
        for name in ["full", "fixed"]:
            a = fit[fit.task.eq(name)].sort_values("group")
            b = read(folder / f"{name}_train_{len(a)}.csv").sort_values("group")
            for col in ["group", "n", "y", "typical", *changed[:3]]:
                near(a[col], b[col])
            same(a.at_limit.astype(bool), b.at_limit)
    assert len(fit) == audit[key]["training_rows"]
    assert len(df) - len(fit) == audit[key]["excluded_rows"]
    return {
        "training": len(fit),
        "masked": len(df) - len(fit),
        "max_response_error": float(abs(fit.u - check).max()),
        "max_move": float(abs(fit.u - fit.y).max()),
    }


def splits(workers):
    assert digest(HERE.parent / "blast.csv") == HASH
    audit = config(OUT / "audit.json")
    assert audit["design_sha256"] == digest(HERE / "方案.md")
    assert audit["choices_sha256"] == digest(HERE / "定型.md")
    raw, d, _x, _y, _n = data()
    assert len(raw) == 110 and len(d) == 98 and d.n.gt(1).sum() == 8
    assert (d.maximum > d.minimum).sum() == 7
    outer_table = read(OUT / "outer.csv.gz")
    inner_table = read(OUT / "inner.csv.gz")
    direct = {
        "outer": check_limited(outer_table, "outer"),
        "inner": check_limited(inner_table, "inner"),
    }
    outer = dict(tuple(outer_table.groupby("task")))
    inside = dict(tuple(inner_table.groupby("task")))
    with ProcessPoolExecutor(workers) as pool:
        for key, tab, mat in pool.map(split, tasks()):
            df = outer[key].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                tab.reset_index(drop=True), df, check_dtype=False, atol=2e-13, rtol=0
            )
            near(mat, inside[key].iloc[:, 1:].to_numpy(), 2e-13)
    assert len(outer) == len(inside) == len(tasks()) == 506
    assert audit["old_outer_max_error"] == audit["old_inner_max_error"] == 0
    report = dict(
        audit,
        outer_rebuilt=sum(map(len, outer.values())),
        inner_rebuilt=sum(map(len, inside.values())),
        masks_checked=len(outer),
        limited=direct,
    )
    write(DEST / "targets.json", report)
    print("Independent targets and masks", report)


def replay_poa(frame):
    g = pelican.poa()
    prop = next(g)
    for row in frame.itertuples(index=False):
        assert prop == (row.code, row.phase, row.calls), (prop, row)
        try:
            prop = g.send(row.objective)
        except StopIteration:
            assert row.step == pelican.BUDGET
            return
    raise ValueError("POA did not consume its budget")


def check_point(job):
    key, method, deep = job
    t, v = tasks()[key]
    baseline = method in ["poa", "mixed"]
    path = (OUT / "reference" if baseline else POINT) / method / key
    best = config(path / "best.json")
    assert (best["task"], best.get("kind", best.get("method")), best["seed"]) == (
        key,
        method,
        SEED,
    )
    same(best["inner_group_ids"], t)
    assert digest(path / "trace.csv") == best["trace_sha256"]
    f = read(path / "trace.csv")
    assert len(f) == f.code.nunique() == best["budget"] == pelican.BUDGET
    same(f.step, np.arange(1, len(f) + 1))
    assert (
        f.calls.is_monotonic_increasing
        and f.calls.is_unique
        and f.calls.iat[-1] == best["calls"]
    )
    near(f.objective, f[["r1", "r2", "r3"]].mean(axis=1))
    near(f.best, f.objective.cummin())
    assert np.isfinite(f.objective).all()
    for k in pelican.SPACE:
        near(f[k], PARAM_TABLE[k][f.code.to_numpy()])
    ix = int(f.objective.argmin())
    win = f.iloc[ix]
    assert best["step"] == ix + 1 and best["code"] == win.code
    assert best["params"] == pelican.params(pelican.SPACE, best["code"])
    near(win.objective, best["objective"])
    if deep:
        replay_poa(f)
    p = best["params"]
    df = read(path / ("inner.csv" if baseline else "inner.csv.gz"))
    goal = "light" if method == "lightmat" else "typical"
    if goal == "light":
        assert best["inner_target"] == goal and best["uses_batch"] is False
    near(df[["repeat", "fold", "group", "reference"]].to_numpy(), tables(key, goal))
    losses = np.sqrt(((df.reference - df.prediction) ** 2).groupby(df.repeat).mean())
    near(losses, [win.r1, win.r2, win.r3])
    pred = read(path / "pred.csv")
    same(pred.group, np.arange(98))
    same(pred.role, np.where(np.isin(np.arange(98), t), "train", "test"))
    assert np.isfinite(pred.prediction).all()
    maxerr = 0.0
    if deep:
        x = data()[2]

        def predict(a, b):
            if baseline:
                i, y = sample(a, method)
                model = fit_point(matrix(transform(x[i]), y), p, method)
                return model.predict(matrix(transform(x[b]))).astype(float)
            return estimate(block(method, arrays(a), x[b]), p)[2]

        val = np.concatenate([predict(a, b) for _, _, a, b in inner(key)])
        near(df.prediction, val)
        maxerr = float(abs(df.prediction - val).max())
        for ids in (t, v):
            if len(ids):
                out = predict(t, ids)
                near(pred.prediction.iloc[ids], out)
                maxerr = max(
                    maxerr, float(abs(pred.prediction.iloc[ids].to_numpy() - out).max())
                )
    return dict(
        task=key,
        method=method,
        train=len(t),
        test=len(v),
        **p,
        seed=best["seed"],
        objective=best["objective"],
        step=best["step"],
        proposals=best["calls"],
        budget=len(f),
        rescues=int((f.phase == "rescue").sum()),
        replayed=deep,
        max_refit_error=maxerr if deep else None,
        trace_sha256=best["trace_sha256"],
    )


def replay_tpe(frame):
    sampler = optuna.samplers.TPESampler(
        seed=rq.SEED, n_startup_trials=rq.STARTUP, multivariate=True
    )
    study = optuna.create_study(direction="minimize", sampler=sampler)
    seen = set()
    step = 0
    for attempt in range(1, int(frame.proposal.max()) + 1):
        if attempt == 513:
            study.sampler = optuna.samplers.TPESampler(
                seed=rq.SEED + 1,
                n_startup_trials=rq.STARTUP,
                multivariate=True,
                n_ei_candidates=2,
            )
        t = study.ask()
        params = tuple(t.suggest_categorical(k, v) for k, v in rq.SPACE.items())
        if params in seen:
            study.tell(t, state=optuna.trial.TrialState.FAIL)
            continue
        seen.add(params)
        row = frame.iloc[step]
        assert attempt == row.proposal
        near(params, row[list(rq.SPACE)].to_numpy())
        study.tell(t, float(row.WIS))
        step += 1
    assert step == len(frame)


def check_interval(job):
    key, method, form, deep = job
    t, v = tasks()[key]
    path = INTERVAL / method / form / key
    best = config(path / "best.json")
    same(best["train_ids"], t)
    assert (
        best["task"],
        best["first"],
        best["response"],
        best["seed"],
        best["startup"],
    ) == (key, method, form, rq.SEED, rq.STARTUP)
    assert digest(path / "trials.csv") == best["trial_sha256"]
    infos = {m: config(POINT / m / key / "best.json") for m in tree_keys(method)}
    hashes = {m: d["trace_sha256"] for m, d in infos.items()}
    assert best["tree_sha256"] == (hashes if method == "guarded" else hashes[method])
    tree_params = {m: d["params"] for m, d in infos.items()}
    f = read(path / "trials.csv")
    assert (
        len(f) == best["trials"] == rq.TRIALS
        and not f.duplicated(subset=list(rq.SPACE)).any()
    )
    same(f.trial, np.arange(1, len(f) + 1))
    assert f.proposal.is_monotonic_increasing and f.proposal.is_unique
    for k, values in rq.SPACE.items():
        assert f[k].isin(values).all()
    loss = f[[f"wis_{k:g}" for k in KAPPAS]].to_numpy()
    near(f.WIS, loss.min(axis=1))
    near(f.kappa, KAPPAS[loss.argmin(axis=1)])
    near(f.running_wis, f.WIS.cummin())
    win = f.iloc[int(f.WIS.argmin())]
    assert win.trial == best["winner"]
    cfg = best["parameters"]
    n = len(target(t, form)[0])
    assert best["train_N"] == n and best["augmented_N"] == n * (
        3 if cfg["jitter"] else 1
    )
    for k in [*rq.SPACE, "kappa"]:
        assert cfg[k] == win[k]
    tab = read(path / "inner.csv.gz")
    near(tab[["repeat", "fold", "group", "reference"]].to_numpy(), tables(key, form))
    inside = tab[QCOLS].to_numpy()
    near(wis(tab.reference.to_numpy(), inside).mean(), win.WIS)
    near(best["inner_wis"], win.WIS)
    pred = read(path / "pred.csv.gz")
    same(pred.group, np.arange(98))
    same(pred.role, np.where(np.isin(np.arange(98), t), "train", "test"))
    outer = pred[QCOLS].to_numpy()
    for q in [outer, inside]:
        assert (
            np.isfinite(q).all() and (q >= 0).all() and (np.diff(q, axis=1) >= 0).all()
        )
    maxerr = 0.0
    if deep:
        replay_tpe(f)

        def fit(a, b, r, k, outer=False):
            z = build(method, form, a, b, tree_params, r, k, outer)
            return z.mu, correct(rq.raw_quant(z, cfg), cfg["kappa"])

        mu, refit = fit(t, v, -1, -1, True)
        near(pred.mu, mu)
        near(outer, refit)
        maxerr = float(abs(outer - refit).max())
        inn = [fit(a, b, r, k) for r, k, a, b in inner(key)]
        near(tab.mu, np.concatenate([u for u, _ in inn]))
        q = np.concatenate([u for _, u in inn])
        near(inside, q)
        maxerr = max(maxerr, float(abs(inside - q).max()))
    return dict(
        task=key,
        method=method,
        target=form,
        train=n,
        augmented=best["augmented_N"],
        **cfg,
        WIS=win.WIS,
        winner=best["winner"],
        trials=len(f),
        proposals=int(f.proposal.max()),
        replayed=deep,
        max_refit_error=maxerr if deep else None,
        trial_sha256=best["trial_sha256"],
    )


PARAM_TABLE = {
    k: np.asarray(values)[ind.ravel()]
    for (k, values), ind in zip(
        pelican.SPACE.items(),
        np.indices(tuple(map(len, pelican.SPACE.values()))),
        strict=True,
    )
}


def run_family(what, jobs, worker, workers, deep):
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i, result in enumerate(pool.map(worker, jobs), 1):
            rows.append(result)
            if i % 100 == 0 or i == len(jobs):
                print(what, i, "/", len(jobs))
    frame = pd.DataFrame(rows)
    if deep or not (DEST / (what + ".csv")).exists():
        csv(frame, DEST / (what + ".csv"))
    print(what, "largest refit error", frame.max_refit_error.max())


def scores():
    from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

    from .engine import METHODS
    from .review import views

    f = read(REVIEW / "predictions.csv.gz")
    summary = read(REVIEW / "metrics.csv")
    raw = data()[0][["group", "x50_m"]]
    worst = 0.0
    n = 0
    for scope, role, part in views(f):
        for target_name, col in [
            ("typical", "typical"),
            ("mean", "y"),
            ("event", "x50_m"),
        ]:
            val = part if col != "x50_m" else part.merge(raw, on="group")
            ref = summary[
                (summary.scope == scope)
                & (summary.role == role)
                & (summary.target == target_name)
            ]
            for m in ref.itertuples(index=False):
                y, p = val[col], val[m.method]
                assert len(val) == m.N
                delta = np.array(
                    [
                        root_mean_squared_error(y, p) - m.rmse,
                        mean_absolute_error(y, p) - m.mae,
                        r2_score(y, p) - m.r2,
                    ]
                )
                worst = max(worst, abs(delta).max())
                n += 1
    assert n == len(summary) and worst < 1.0e-12
    primary = read(OUT / "standalone/metrics.csv")
    limited = read(OUT / "standalone_limited/metrics.csv")
    assert set(primary.method) == set(METHODS) and len(primary) == 60
    assert set(limited.method) == set(LIMITS) and len(limited) == 36
    comp = pd.concat([primary, limited], ignore_index=True)
    test = comp.merge(
        summary, on=["scope", "role", "target", "method"], validate="one_to_one"
    )
    assert len(test) == len(comp)
    for field in ["N", "rmse", "mae", "r2"]:
        near(test[field + "_x"], test[field + "_y"])
    intervals = read(OUT / "interval_summary.csv")
    check = comp.merge(
        intervals, on=["scope", "role", "target", "method"], validate="one_to_one"
    )
    assert len(check) == 48 and check.method.eq("capmat").sum() == 8
    for field in ["N", "picp80", "mpiw80", "wis", "crps"]:
        near(check[field + "_x"], check[field + "_y"])
    written = {
        "rows": n,
        "sklearn_max_difference": worst,
        "verified_core_point": len(test),
        "verified_core_distributions": len(check),
        "including_direct_point": len(limited),
        "including_direct_distributions": int(check.method.eq("capmat").sum()),
    }
    write(DEST / "metrics.json", written)
    print(written)


def run(o):
    assert __debug__, "Run without -O"
    keys = list(tasks())
    assert len(keys) == 506
    deep = o.deep
    if "targets" in o.parts:
        splits(o.workers)
    if "point" in o.parts:
        jobs = [(k, m, deep) for k in keys for m in V4[:-1]]
        jobs.extend(
            (k, m, deep)
            for k in keys
            if k.startswith("fresh_")
            for m in ("poa", "mixed")
        )
        assert len(jobs) == 2730
        run_family("point", jobs, check_point, o.workers, deep)
    if "interval" in o.parts:
        jobs = [(*job, deep) for job in plan()]
        assert len(set(jobs)) == len(jobs) == 880
        run_family("interval", jobs, check_interval, o.workers, deep)
    if "bounded" in o.parts:
        jobs = [(k, m, deep) for k in keys for m in LIMITS]
        assert len(jobs) == 1518
        run_family("bounded", jobs, check_point, o.workers, deep)
    if "bounded_interval" in o.parts:
        jobs = [(*job, deep) for job in plan(bounded=True)]
        assert len(set(jobs)) == len(jobs) == 574
        run_family("bounded_interval", jobs, check_interval, o.workers, deep)
    if "lightmat" in o.parts:
        jobs = [(k, "lightmat", deep) for k in keys]
        run_family("lightmat", jobs, check_point, o.workers, deep)
    if "scores" in o.parts:
        scores()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--parts",
        nargs="+",
        default=[
            "targets",
            "point",
            "interval",
            "bounded",
            "bounded_interval",
            "lightmat",
            "scores",
        ],
    )
    p.add_argument(
        "--deep",
        action="store_true",
        help="Replay every optimizer proposal and refit winners on all folds.",
    )
    run(p.parse_args())
