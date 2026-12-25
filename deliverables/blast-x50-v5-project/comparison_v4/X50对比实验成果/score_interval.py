"""Evaluate interval methods on aligned outer-fold outcomes. No fitting here."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from poa_typical.base import config, csv, data, typical
from poa_typical.distribution import HI, LEVELS, LO, QCOLS, cdf, crps, wis
from poa_typical.interval import OFF

from .common import ALL, FRESH, OLD, OUT, PRIOR, V3, V4, interval_path, tasks

SCORES = OUT / "scores"
SCOPE = {
    "fixed": ("fixed",),
    "cv3": OLD[:15],
    "cv20": OLD,
    "fresh20": FRESH,
    "all40": OLD + FRESH,
}
FORMS = ("typical", "event")


def assemble(key, form, mode):
    t, _v = tasks()[key]
    direct = "direct" if form == "typical" else "direct_events"
    rq = "rq" if form == "typical" else "actual"
    files = {"batch": OUT / "interval" / ("batch_" + form) / key}
    if mode == "all":
        files.update(
            direct=interval_path(key, direct),
            direct_cal=OUT / "interval" / (direct + "_cal") / key,
            rq=(OUT if key in FRESH else V3) / "interval" / rq / key,
        )
    items = []
    info = []
    for name, src in files.items():
        setting = config(src / "best.json")
        assert key == setting["task"]
        training = setting.get("training_ids", setting.get("train_ids"))
        np.testing.assert_array_equal(training, t)
        pars = setting["parameters"]
        info.append(dict(task=key, method=name, target=form, **pars))
        z = pd.read_csv(src / "pred.csv.gz")
        if name != "batch":
            z = z.loc[z.variant == "complete"].copy()
            assert len(z) == 98
        else:
            assert len(z) == 490 and set(z.variant) == {"complete", *OFF}
        assert not z.duplicated(["variant", "group"]).any()
        assert np.array_equal(z.role == "train", np.isin(z.group, t))
        z = z.loc[z.role.eq("test") | (key == "fixed")].copy()
        z["method"] = np.where(z.variant.eq("complete"), name, z.variant)
        items.append(z[["group", "role", "method", *QCOLS]])
    out = pd.concat(items, ignore_index=True)
    out["task"] = key
    out["target"] = form
    return out, info


@lru_cache(maxsize=1)
def meta():
    d = pd.read_csv(
        V4 / "outer.csv.gz",
        usecols=["group", "task", "role", "source", "e_gpa", "members", "y", "typical"],
    )
    d = d[d.task.isin(ALL)].copy()
    assert len(d) == len(ALL) * 98
    return d


def enrich(df):
    a = df.merge(meta(), on=["group", "role", "task"], validate="many_to_one")
    assert len(a) == len(df)
    b = a[a.target == "event"].merge(
        data()[0][["group", "sample_id", "x50_m"]], on="group", validate="many_to_many"
    )
    z = a[a.target == "typical"].assign(sample_id="", ref=lambda f: f.typical)
    b = b.rename(columns={"x50_m": "ref"})
    out = pd.concat([z, b], ignore_index=True)
    assert not out.duplicated(["task", "target", "method", "group", "sample_id"]).any()
    out["repeat"] = out.task.map(lambda k: 0 if k == "fixed" else int(k.split("_")[1]))
    out["fold"] = out.task.map(lambda k: 0 if k == "fixed" else int(k.split("_")[2]))
    y = out.ref.to_numpy()
    q = out[QCOLS].to_numpy()
    assert np.isfinite(q).all() and np.all(q >= 0) and np.all(np.diff(q, axis=1) >= 0)
    out["wis"] = wis(y, q)
    out["crps"] = crps(y, q)
    out["prob"] = 1 - cdf(0.20, q)
    out["brier"] = (out.prob - (y > 0.20)) ** 2
    for p, l, h in zip(LEVELS, LO, HI):
        out[f"hit{p}"] = ((q[:, l] <= y) & (y <= q[:, h])).astype(int)
        out[f"mpiw{p}"] = q[:, h] - q[:, l]
    return out


def score(df, by):
    scores = ["wis", "crps", "brier", "prob"] + [f"mpiw{p}" for p in LEVELS]
    part = df.groupby(["target", "method", *by], sort=False)
    out = part[scores].mean()
    out["N"] = part.size()
    for p in LEVELS:
        out[f"hits{p}"] = part[f"hit{p}"].sum()
        out[f"picp{p}"] = out[f"hits{p}"] / out.N
    return out.reset_index()


def summarize(frame, tag):
    metrics = []
    repl = []
    for scope, keys in SCOPE.items():
        sub = frame[frame.task.isin(keys)]
        if sub.task.nunique() != len(keys):
            continue
        m = score(sub, ["role"])
        if scope != "fixed":
            count = np.where(m.target == "typical", 98, 110) * (len(keys) // 5)
            np.testing.assert_array_equal(m.N, count)
            if scope == "all40":
                sub = sub.assign(
                    repeat=sub.repeat + 20 * sub.task.str.startswith("fresh_")
                )
            r = score(sub, ["repeat"])
            np.testing.assert_array_equal(r.N, np.where(r.target == "typical", 98, 110))
            repl.append(r.assign(scope=scope))
        metrics.append(m.assign(scope=scope))
    metrics = pd.concat(metrics, ignore_index=True)
    frozen = pd.read_csv(V4 / "interval_summary.csv")
    frozen = frozen[
        (frozen.method == "batch")
        & frozen.target.isin(FORMS)
        & frozen.scope.isin(metrics.scope.unique())
    ]
    baseline = metrics[(metrics.method == "batch") & (metrics.scope != "all40")]
    key = ["scope", "role", "method", "target"]
    for c in [
        "N",
        "wis",
        "crps",
        "brier",
        *[f"{m}{p}" for m in ["picp", "mpiw", "hits"] for p in LEVELS],
    ]:
        np.testing.assert_allclose(
            frozen.set_index(key)[c].sort_index(),
            baseline.set_index(key)[c].sort_index(),
            rtol=0,
            atol=1e-12,
        )
    if "direct" in set(metrics.method):
        old = pd.read_csv(V3 / "review/interval_metrics.csv")
        for scope, design in (("cv3", "cv"), ("cv20", "five20"), ("fixed", "fixed")):
            for name, form, oldname, target in [
                ("direct", "typical", "direct", "typical"),
                ("direct", "event", "direct_events", "events"),
                ("rq", "typical", "rq", "typical"),
                ("rq", "event", "actual", "events"),
            ]:
                part = old[
                    (old.method == oldname)
                    & (old.design == design)
                    & (old.target == target)
                    & (old.variant == "complete")
                    & (old.role == "test")
                ]
                if len(part) == 0:
                    continue
                now = metrics[
                    (metrics.method == name)
                    & (metrics.target == form)
                    & (metrics.scope == scope)
                    & (metrics.role == "test")
                ]
                if not len(now):
                    continue
                for c in ["N", "wis", "crps", "brier", "picp80", "mpiw80"]:
                    np.testing.assert_allclose(part[c], now[c], rtol=0, atol=1e-12)
    csv(metrics, SCORES / (tag + "_metrics.csv"))
    csv(pd.concat(repl, ignore_index=True), SCORES / (tag + "_repeats.csv"))
    csv(score(frame, ["task", "role"]), SCORES / (tag + "_folds.csv"))
    print(
        metrics.loc[
            metrics.scope.isin(["cv3", "cv20", "fresh20", "all40"])
            & metrics.role.eq("test"),
            [
                "scope",
                "target",
                "method",
                "N",
                "picp80",
                "mpiw80",
                "wis",
                "crps",
                "brier",
            ],
        ]
        .round(6)
        .to_string(index=False)
    )


def run(mode):
    keys = PRIOR if mode == "priority" else ALL
    data()
    tasks()
    with ThreadPoolExecutor(5) as pool:
        jobs = [
            pool.submit(assemble, k, f, "all" if mode == "priority" else mode)
            for k in keys
            for f in FORMS
        ]
        blocks = [f.result() for f in jobs]
    cols = pd.concat([z[0] for z in blocks], ignore_index=True)
    param = pd.DataFrame([row for z in blocks for row in z[1]])
    tag = {"priority": "first_interval", "ablate": "ablation", "all": "interval"}[mode]
    csv(param, SCORES / (tag + "_parameters.csv"))
    scores = enrich(cols)
    for k in keys:
        part = meta()[meta().task.eq(k)]
        for role, idx in zip(("train", "test"), tasks()[k]):
            s = part[part.role.eq(role)].sort_values("group")
            np.testing.assert_array_equal(s.group, idx)
            np.testing.assert_allclose(s.typical, typical(idx), rtol=0, atol=1e-12)
    summarize(scores, tag)
    if mode != "ablate":
        csv(scores.drop(columns=QCOLS), SCORES / (tag + "_cases.csv.gz"))
        if mode == "all":
            csv(cols, SCORES / "interval_quantiles.csv.gz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ablate", "priority", "all"], default="all")
    run(ap.parse_args().mode)
