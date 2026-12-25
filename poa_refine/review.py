"""Paired comparisons at identical targets, including every designated split."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from poa_typical.base import config, csv, data
from poa_typical.distribution import HI, LEVELS, LO, QCOLS, cdf, crps, wis

from .adapt import members
from .base import OUT, arrays, select, tasks
from .batch import forward
from .bounded import LIMITS
from .direction import directed
from .engine import METHODS
from .final_model import WEIGHTS
from .gp_engine import mix
from .interval import INTERVAL
from .learner import POINT
from .local import responses

REVIEW = OUT / "review"
CORE = OUT / "core"
PAPER = ["poa", "mixed", "v2"]
V4 = ["mild", "eprior", "mono", "flex", "batch", "guarded"]
EXTRA = [
    "stack",
    "equal",
    "wide_mono",
    "wide_flex",
    "wide_batch",
    "pre_batch",
    "joint_flex",
    "joint_mild",
    "joint_mono",
    "joint_v2_material_raw",
    "joint_v2_balanced",
    "joint_v2_trend_raw",
    "joint_local_batch",
    "local_flex",
    "nested_flex_joint_256",
    "nested_mono_joint_256",
    "joint_poa",
    "joint_v2",
    "typical_e",
]
DISPLAY = PAPER + V4 + EXTRA
GP = ["kriging", "kriging_fixed", "kriging_half"]


def wide_prediction(key, ar, q):
    c = config(OUT / "wide" / (key + ".json"))
    np.testing.assert_array_equal(c["ids"], tasks()[key][0])
    specs = np.array([c["choices"][m]["params"] for m in WEIGHTS])
    return members(ar[0], ar[2], responses(*ar), q, specs)


def one(key, plus=False):
    t, v = tasks()[key]
    x = data()[2]
    ar = arrays(t)
    test = np.isin(np.arange(len(x)), v)
    res = pd.DataFrame(
        {
            "task": key,
            "group": np.arange(len(x)),
            "role": np.where(test, "test", "train"),
        }
    )
    for k in V4[:-1] + (LIMITS if plus else []):
        f = pd.read_csv(POINT / k / key / "pred.csv")
        np.testing.assert_array_equal(f.group, res.group)
        np.testing.assert_array_equal(f.role, res.role)
        res[k] = f.prediction
        if k == "batch":
            res["pre_batch"] = np.maximum(0.0, f.offset + f.factor * f.tree)
        if k in ["capmat", "caplocal"]:
            res["pre_" + k] = np.maximum(0.0, f.offset + f.factor * f.tree)
        if k == "capmat":
            tree = f.tree.to_numpy()
            with np.load(
                OUT / "kriging/nested" / (key + ".npz"), allow_pickle=False
            ) as file:
                np.testing.assert_array_equal(file["ids"], t)
                gp = file["mu"]
                fixed = file["fixed"]
                for ids in (t, v):
                    if len(ids):
                        res.loc[ids, "kriging"] = mix(x[ids], gp[ids], tree[ids])
                        res.loc[ids, "kriging_fixed"] = mix(x[ids], gp[ids], fixed[ids])
            res["kriging_half"] = (res.kriging + res.capmat) / 2
    comp = pd.read_csv(OUT / "stack" / key / "pred.csv")
    np.testing.assert_array_equal(comp.group, res.group)
    np.testing.assert_allclose(comp.poa_mild, res.mild, rtol=0, atol=1.0e-13)
    res[["stack", "equal", "same_tree_flex", "same_tree_batch"]] = comp[
        ["stack", "equal", "single", "batch_mix"]
    ].to_numpy()
    out = wide_prediction(key, ar, x)
    for j, (method, w) in enumerate(WEIGHTS.items()):
        share = np.where(np.isin(x[:, 6], ar[0][:, 6]), w, 1.0)
        res["wide_" + method] = (1.0 - share) * out[:, j] + share * res.mild
    for ids in [t, v]:
        if not len(ids):
            continue
        sub = res.iloc[ids]
        p = sub[["pre_batch", "flex", "mild", "mono", "wide_batch"]].to_numpy()
        adjusted = forward(x[ids], p)
        np.testing.assert_allclose(adjusted[:, 0], sub.batch, atol=3.0e-14, rtol=0)
        if plus:
            np.testing.assert_allclose(
                forward(x[ids], sub[["pre_capmat", "pre_caplocal"]].to_numpy()),
                sub[["capmat", "caplocal"]],
                atol=3.0e-14,
                rtol=0,
            )
        res.loc[ids, ["joint_flex", "joint_mild", "joint_mono", "wide_batch"]] = (
            adjusted[:, 1:]
        )
        res.loc[ids, "guarded"] = directed(
            x[ids], sub.mono.to_numpy(), sub.pre_batch.to_numpy(), True
        )
    return res


def evaluate(block, models, ref, scope, role="test", unit="typical"):
    truth = block[ref].to_numpy()
    p = block[models].to_numpy()
    assert len(p) and np.isfinite(p).all()
    err = p - truth[:, None]
    diff = abs(err)
    mse = (err**2).mean(0)
    return pd.DataFrame(
        {
            "scope": scope,
            "role": role,
            "target": unit,
            "method": models,
            "N": len(block),
            "rmse": np.sqrt(mse),
            "mae": diff.mean(0),
            "r2": 1.0 - mse / truth.var() if truth.var() > 1.0e-18 else np.nan,
            "bias": err.mean(0),
            "within20": (diff <= 0.2 * truth[:, None]).mean(0),
            "within_5cm": (diff <= 0.05).mean(0),
            "worst": diff.max(0),
        }
    )


def views(df, core=False):
    h = df.loc[df.role.eq("test")]
    yield "fixed", "train", df[df.task.eq("fixed") & df.role.eq("train")]
    yield "fixed", "test", h[h.task.eq("fixed")]
    yield "full", "train", df[df.task.eq("full")]
    yield "cv3", "test", h[h.task.str.match("cv_0[0-2]_")]
    if not core:
        for tag, prefix in [
            ("cv20", "cv_"),
            ("fresh20", "fresh_"),
            ("balanced", "balanced_"),
            ("near", "near_"),
            ("source", "source_"),
            ("elastic", "elastic_"),
            ("ward", "ward_"),
        ]:
            yield tag, "test", h[h.task.str.startswith(prefix)]


def folds(key):
    bits = key.split("_")
    if len(bits) == 1:
        return 0, 0
    if len(bits) == 3:
        return int(bits[1]), int(bits[2])
    return (int(bits[1]), 0) if bits[0] == "ward" else (0, int(bits[1]))


def running(df, models, root):
    f = df[df.role.eq("test")]
    by_repeat = []
    by_fold = []
    for (suite, rep), rows in f.groupby(["suite", "repeat"]):
        for target, col in [("typical", "typical"), ("mean", "y")]:
            b = evaluate(rows, models, col, suite, unit=target)
            by_repeat.append(b.assign(repeat=rep))
        for key, part in rows.groupby("task"):
            b = evaluate(part, models, "typical", suite)
            by_fold.append(b.assign(repeat=rep, fold=part.fold.iat[0], task=key))
    per = pd.concat(by_repeat, ignore_index=True)
    csv(per, root / "per_repeat.csv")
    csv(pd.concat(by_fold, ignore_index=True), root / "per_fold.csv")
    if root == CORE:
        return
    ward = per[per.scope.eq("ward")]
    base = per[per.scope.eq("fixed")].set_index(["target", "method"])
    lines = []
    for (k, m), g in ward.groupby(["target", "method"]):
        assert len(g) == 200
        for col in ["r2", "rmse", "mae"]:
            vals = g[col]
            ref = base.loc[(k, m), col]
            hist = (vals >= ref).sum() if col == "r2" else (vals <= ref).sum()
            lines.append(
                {
                    "target": k,
                    "method": m,
                    "metric": col,
                    "fixed": ref,
                    "median": vals.median(),
                    "mean": vals.mean(),
                    "p10": vals.quantile(0.1),
                    "p90": vals.quantile(0.9),
                    "minimum": vals.min(),
                    "maximum": vals.max(),
                    "as_good": int(hist),
                }
            )
    csv(pd.DataFrame(lines), root / "ward.csv")
    lines = []
    for (scope, target), h in per.groupby(["scope", "target"]):
        if h["repeat"].nunique() <= 1:
            continue
        for m in (
            V4
            + ["joint_v2_material_raw", "wide_batch"]
            + [k for k in LIMITS + GP if k in models]
        ):
            for k in PAPER:
                for col in ["rmse", "mae", "r2"]:
                    a = h[h.method.eq(m)].sort_values("repeat")[col].to_numpy()
                    b = h[h.method.eq(k)].sort_values("repeat")[col].to_numpy()
                    diff = (a - b) * (1.0 if col == "r2" else -1.0)
                    lines.append(
                        {
                            "scope": scope,
                            "target": target,
                            "method": m,
                            "reference": k,
                            "metric": col,
                            "wins": int((diff > 0).sum()),
                            "n": len(a),
                            "average_change": (a - b).mean(),
                            "min_delta": (a - b).min(),
                            "max_delta": (a - b).max(),
                        }
                    )
    csv(pd.DataFrame(lines), root / "wins.csv")


def point(keys, workers, core, plus=False):
    root = CORE if core else REVIEW
    ref = pd.read_csv(OUT / "outer.csv.gz").rename(columns={"mild": "training_mild"})
    ctrl = pd.read_csv(OUT / "controls.csv.gz")
    with ProcessPoolExecutor(workers) as pool:
        new = pd.concat(pool.map(partial(one, plus=plus), keys), ignore_index=True)
    id_cols = ["task", "group", "role"]
    prediction = ref.merge(ctrl, on=id_cols, validate="one_to_one").merge(
        new, on=id_cols, validate="one_to_one"
    )
    assert len(prediction) == len(keys) * 98
    choices = (
        ctrl.columns[3:].difference(["train_same_e", "train_same_e_xb"]).to_list()
        + new.columns[3:].to_list()
    )
    show = DISPLAY + (LIMITS + GP if plus else [])
    models = show + [k for k in choices if k not in show]
    assert len(set(choices)) == len(choices) == len(models)
    prediction["suite"] = prediction.task.str.split("_").str[0]
    prediction[["repeat", "fold"]] = np.array(list(map(folds, prediction.task)))
    csv(prediction, root / "predictions.csv.gz")
    csv(prediction[prediction.task == "fixed"], root / "fixed.csv")
    raw = data()[0][["sample_id", "x50_m", "group"]]
    stats = []
    by_support = []
    saved = []
    for scope, role, b in views(prediction, core):
        obs = b.merge(raw, on="group", validate="many_to_many")
        saved.append(obs.assign(scope=scope))
        for frame, target, col in [
            (b, "typical", "typical"),
            (b, "mean", "y"),
            (obs, "event", "x50_m"),
        ]:
            stats.append(evaluate(frame, models, col, scope, role, target))
        if role == "test":
            part = b.assign(
                size=np.where(b.batch_E == 1, "1", np.where(b.batch_E == 2, "2", "3+")),
                support=np.where(
                    b.train_same_e == 0,
                    "unseen",
                    np.where(b.train_same_e < 3, "1-2", "3+"),
                ),
            )
            for col in ["source", "e_gpa", "size", "support"]:
                for tag, s in part.groupby(col):
                    by_support.append(
                        evaluate(s, show, "typical", scope).assign(
                            dimension=col, level=tag
                        )
                    )
    summary = pd.concat(stats, ignore_index=True)
    csv(summary, root / "metrics.csv")
    csv(pd.concat(by_support, ignore_index=True), root / "by_group.csv")
    csv(
        pd.concat(saved, ignore_index=True)[
            [
                "scope",
                "role",
                "task",
                "group",
                "sample_id",
                "x50_m",
                "y",
                "typical",
                *show,
            ]
        ],
        root / "event_predictions.csv.gz",
    )
    running(prediction, models, root)
    print(
        summary[
            (summary.method.isin(PAPER + V4 + ["wide_batch"] + LIMITS + GP))
            & (summary.target == "typical")
        ]
        .pivot(index=["scope", "role"], columns="method", values="r2")
        .round(5)
        .to_string()
    )
    return prediction


def summarize_dist(b, kind, form, scope, role, ref):
    y = b[ref].to_numpy()
    q = b[QCOLS].to_numpy()
    lower = q[:, LO]
    upper = q[:, HI]
    probability = 1.0 - cdf(0.20, q)
    row = {
        "scope": scope,
        "role": role,
        "method": kind,
        "target": form,
        "N": len(y),
        "wis": wis(y, q).mean(),
        "crps": crps(y, q).mean(),
        "brier": np.square(probability - (y > 0.20)).mean(),
        "p_mean": probability.mean(),
        "frequency": (y > 0.2).mean(),
    }
    for i, level in enumerate(LEVELS):
        row["picp" + str(level)] = ((lower[:, i] <= y) & (y <= upper[:, i])).mean()
        row["mpiw" + str(level)] = (upper[:, i] - lower[:, i]).mean()
        row["hits" + str(level)] = int(((lower[:, i] <= y) & (y <= upper[:, i])).sum())
    return row


def intervals(keys, point, root, plus=False):
    raw = data()[0][["sample_id", "x50_m", "group"]]
    out = []
    scores = []
    for kind in METHODS + (["capmat"] if plus else []):
        for form in ["typical", "event"]:
            sub = []
            for key in keys:
                path = INTERVAL / kind / form / key
                f = pd.read_csv(path / "pred.csv.gz")
                b = point[point.task.eq(key)][
                    ["role", "group", "task", "members", "source", "typical", "y", kind]
                ]
                f = f.merge(b, on=["role", "group"], validate="one_to_one")
                np.testing.assert_allclose(f.mu, f[kind], atol=1e-13, rtol=0)
                f = f.drop(columns=[kind])
                assert (
                    len(f) == 98
                    and np.min(np.diff(f[QCOLS], axis=1)) >= 0
                    and f[QCOLS].min().min() >= 0.0
                )
                sub.append(f)
            scored = pd.concat(sub, ignore_index=True)
            scored["p_gt_020"] = 1.0 - cdf(0.2, scored[QCOLS].to_numpy())
            out.append(scored.assign(method=kind, target=form))
            for scope, role, g in views(scored, True):
                event = g.merge(raw, on="group")
                if form == "typical":
                    scores.append(summarize_dist(g, kind, form, scope, role, "typical"))
                    scores.append(
                        summarize_dist(
                            event, kind, "typical_for_event", scope, role, "x50_m"
                        )
                    )
                else:
                    scores.append(
                        summarize_dist(event, kind, form, scope, role, "x50_m")
                    )
    tab = pd.DataFrame(scores)
    csv(tab, root / "intervals.csv")
    csv(pd.concat(out, ignore_index=True), root / "quantiles.csv.gz")
    print(
        tab[tab.scope.eq("cv3")][
            ["method", "target", "N", "wis", "picp80", "mpiw80", "picp95", "mpiw95"]
        ]
        .round(5)
        .to_string(index=False)
    )


def main():
    cli = ArgumentParser()
    cli.add_argument("--core", action="store_true")
    cli.add_argument("--plus", action="store_true")
    cli.add_argument("--point-only", action="store_true")
    cli.add_argument("--workers", type=int, default=6)
    opts = cli.parse_args()
    keys = select(["fixed", "full", "cv"])
    frame = point(
        keys if opts.core else select(["all"]), opts.workers, opts.core, opts.plus
    )
    if not opts.point_only:
        intervals(keys, frame, CORE if opts.core else REVIEW, opts.plus)


if __name__ == "__main__":
    main()
