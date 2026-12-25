"""Same-fold evaluation of standalone models, batch transformations and ablations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from poa_refine.batch import forward
from poa_typical.base import config, csv, data, digest, typical

from .common import ABLATE, ALL, COMPARE, OUT, PRIOR, V3, V4, point_path, tasks
from .score_interval import SCOPE, SCORES, meta

EXISTING = [
    "poa",
    "default",
    "typical_e",
    "mean_e",
    "v2",
    "guarded",
    "mono",
    "flex",
    "capmat",
    "kriging",
    "equal",
    "joint_v2_material_raw",
    "mixed",
    "mild",
    "joint_v2",
    "joint_local_batch",
    "stack",
    "same_tree_batch",
    "eprior",
]
PAPER = ["poa", "default", *COMPARE]
EXTRA = [
    "no_local",
    "no_tree",
    "labels_raw",
    "labels_typical",
    "no_tree_cap",
    "tree_seven",
    "tree_nobd",
    "tree_free",
    "no_batch",
    "tree_single",
]
JOINKEY = ["task", "group", "role"]


def view(mode):
    return (
        EXISTING
        + ["batch", *EXTRA]
        + (
            []
            if mode == "ablate"
            else [*COMPARE, *ABLATE, *["project_" + k for k in PAPER + list(ABLATE)]]
        )
    )


@lru_cache(maxsize=1)
def historical():
    names = JOINKEY + EXISTING + ["pre_batch", "batch", "joint_poa", "typical", "y"]
    f = pd.read_csv(V4 / "review/predictions.csv.gz", usecols=names)
    z = f[f.task.isin(ALL)]
    assert not z.duplicated(JOINKEY).any() and len(z) == 201 * 98
    return {k: g.set_index("group").sort_index() for k, g in z.groupby("task")}


def build(key, mode):
    t, v = tasks()[key]
    ref = historical()[key]
    out = (
        pd.read_csv(OUT / "batch_point" / (key + ".csv"))
        .sort_values("group")
        .set_index("group")
    )
    np.testing.assert_array_equal(out.index, np.arange(98))
    np.testing.assert_array_equal(out.index[out.role == "train"], t)
    np.testing.assert_array_equal(out.index[out.role == "test"], v)
    np.testing.assert_array_equal(out.role, ref.role)
    np.testing.assert_allclose(out.batch, ref.batch, rtol=0, atol=2e-12)
    np.testing.assert_allclose(out.no_batch, ref.pre_batch, rtol=0, atol=2e-12)
    for idx in [t, v]:
        np.testing.assert_allclose(
            ref.typical.to_numpy()[idx], typical(idx), atol=1e-12, rtol=0
        )
    out = out.join(ref[EXISTING])
    info = []
    if mode != "ablate":
        for k in ["poa", "batch", *COMPARE, *ABLATE]:
            src = point_path(key, k)
            win = config(src / "best.json")
            np.testing.assert_array_equal(win["inner_group_ids"], t)
            assert win["budget"] == 240 and win["seed"] == 20260 and win["task"] == key
            assert win["trace_sha256"] == digest(src / "trace.csv")
            tr = pd.read_csv(src / "trace.csv")
            assert (
                len(tr) == tr.code.nunique() == 240
                and int(tr.code.iat[tr.objective.argmin()]) == win["code"]
            )
            np.testing.assert_allclose(
                tr[["r1", "r2", "r3"]].mean(axis=1), tr.objective, rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                tr.objective.min(), win["objective"], rtol=0, atol=1e-12
            )
            d = pd.read_csv(src / "pred.csv")
            np.testing.assert_array_equal(d.group, out.index)
            np.testing.assert_array_equal(d.role, out.role)
            if k in ["poa", "batch"]:
                np.testing.assert_allclose(out[k], d.prediction, rtol=0, atol=2e-12)
            else:
                out[k] = d.prediction.to_numpy()
            info.append(
                {
                    "task": key,
                    "method": k,
                    "seed": win["seed"],
                    "budget": win["budget"],
                    "code": win["code"],
                    "step": win["step"],
                    "objective": win["objective"],
                    "source": str(src.relative_to(OUT.parents[1])),
                    "params": str(win["params"]),
                }
            )
        keys = PAPER + list(ABLATE)
        x = data()[2]
        projected = np.empty((len(out), len(keys)))
        for idx in (t, v):
            projected[idx] = forward(x[idx], out[keys].to_numpy()[idx])
        np.testing.assert_allclose(projected[:, 0], ref.joint_poa, atol=1e-13, rtol=0)
        out[["project_" + k for k in keys]] = projected
    return out.reset_index(), info


def block_metrics(d, models, field):
    y = d[field].to_numpy()
    delta = d[models].to_numpy() - y[:, None]
    assert np.isfinite(delta).all() and len(delta) == len(y)
    mse = np.square(delta).mean(0)
    return pd.DataFrame(
        {
            "method": models,
            "N": len(y),
            "mse": mse,
            "rmse": np.sqrt(mse),
            "mae": np.abs(delta).mean(0),
            "r2": 1 - mse / y.var() if y.var() > 1e-15 else np.nan,
            "bias": delta.mean(0),
            "within20": (np.abs(delta) <= 0.2 * y[:, None]).mean(0),
            "within_5cm": (np.abs(delta) <= 0.05).mean(0),
            "worst": np.abs(delta).max(0),
        }
    )


def report(z, mode):
    tag = {"priority": "first_point", "all": "point", "ablate": "point_ablation"}[mode]
    models = view(mode)
    dd = z.merge(meta(), on=JOINKEY, validate="one_to_one")
    assert len(dd) == len(z)
    base = dd[(dd.role == "test") | (dd.task == "fixed")].copy()
    base["repeat"] = base.task.map(
        lambda k: 0 if k == "fixed" else int(k.split("_")[1])
    )
    base["fold"] = base.task.map(lambda k: 0 if k == "fixed" else int(k.split("_")[2]))
    raw = data()[0][["group", "sample_id", "x50_m"]]
    events = base.merge(raw, on="group", validate="many_to_many")
    assert not events.duplicated(["task", "sample_id"]).any()
    res = []
    rep = []
    fold = []
    for target, frame, ref in [
        ("typical", base, "typical"),
        ("mean", base, "y"),
        ("event", events, "x50_m"),
    ]:
        for scope, keys in SCOPE.items():
            part = frame[frame.task.isin(keys)]
            if part.task.nunique() != len(keys):
                continue
            if scope != "fixed":
                if scope == "all40":
                    part = part.assign(
                        repeat=part.repeat + 20 * part.task.str.startswith("fresh_")
                    )
                n = len(keys) // 5
                assert len(part) == (110 if target == "event" else 98) * n
                assert not part.duplicated(
                    ["repeat", "sample_id" if target == "event" else "group"]
                ).any()
                for r, case in part.groupby("repeat"):
                    rep.append(
                        block_metrics(case, models, ref).assign(
                            target=target, scope=scope, repeat=r
                        )
                    )
            for role, case in part.groupby("role"):
                res.append(
                    block_metrics(case, models, ref).assign(
                        target=target, scope=scope, role=role
                    )
                )
        for (key, role), g in frame.groupby(["task", "role"]):
            fold.append(
                block_metrics(g, models, ref).assign(task=key, target=target, role=role)
            )
    total = pd.concat(res, ignore_index=True)
    old = pd.read_csv(V4 / "review/metrics.csv")
    cols = ["scope", "target", "role", "method"]
    num = ["N", "rmse", "mae", "r2"]
    verify = total.merge(old, on=cols, validate="one_to_one")
    assert len(verify) >= 100
    for k in num:
        np.testing.assert_allclose(
            verify[k + "_x"], verify[k + "_y"], atol=2e-12, rtol=0
        )
    if mode != "ablate":
        orig = pd.read_csv(V3 / "review/point_metrics.csv")
        orig = orig[
            (orig.target == "typical") & orig.design.isin(["fixed", "cv"])
        ].rename(columns={"design": "scope"})
        orig["scope"] = orig.scope.replace({"cv": "cv3"})
        verify = total.merge(orig, on=cols, validate="one_to_one")
        assert len(verify[verify.method.isin(PAPER + list(ABLATE))]) == 30
        for k in num:
            np.testing.assert_allclose(
                verify[k + "_x"], verify[k + "_y"], atol=2e-12, rtol=0
            )
    csv(total, SCORES / (tag + "_metrics.csv"))
    csv(pd.concat(rep, ignore_index=True), SCORES / (tag + "_repeats.csv"))
    csv(pd.concat(fold, ignore_index=True), SCORES / (tag + "_folds.csv"))
    csv(base, SCORES / (tag + "_cases.csv.gz"))
    if mode == "all":
        csv(dd, SCORES / "point_training_and_test.csv.gz")
    print("Existing metrics matched, including", len(verify), "rows")
    for scope in ["cv3"] if mode == "priority" else ["cv20", "fresh20", "all40"]:
        subset = total[(total.scope == scope) & (total.target == "typical")]
        print(
            scope,
            subset[["method", "N", "rmse", "mae", "r2"]]
            .sort_values("rmse")
            .round(6)
            .to_string(index=False),
        )


def run(mode):
    keys = PRIOR if mode == "priority" else ALL
    data()
    tasks()
    historical()
    meta()
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(build, k, mode) for k in keys]
        items = [j.result() for j in jobs]
    z = pd.concat([a for a, b in items], ignore_index=True)
    if mode != "ablate":
        csv(
            pd.DataFrame([r for a, b in items for r in b]),
            SCORES
            / (
                "point_parameters.csv"
                if mode == "all"
                else "first_point_parameters.csv"
            ),
        )
    report(z, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["priority", "ablate", "all"], default="all")
    run(parser.parse_args().mode)
