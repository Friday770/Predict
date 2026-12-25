"""Refit from each eligible subset and check deployment predictions against held-out results."""

import platform
from time import perf_counter

import numpy as np
import pandas as pd
import xgboost

from retrain.base import (
    DATA,
    FIELDS,
    HASH,
    HERE,
    MODELS,
    RESULTS,
    ROOT,
    arr,
    csv,
    plans,
    read,
    write,
)
from retrain.batch_data import LEVELS, TARGETS, batches, transform
from retrain.batch_mix import coefs
from retrain.batch_swarm import CENTRE
from retrain.clean import variants
from retrain.consensus import labels as triple_means
from retrain.consensus_eval import FIXED
from retrain.domain import risk_data
from retrain.forecast import (
    BATCH,
    CONSENSUS,
    CONTROLS,
    MAIN,
    Predictor,
    digest,
    read_table,
)
from retrain.methods import booster, six
from retrain.power import ANCHOR, weights
from retrain.strata import adjust
from retrain.tpe import Model, task_file
from retrain.tpe_report import unpack

EXAMPLES = HERE / "examples"
LABELS = {
    "consensus": "三工况组合平均典型值（非单次实测）",
    "consensus_pso": "三工况组合平均典型值（PSO，非单次实测）",
    "consensus_only": "三工况组合平均典型值（只用修改标签）",
    "xgb_mix": "两版处理标签、五种形式的 XGBoost 均值",
    "tpe_xgb": "TPE 前八名的工况预测",
    "typical_tpe": "TPE 前八名的强平滑典型值（非单次实测）",
    "point": "工况实测均值",
    "lite": "工况实测均值（温和调整训练）",
    "continuous": "工况实测均值（读数连续过渡）",
    "point_pso": "工况实测均值（PSO）",
    "bounded_xgb": "限幅训练的 XGBoost 工况预测",
    "bounded_material": "限幅训练的材料校准工况预测",
    "bounded_pso": "限幅平滑典型值",
    "graph3_pso": "图平滑典型值 τ=3",
    "graph9_pso": "图平滑典型值 τ=9",
    "old_xgb": "未改标签的 XGBoost 工况预测",
    "old_material": "未改标签的材料校准工况预测",
    "typical": "批内强平滑典型值（非单次实测）",
    "typical3": "批内中等平滑典型值（非单次实测）",
    "typical_pso": "批内强平滑典型值（PSO，非单次实测）",
}


def load_weights(table, dim, **selector):
    t = pd.read_csv(table)
    for key, val in selector.items():
        t = t[t[key] == val]
    assert len(t) == 1
    z = t[[f"w{k}" for k in range(dim)]].to_numpy()[0]
    assert np.min(z) >= -1.0e-12 and abs(z.sum() - 1) < 1.0e-12
    return z


def tuned_models(dest, stage, x, n, t, labels, hashes):
    summary = pd.read_csv(RESULTS / "tpe" / "optima.csv")
    tasks = {}
    if stage in ("final", "replay"):
        k = "full" if stage == "final" else "replay"
        i = summary[summary.suite == k].split.item()
        tasks["xgb_mix"] = (i, True)
        tasks["tpe_xgb"] = (i, False)
    if stage != "replay":
        k = 3 if stage == "final" else "ABC".index(stage)
        i = summary[
            (summary.suite == "spread") & (summary["repeat"] == 0) & (summary.fold == k)
        ].split.item()
        tasks["typical_tpe"] = (i, False)
    model = Model(
        x,
        {k: v for k, v in labels.items() if k in ["slope_lite", "bounded", "robust9"]},
        n,
        x[:0],
    )
    info = {}
    for name, (i, initial) in tasks.items():
        with np.load(task_file(i)) as part:
            np.testing.assert_array_equal(part["train"], t)
            picks = np.arange(10) if initial else part["order"]
            configs = [unpack(part["params"][j]) for j in picks]
        info[name] = []
        for k, cfg in enumerate(configs):
            key = f"{name}_{k:02d}"
            file = dest / (key + ".ubj")
            model.fit(cfg).save_model(file)
            hashes[file.name] = digest(file)
            info[name].append({"key": key, **cfg})
    return info


def make_stage(d, jobs, stage, group):
    target = MODELS / stage
    target.mkdir(parents=True, exist_ok=True)
    i = len(jobs) - 1 if stage == "final" else len(jobs) - 2
    t = (
        jobs[i][3]
        if stage in ["final", "replay"]
        else np.flatnonzero(group != "ABC".index(stage))
    )
    x, y, n, med = arr(d.iloc[t])
    sup = {
        "x": x,
        "n": n,
        "groups": t,
        "members": np.array(d.members.iloc[t].tolist(), dtype=str),
    }
    labels = {"observed": y}
    opts = []
    config = {}
    opts.extend(CONSENSUS)
    labels["consensus"] = triple_means(x, y, n)[0]["consensus"]
    config["consensus"] = FIXED
    suite = "full" if stage == "final" else "replay" if stage == "replay" else "spread"
    fold = 0 if stage in ("final", "replay") else "ABC".index(stage)
    config["consensus_pso"] = load_weights(
        RESULTS / "consensus" / "weights.csv",
        14,
        suite=suite,
        repeat=0,
        fold=fold,
        model="strong",
    )
    if stage in ["final", "replay"]:
        opts.extend(MAIN + CONTROLS)
        vs, _ = variants(x, y, n, med)
        for key in ["bounded", "graph3", "graph9"]:
            labels[key] = vs[key]
            config[key + "_pso"] = load_weights(
                RESULTS / "swarm" / "coefficients.csv",
                8,
                split=i,
                model="regular_" + key,
            )
        labels["slope_lite"] = adjust(x, y, n)["slope_lite"]
        for name, alias in [
            ("point", "centre"),
            ("lite", "lite"),
            ("point_pso", "strong"),
        ]:
            config[name] = load_weights(
                RESULTS / "factors" / "coefficients.csv", 32, split=i, model=alias
            )
        with np.load(RESULTS / "factors" / f"{i:03}.npz") as pack:
            np.testing.assert_array_equal(pack["train"], t)
            sup["risk"] = risk_data(x, y, pack["inner"] @ weights(ANCHOR))
    if stage != "replay":
        opts.extend(BATCH)
        tag = "F" if stage == "final" else stage
        z = np.empty((len(t), len(LEVELS)))
        for b in np.unique(group[t]):
            a = group[t] == b
            z[a] = transform(x[a], y[a], n[a])
        for name, key in [("typical", "robust9"), ("typical3", "robust3")]:
            labels[key] = z[:, LEVELS.index(key)]
            config[name] = coefs(CENTRE[TARGETS.index(key)])
        config["typical_pso"] = load_weights(
            RESULTS / "batch" / "weights.csv",
            14,
            design="spread",
            repeat=0,
            batch=tag,
            target="robust9",
        )
        sup["batch"] = group[t]
    np.savez_compressed(target / "support.npz", **sup, **labels)
    tx = six(x)
    fitted = {}
    for name, value in labels.items():
        assert len(value) == len(t) and (value > 0).all()
        m = booster().fit(tx, value)
        path = target / (name + ".ubj")
        m.get_booster().save_model(path)
        fitted[path.name] = digest(path)
        if stage == "final":
            train = pd.read_csv(
                DATA
                / (
                    f"blast_spread_{name}.csv"
                    if name.startswith("robust")
                    else f"blast_{name}.csv"
                )
            )
            np.testing.assert_allclose(
                value, train.x50_adjusted_m.to_numpy(), atol=1e-13, rtol=0
            )
    fitted["support.npz"] = digest(target / "support.npz")
    tuned = tuned_models(target, stage, x, n, t, labels, fitted)
    opts.extend(list(tuned))
    write(
        target / "manifest.json",
        {
            "stage": stage,
            "n": len(t),
            "groups": t,
            "fields": FIELDS,
            "raw_sha256": HASH,
            "options": opts,
            "targets": {k: LABELS[k] for k in opts},
            "weights": config,
            "tpe": tuned,
            "hashes": fitted,
            "python": platform.python_version(),
            "xgboost": xgboost.__version__,
            "batch_design": "spread_0" if stage != "replay" else None,
            "unit": "m",
        },
    )
    return fitted


def compare_stage(stage, x, truth):
    fitted = Predictor(stage)
    out = fitted.forecast(x, "all")
    checked = {}
    for k, expected in truth.items():
        np.testing.assert_allclose(
            out[k], expected, atol=2e-10, rtol=0, err_msg=stage + " " + k
        )
        checked[k] = float(np.max(abs(out[k] - np.asarray(expected))))
    return checked


def check_replay(d):
    f = pd.read_csv(RESULTS / "ablation" / "replay_20.csv")
    baseline = {
        k: f[k].to_numpy()
        for k in [
            "bounded_xgb",
            "bounded_material",
            "bounded_pso",
            "point",
            "xgb_mix",
            "tpe_xgb",
            "lite",
            "point_pso",
            "graph3_pso",
            "graph9_pso",
        ]
    }
    baseline["old_xgb"] = f.observed_xgb.to_numpy()
    baseline["old_material"] = f.observed_material.to_numpy()
    a = pd.read_csv(RESULTS / "consensus" / "swarm_predictions.csv.gz")
    u = a[a.suite == "replay"]
    np.testing.assert_array_equal(u.group, f.group)
    baseline.update(
        consensus=u.fixed.to_numpy(),
        consensus_pso=u.strong.to_numpy(),
        consensus_only=u.pure.to_numpy(),
    )
    x = arr(d.iloc[f.group])[0]
    np.testing.assert_array_equal(
        read_table(ROOT / "examples" / "heldout_inputs.csv")[1], x
    )
    return compare_stage("replay", x, baseline)


def check_batch(d, save=False):
    g = pd.read_csv(RESULTS / "batch" / "predictions.csv.gz")
    c = pd.read_csv(RESULTS / "consensus" / "swarm_predictions.csv.gz")
    c = c[(c.suite == "spread") & (c["repeat"] == 0)].set_index("group")
    hpo = pd.read_csv(RESULTS / "tpe" / "predictions.csv.gz")
    hpo = hpo[(hpo.suite == "spread") & (hpo["repeat"] == 0)].set_index("group")
    t = g[(g["repeat"] == 0) & (g.design == "spread")]
    scores = {}
    for name in "ABC":
        b = t[t.batch == name]
        u = b[b.target == "robust9"]
        h = b[b.target == "robust3"]
        np.testing.assert_array_equal(u.group, h.group)
        query = d.iloc[u.group][["members", *FIELDS]].rename(
            columns={"members": "sample_id"}
        )
        if save:
            csv(query, EXAMPLES / f"batch_{name}.csv")
        truth = {
            "consensus": c.loc[u.group, "fixed"].to_numpy(),
            "consensus_pso": c.loc[u.group, "strong"].to_numpy(),
            "consensus_only": c.loc[u.group, "pure"].to_numpy(),
            "typical": u.fixed.to_numpy(),
            "typical_pso": u.pso.to_numpy(),
            "typical3": h.fixed.to_numpy(),
            "typical_tpe": hpo.loc[u.group, "top8"].to_numpy(),
        }
        scores[name] = compare_stage(name, query[FIELDS].to_numpy(), truth)
    if save:
        u = t[t.target == "robust9"][
            ["group", "members", "batch", "observed_m", "adjusted_m", "fixed", "pso"]
        ].copy()
        u = u.rename(columns={"fixed": "typical", "pso": "typical_pso"})
        u["typical_tpe"] = hpo.loc[u.group, "top8"].to_numpy()
        csv(u, RESULTS / "review" / "typical_98.csv")
    return scores


def speed(x):
    m = Predictor()
    out = []
    for k in [
        "point",
        "consensus",
        "consensus_only",
        "consensus_pso",
        "xgb_mix",
        "tpe_xgb",
        "typical_tpe",
        "bounded_xgb",
        "lite",
        "typical",
        "point_pso",
        "compare",
    ]:
        for size in [1, 98]:
            q = x[:size]
            m.forecast(q, k)
            ms = []
            for _ in range(120):
                st = perf_counter()
                p = m.forecast(q, k)
                ms.append((perf_counter() - st) * 1000)
            assert all(np.isfinite(a).all() for a in p.values())
            out.append(
                {
                    "model": k,
                    "batch_n": size,
                    "median_ms": np.median(ms),
                    "p95_ms": np.quantile(ms, 0.95),
                    "calls": len(ms),
                }
            )
    return pd.DataFrame(out)


def full_tables():
    target = DATA / "adjusted_only"
    ledger = pd.read_csv(DATA / "event_ledger_110.csv")
    for key, name in [
        ("bounded", "bounded"),
        ("slope_lite", "lite"),
        ("spread_robust9", "typical"),
        ("consensus", "consensus"),
    ]:
        a = pd.read_csv(DATA / f"blast_{key}.csv")
        f = a[["members", *FIELDS, "x50_adjusted_m"]].rename(
            columns={"members": "sample_id", "x50_adjusted_m": "x50_m"}
        )
        csv(f, target / f"blast_{name}_98.csv")
        if name != "bounded":
            ledger[f"target_{name}_m"] = a.x50_adjusted_m.to_numpy()[ledger.group]
            ledger[f"{name}_group_delta_m"] = (
                ledger[f"target_{name}_m"] - ledger.target_group_m
            )
            ledger[f"{name}_event_delta_m"] = ledger[f"target_{name}_m"] - ledger.x50_m
        if name == "typical":
            ledger["typical_batch"] = a.batch.to_numpy()[ledger.group]
    csv(ledger, DATA / "changes_110.csv")


def run():
    EXAMPLES.mkdir(exist_ok=True, parents=True)
    _raw, d = read()
    x, _, _, _ = arr(d)
    assignments = batches(x, "spread", 0)
    jobs = plans(d)
    for stage in ["replay", "A", "B", "C", "final"]:
        fitted = make_stage(d, jobs, stage, assignments)
        print("refit", stage, "files", len(fitted))
    full_tables()
    checks = {"replay": check_replay(d), **check_batch(d, True)}
    write(RESULTS / "review" / "export_check.json", checks)
    bench = speed(x)
    csv(bench, RESULTS / "review" / "speed.csv")
    print("maximum reproduction error", max(max(a.values()) for a in checks.values()))
    print(bench.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
