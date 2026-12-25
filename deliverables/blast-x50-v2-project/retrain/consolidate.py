"""Reader-facing scorecard, condition table and identical-fold comparisons."""

import numpy as np
import pandas as pd

from retrain.base import DATA, FIELDS, RESULTS, csv, read, scores, write

DEST = RESULTS / "review"
VIEWS = [
    "old_xgb",
    "original_views",
    "lite_views",
    "bounded_views",
    "xgb_mix",
    "bounded_xgb",
    "point",
    "lite",
]
ALIAS = {"fixed": "consensus", "pure": "consensus_only", "strong": "consensus_pso"}
SPLITS = {
    "previous": "首轮 5 次五折",
    "five": "20 次五折",
    "ten": "20 次十折",
    "loo": "逐工况留一",
    "replay": "既有 78/20 回放",
    "near": "5 次相近成组五折",
    "prefix": "编号前缀整组留出",
    "unseen_e": "E 整组留出",
    "random": "20 次按 E 均衡三折",
    "spread": "20 次输入均衡三折",
    "range": "20 次按范围留出三折",
    "three_e": "20 次按 E 均衡三折",
    "two_e": "20 次按 E 均衡二折",
}
TARGETS = {
    "observed": "未改工况均值",
    "event": "单次实测",
    "consensus": "组合平均典型值",
    "bounded": "限幅平滑参考",
    "robust9": "批内强平滑参考",
}


def card():
    blocks = []

    def add(folder, methods, refs, suites, source="metrics", kind=None):
        m = pd.read_csv(RESULTS / folder / (source + ".csv"))
        m = m.rename(columns={"design": "suite"})
        m = m[
            m.suite.isin(suites) & m.model.isin(methods) & m.reference.isin(refs)
        ].copy()
        if kind is not None:
            m = m[m.target == kind].copy()
        if "target" in m.columns:
            m.loc[m.reference == "target", "reference"] = kind
        m["model"] = m.model.map(methods)
        blocks.append(
            m[
                [
                    "suite",
                    "reference",
                    "model",
                    "n",
                    "rmse",
                    "mae",
                    "r2",
                    "bias_m",
                    "within_5cm",
                ]
            ]
        )

    groups = [
        "previous",
        "five",
        "ten",
        "loo",
        "replay",
        "near",
        "prefix",
        "unseen_e",
        "three_e",
        "two_e",
    ]
    comparisons = ["observed", "event"]
    add("ablation", {a: a for a in VIEWS}, comparisons, groups)
    add(
        "recheck",
        {a: a for a in ["old_material", "continuous", "first_pso"]},
        comparisons,
        groups,
    )
    add("review", {"point_pso": "point_pso"}, comparisons, groups)
    add("review", {"bounded_xgb": "bounded_xgb"}, ["bounded"], groups)
    add("tpe", {"top8": "tpe_xgb"}, comparisons, groups, kind="observed")
    extended = [
        "five",
        "ten",
        "near",
        "replay",
        "unseen_e",
        "prefix",
        "random",
        "spread",
        "range",
        "two_e",
    ]
    add(
        "consensus",
        ALIAS,
        ["consensus", "observed", "event"],
        extended,
        "swarm_metrics",
    )
    add(
        "batch",
        {"fixed": "typical", "pso": "typical_pso"},
        ["target", "observed", "event"],
        ["spread", "random", "range"],
        kind="robust9",
    )
    add(
        "tpe",
        {"top8": "typical_tpe"},
        ["target", "observed", "event"],
        ["spread", "random", "range"],
        kind="robust9",
    )
    z = pd.concat(blocks, ignore_index=True)
    assert not z.duplicated(["suite", "reference", "model"]).any()
    z.insert(0, "验证方式", z.suite.map(SPLITS))
    z.insert(1, "计分目标", z.reference.map(TARGETS))
    assert not z.isna().any().any()
    return z


def full_data(d):
    a = (
        d[["group", "members", "observations", *FIELDS, "n", "y"]]
        .copy()
        .rename(columns={"y": "observed_m"})
    )
    for key, label in [
        ("bounded", "bounded"),
        ("slope_lite", "lite"),
        ("consensus", "consensus"),
        ("spread_robust9", "typical"),
    ]:
        z = pd.read_csv(DATA / f"blast_{key}.csv")
        np.testing.assert_array_equal(z.group, a.group)
        a[label + "_m"] = z.x50_adjusted_m
        a[label + "_delta_m"] = z.delta_m
        if label == "consensus":
            a["n_combinations"] = z.n_combinations
        if label == "typical":
            a["batch"] = z.batch
    a["bounded_limit_m"] = 0.10 / np.sqrt(a.n)
    a["consensus_over_10cm"] = a.consensus_delta_m.abs() > 0.10 + 1e-12
    csv(a, DATA / "conditions_98.csv")
    disp = []
    g = a.groupby("e_gpa")
    for key in ["observed", "lite", "bounded", "consensus", "typical"]:
        col = key + "_m"
        gap = a[col] - a.observed_m
        err = a[col] - g[col].transform("mean")
        disp.append(
            {
                "model": key,
                "modified": int((gap.abs() > 1e-10).sum()),
                "mean_abs_change": abs(gap).mean(),
                "max_abs_change": abs(gap).max(),
                "over_10cm": int((abs(gap) > 0.1 + 1e-10).sum()),
                "all_sd": a[col].std(),
                "within_e_sd": np.sqrt((err**2).sum() / (len(a) - a.e_gpa.nunique())),
                "above_70cm": int((a[col] > 0.70).sum()),
            }
        )
    disp = pd.DataFrame(disp)
    disp["sd_reduction"] = 1 - disp.within_e_sd / disp.within_e_sd.iloc[0]
    csv(disp, DEST / "adjustment_summary.csv")
    return disp


def predictions():
    z = pd.read_csv(RESULTS / "ablation" / "predictions.csv.gz")
    con = pd.read_csv(RESULTS / "consensus" / "swarm_predictions.csv.gz")
    review = pd.read_csv(DEST / "predictions.csv.gz")
    tpe = pd.read_csv(RESULTS / "tpe" / "predictions.csv.gz")
    keys = ["group", "suite", "repeat", "fold"]
    sub = z[
        z.suite.isin(["five", "ten", "near", "unseen_e", "prefix", "replay", "two_e"])
    ]
    for p, cols in [
        (
            review,
            [
                "old_material",
                "point_pso",
                "risk_m",
                "same_e_n",
                "within_support",
                "bounded",
            ],
        ),
        (con, ["consensus", "fixed", "strong", "pure"]),
        (tpe, ["top8"]),
    ]:
        sub = sub.merge(p[[*keys, *cols]], on=keys, how="left", validate="one_to_one")
    sub = sub.rename(
        columns={
            "consensus": "consensus_reference_m",
            "bounded": "bounded_reference_m",
            "top8": "tpe_xgb",
            **ALIAS,
        }
    )
    assert sub.drop(columns=["risk_m"]).notna().all().all()
    csv(sub, DEST / "common_predictions.csv.gz")
    a = pd.read_csv(RESULTS / "ablation" / "replay_20.csv")
    b = sub[sub.suite == "replay"]
    np.testing.assert_array_equal(a.group, b.group)
    for k in ["consensus_reference_m", "consensus", "consensus_pso", "consensus_only"]:
        a[k] = b[k].to_numpy()
    for k in [
        "point",
        "bounded_xgb",
        "xgb_mix",
        "tpe_xgb",
        "consensus",
        "consensus_only",
    ]:
        a[k + "_error_vs_observed_m"] = a[k] - a.observed
    a["consensus_error_vs_typical_m"] = a.consensus - a.consensus_reference_m
    csv(a, DEST / "comparison_20.csv")
    return a


def review():
    _, d = read()
    d0 = full_data(d)
    a = predictions()
    c = card()
    csv(c, RESULTS / "scorecard.csv")
    rep = pd.read_csv(RESULTS / "ablation" / "predictions.csv.gz")
    comparison = []
    for suite in ["five", "ten", "resampling", "previous", "near"]:
        f = rep[rep.suite == suite]
        for r, z in f.groupby("repeat"):
            for k in VIEWS:
                comparison.append(
                    dict(suite=suite, repeat=r, model=k, **scores(z.observed, z[k]))
                )
    con = pd.read_csv(RESULTS / "consensus" / "swarm_rounds.csv")
    us = con[(con.reference == "consensus") & con.model.isin(ALIAS)].copy()
    us["model"] = us.model.map(ALIAS)
    all_rounds = pd.concat(
        [pd.DataFrame(comparison).assign(reference="observed"), us.drop(columns=["n"])],
        ignore_index=True,
    )
    csv(all_rounds, DEST / "all_rounds.csv")
    record = {}
    for name in [
        "swarm/configuration",
        "batch/swarm_run",
        "factors/search",
        "consensus/swarm_run",
    ]:
        import json

        rec = json.loads((RESULTS / (name + ".json")).read_text())
        record[name] = rec["eval"]
    record["total"] = sum(record.values())
    write(DEST / "gpu_evaluations.json", record)
    print(d0.round(5).to_string(index=False))
    print(
        c.query(
            "suite=='replay' and model in ['xgb_mix','point','old_xgb','bounded_xgb','consensus'] and reference!='event'"
        )
        .round(5)
        .to_string(index=False)
    )
    assert len(a) == 20


if __name__ == "__main__":
    review()
