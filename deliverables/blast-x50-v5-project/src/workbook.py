"""Generate a Chinese audit workbook with cached, recalculable out-of-fold scores."""

from unicodedata import east_asian_width

import numpy as np
import openpyxl
import pandas as pd
import xlsxwriter

from common import RES
from prepare import DATA, FIELDS

TARGET = RES / "爆破块度实验结果.xlsx"
SUMMARY = RES / "summary"
EV = RES / "evaluation"
EXP = RES / "exploratory"
GRID = RES / "paper_grid"
IT = EXP / "iteration2"
MATERIAL = IT / "material"
NEW = ("material", "free_grid", "continuous")
NAVY = "#102C42"
TEAL = "#066E68"
RUST = "#A5451E"
FONT = "Microsoft YaHei"
MODEL = {
    "material": "正则校准",
    "free_grid": "无正则校准",
    "continuous": "平滑校准",
    "top10": "幂函数前十平均",
    "smooth_top10": "幂函数前十平滑",
    "all": "全部幂函数平均",
    "balanced": "兼顾 E 等权的前十",
    "mix": "幂函数与正则校准平均",
    "best": "内层最优幂函数",
    "fixed": "固定校准",
    **{f"prior_{i}": f"固定幂指数 {i + 1}" for i in range(5)},
    "local": "PSO 局部回归",
    "xgb": "单调 XGBoost",
    "equal": "等权组合",
    "mean": "训练均值",
    "grid": "全网格 XGBoost",
    "stacked": "PSO 组合",
    "monotone": "单调组合",
    "smooth": "E 平滑组合",
    "weighted_projection": "密度加权单调组合",
}
TASK = {
    "heldout": "固定留出",
    "nested": "五次五折",
    "near": "相近成组",
    "prefix": "前缀留出",
    "loo": "留一工况",
}
HEAD = {
    "policy": "补录策略",
    "split_id": "任务号",
    "mean_support": "平均支持数",
    "share": "平方误差占比",
    "bias_m": "偏差 (m)",
    "prediction_mean": "预测均值 (m)",
    "prediction_max": "最大预测 (m)",
    "prediction_min": "最小预测 (m)",
    "reference": "对照模型",
    "delta": "差值",
    "low95": "差值 P2.5",
    "high95": "差值 P97.5",
    "fraction_better": "正则校准胜出比例",
    **{k: MODEL[k] + " (m)" for k in NEW},
    **{k + "_err": MODEL[k] + "误差 (m)" for k in NEW},
    **{k + "_err_abs": MODEL[k] + "绝对误差 (m)" for k in NEW},
    "true_x50_m": "实测 X50 范围 (m)",
    "bias": "有符号偏差 (m)",
    "conditions": "工况数",
    "sse_pct": "平方误差占比",
    "large_rmse": "高段 RMSE (m)",
    "large_bias": "高段偏差 (m)",
    "rest_rmse": "其余 RMSE (m)",
    "hit_fraction": "高段命中比例",
    "false_fraction": "其余误报比例",
    "folds": "折数",
    "repeats": "重复轮数",
    "min_train": "最少训练工况",
    "max_train": "最多训练工况",
    "group": "工况号",
    "sample_id": "样本编号",
    "members": "原样本编号",
    "source": "编号前缀",
    "cluster": "Ward 簇",
    "split": "固定划分",
    "x50_m": "实测 X50 (m)",
    "n": "数量",
    "predicted_m": "局部预测 (m)",
    "paper_m": "XGB 预测 (m)",
    "error_m": "局部误差 (m)",
    "absolute_error_m": "局部绝对误差 (m)",
    "paper_error_m": "XGB 误差 (m)",
    "xgb_abs": "XGB 绝对误差 (m)",
    "repeat": "轮次",
    "fold": "折号",
    "new_e": "未见 E",
    "observations": "实测序列 (m)",
    "action": "处理",
    "spread": "极差 (m)",
    "lower": "最小 (m)",
    "upper": "最大 (m)",
    "median": "中位数 (m)",
    "group_mean": "组均值 (m)",
    "within_error": "实测减均值 (m)",
    "s_b": "S/B",
    "h_b": "H/B",
    "b_d": "B/D",
    "t_b": "T/B",
    "pf": "Pf (kg/m³)",
    "x_b": "Xb (m)",
    "e_gpa": "E (GPa)",
    "t_d": "T/D",
    "model": "模型",
    "rmse": "RMSE (m)",
    "mae": "MAE (m)",
    "r2": "R²",
    "evaluation": "验证方式",
    "unit": "口径",
    "repetitions": "轮数",
    "within_5cm": "误差 ≤ 5 cm",
    "median_absolute_error": "绝对误差中位数 (m)",
    "absolute_error_p90": "绝对误差 P90 (m)",
    "mean_prediction": "局部平均预测 (m)",
    "low_prediction": "局部最小预测 (m)",
    "high_prediction": "局部最大预测 (m)",
    "oof_mae": "局部 MAE (m)",
    "signed_error": "局部有符号偏差 (m)",
    "paper_oof_mae": "XGB MAE (m)",
    "share_sse": "局部平方误差占比",
    "a_group": "工况 A",
    "b_group": "工况 B",
    "a_id": "样本 A",
    "b_id": "样本 B",
    "max_relative_input_gap": "最大相对差",
    "delta_x50_m": "实测均值差 (m)",
    "component": "连通分量",
    "method": "搜索方法",
    "runs": "运行次数",
    "exact_rate": "精确命中率",
    "within_half_mm": "距最优 ≤ 0.5 mm",
    "mean_gap": "平均差 (mm)",
    "median_gap": "差值中位数 (mm)",
    "p90_gap": "差值 P90 (mm)",
    "mean_inner_rmse": "内层 RMSE (m)",
    "sd_rmse": "种子间标准差 (m)",
    "rmse_sd": "轮间标准差 (m)",
    "suite": "验证方式",
    "name": "实验代码",
    "study": "分析",
    "k": "补充工况数",
    "metric": "指标",
    "fixed": "固定留出",
    "seeds": "划分数",
    "mean": "均值",
    "sd": "标准差",
    "p10": "P10",
    "p90": "P90",
    "fraction_below_fixed": "低于固定值的比例",
    "feature": "扫描变量",
    "change": "输入变化幅度",
    "mean_mm": "平均变化 (mm)",
    "p95_mm": "变化 P95 (mm)",
    "max_mm": "最大变化 (mm)",
    "over_5cm": "变化超 5 cm 占比",
    "grid_points": "扫描点数",
    "curves": "工况数",
    "reversals_gt_5mm": "反向超 5 mm (条)",
    "max_reverse_m": "最大反向变化 (m)",
    "rho": "重复指数 ρ",
    "n_train": "训练数",
    "n_eval": "测试数",
    "inner_objective": "内层目标",
    "paper_rmse": "XGB RMSE (m)",
    "paper_mae": "XGB MAE (m)",
    "paper_r2": "XGB R²",
    "constant": "局部常数 (m)",
    "linear": "局部线性 (m)",
    "equal": "等权组合 (m)",
    "pso_blend": "PSO 组合 (m)",
    "monotone_mix": "单调组合 (m)",
    "xgb": "单调 XGB (m)",
    "local": "局部回归 (m)",
}


def csv(path):
    return pd.read_csv(path)


def width(s):
    return sum(2 if east_asian_width(c) in ("F", "W") else 1 for c in str(s))


def decorate(tab):
    tab = tab.copy()
    for field, mapping in {
        "split": {"dev": "开发", "test": "留出"},
        "action": {
            "single": "单次观测",
            "same_value": "同值合并",
            "mean_different": "异值取均值",
        },
        "evaluation": TASK,
        "suite": {
            **TASK,
            "repeat": "二十次五折",
            "fold3": "二十次三折",
            "fold10": "二十次十折",
            "unseen_e": "按 E 留出",
        },
        "model": MODEL,
        "reference": MODEL,
        "policy": {"random": "随机轮换", "nearest": "优先相似", "cover": "优先覆盖"},
        "unit": {"condition": "工况均值", "event": "原始实测"},
        "method": {
            "random": "随机搜索",
            "POA-diverse": "改进 POA",
            "grid": "全网格 RMSE",
            "grid_joint": "全网格混合目标",
            "paper": "论文固定参数",
        },
        "study": {"matched": "同一批工况比较", "unseen_e": "按 E 整组留出"},
        "new_e": {True: "是", False: "否"},
    }.items():
        if field in tab:
            tab[field] = tab[field].map(lambda x, m=mapping: m.get(x, x))
    if "repeat" in tab:
        tab["repeat"] += 1
    if "fold" in tab and tab.fold.dtype.kind in "iu":
        tab["fold"] += 1
    return tab


def materials():
    g = csv(DATA / "groups.csv")
    groupcols = [
        "group",
        "members",
        "n",
        "x50_m",
        "observations",
        "spread",
        "action",
        "split",
        "cluster",
        *FIELDS,
        "t_d",
        "median",
        "lower",
        "upper",
    ]
    yield (
        "工况98",
        "同一行对应唯一的一组七项输入。实测 X50 为组内算术均值，工况号沿用 CSV 中的零起始编号。",
        g[groupcols],
    )
    raw = csv(DATA / "records.csv")
    yield (
        "原始110",
        "顺序与 blast.csv 一致。组内差只用于分析，未据此修改或剔除任何记录。",
        raw[
            [
                "sample_id",
                "group",
                "x50_m",
                "group_mean",
                "within_error",
                "action",
                "split",
                "cluster",
                "source",
                *FIELDS,
            ]
        ],
    )
    yield (
        "重复8",
        "20 条实测涉及 8 组重复输入。序列与样本编号顺序一一对应。",
        g[g.n > 1][groupcols].sort_values("spread", ascending=False),
    )
    yield (
        "相近14",
        "两工况每项输入的较大值除以较小值均不超过 1.05。仅作整组留出压力测试。",
        csv(DATA / "near_pairs.csv"),
    )
    for sheet, tag, src, sub in [
        (
            "留出20",
            "heldout",
            "predictions",
            "开发集仅 78 个工况，另 20 个工况只用于固定留出。",
        ),
        ("工况折外490", "nested", "predictions", "98 个工况每轮验证一次，共五轮。"),
        (
            "实测折外550",
            "nested",
            "raw_predictions",
            "同一工况的预测值映射回每条实测，共 110 条 × 5 轮。",
        ),
    ]:
        a = csv(EV / tag / (src + ".csv"))
        a["paper_error_m"] = a.paper_m - a.x50_m
        a["xgb_abs"] = abs(a.paper_error_m)
        names = [
            "group",
            "sample_id" if src.startswith("raw") else "members",
            "x50_m",
            "predicted_m",
            "paper_m",
            "error_m",
            "absolute_error_m",
            "paper_error_m",
            "xgb_abs",
        ]
        names.extend(
            [s for s in ["repeat", "fold", "n", "source", "new_e", "cluster"] if s in a]
        )
        if tag == "heldout":
            names.extend(FIELDS)
        yield (
            sheet,
            sub + " 误差为预测减实测，XGB 指论文固定参数的单调 XGBoost。",
            a[names],
        )
    a = csv(SUMMARY / "conditions_by_error.csv")
    yield (
        "误差排序",
        "按局部回归的五轮平均绝对误差降序排列。大误差仅列入复核，均参与计分。",
        a[
            [
                "group",
                "members",
                "x50_m",
                "mean_prediction",
                "signed_error",
                "oof_mae",
                "paper_oof_mae",
                "share_sse",
                "low_prediction",
                "high_prediction",
                "source",
                "n",
                "split",
                *FIELDS,
            ]
        ],
    )
    yield (
        "评估总表",
        "每行合并对应的全部折外预测后计分。误差 ≤ 5 cm 一列使用绝对误差。",
        csv(SUMMARY / "scores.csv"),
    )
    yield (
        "五轮明细",
        "每轮把五个测试折拼接，分别按 98 个工况和 110 次实测计分。",
        csv(SUMMARY / "scores_by_repeat.csv")
        .query("evaluation == 'nested'")
        .drop(columns=["repetitions"]),
    )
    yield (
        "外层25折",
        "每行对应一个外层折。未加前缀的误差为 PSO 局部回归。汇总表按全部折外预测计分。",
        csv(EV / "nested" / "folds.csv").drop(columns=["train_groups", "test_groups"]),
    )
    a = csv(SUMMARY / "split_sensitivity.csv")
    a.loc[a.metric == "mae", "metric"] = "MAE (m)"
    a.loc[a.metric == "rmse", "metric"] = "RMSE (m)"
    a.loc[a.metric == "r2", "metric"] = "R²"
    yield (
        "划分波动",
        "200 个相同配额的分层划分，每次重新训练 78 组并测试 20 组。低于固定值的比例反映该指标在分布中的位置。",
        a,
    )
    yield (
        "模型对照",
        "同一套五次五折。实验代码见报告和脚本，包含正式模型、开发候选和事后消融。",
        csv(SUMMARY / "nested_comparison.csv"),
    )
    a = csv(GRID / "efficiency.csv")
    for key in ["mean_gap", "median_gap", "p90_gap"]:
        a[key] *= 1000
    yield (
        "寻优效率",
        "每次仅查 240 个不同组合。每种算法的 300 次运行来自 25 个外层训练折与 12 个种子。",
        a,
    )
    yield (
        "寻优外层",
        "按每个种子的全部折外预测计算指标，再对种子取算术平均。单次确定性方法没有种子间标准差。",
        csv(GRID / "metrics.csv"),
    )
    a = csv(EXP / "metrics.csv").rename(columns={"estimator": "model"})
    a = pd.concat(
        [
            a,
            csv(EXP / "shape_metrics.csv"),
            csv(EXP / "context" / "metrics.csv"),
            csv(EXP / "evolution" / "metrics.csv"),
        ],
        ignore_index=True,
    ).drop_duplicates()
    a["model"] = a.model.replace(
        {
            "damped": "抑制外推",
            "genetic": "正则化遗传算法",
            "average": "抑制外推与遗传算法平均",
            "constant": "局部常数",
            "linear": "局部线性",
            "pso_blend": "PSO 组合",
            "monotone_mix": "单调组合",
            "monotone_local": "单调局部投影",
            "context_all": "带符号约束回归 · 全部平均",
            "context_mix": "带符号约束回归 + XGB",
            "context_1": "带符号约束回归 · 单个",
            "context_32": "带符号约束回归 · 前32",
        }
    )
    yield (
        "探索结果",
        "查看留出成绩后的探索。所有新分折仍使用同一批样本。",
        a.drop_duplicates(["suite", "model"]),
    )
    p = csv(EXP / "predictions.csv").query("suite == 'repeat'")
    other = csv(EXP / "shape_oof.csv").query("suite == 'repeat'")
    a = p.merge(
        other[["group", "repeat", "monotone_mix"]],
        on=["group", "repeat"],
        validate="one_to_one",
    )
    yield (
        "探索1960",
        "98 个工况 × 20 轮。局部常数与局部线性采用固定 ρ = 0.65。",
        a[
            [
                "group",
                "members",
                "repeat",
                "x50_m",
                "xgb",
                "constant",
                "linear",
                "equal",
                "pso_blend",
                "monotone_mix",
            ]
        ],
    )
    yield (
        "少样本校准",
        "按 E 留出包含全部 98 组。配对比较使用 96 组，每一工况等权，重复排列不增加样本量。",
        csv(EXP / "calibration" / "metrics.csv"),
    )
    yield (
        "训练规模",
        "探索性比较，3、5、10 折各做 20 轮，98 折为留一工况。每轮覆盖全部工况，汇总各次误差计分。",
        csv(EXP / "size" / "metrics.csv"),
    )
    yield (
        "分块度误差",
        "正式五次五折按实测均值分段。偏差为预测减实测，只用于回顾性分析。",
        csv(SUMMARY / "by_size.csv").rename(columns={"share_sse": "sse_pct"}),
    )
    a = csv(EXP / "large" / "metrics.csv")
    a["model"] = a.model.str.replace("power_", "训练加权指数 ", regex=False).replace(
        {"nested_power": "内层自动选择"}
    )
    yield (
        "大块度加权",
        "高段指实测大于 0.70 m 的 5 个工况。其余 93 组上的误报比例以各组折外预测超过 0.70 m 计。指数 0 为原等权组合。",
        a,
    )
    yield (
        "方向检查",
        "固定其余变量检查 Pf 非增、Xb 非减。使用各输入的训练范围，部分组合没有实测。",
        csv(SUMMARY / "response_check.csv"),
    )
    a = csv(EXP / "input_stability" / "sensitivity.csv")
    a["change"] = a.change.map(
        {"pct1": "±1%", "pct2": "±2%", "pct5": "±5%", "gpa001": "±0.01 GPa"}
    )
    a["feature"] = a.feature.map({k: HEAD[k].split(" ")[0] for k in FIELDS})
    for prefix in ["mean", "p95", "max"]:
        a[prefix + "_mm"] = 1000 * a.pop(prefix + "_m")
    a["over_5cm"] = a.pop("over_5cm")
    yield (
        "输入敏感性",
        "每次只改变一项输入。20 轮五折 × 98 个工况 × 正负两个方向。统计预测绝对变化，单位为毫米，无新增实测标签。",
        a,
    )
    yield (
        "平滑对照",
        "只对原始读数打分。二十次五折共 1,960 次折外预测。按 E 整组留出共 98 次预测，平滑处理没有改善外推。",
        csv(EXP / "input_stability" / "metrics.csv"),
    )

    # The second round of exploratory models has its own OOF ledger. It does
    # not overwrite the two models locked before the 20-condition holdout.
    z = csv(MATERIAL / "metrics.csv")
    yield (
        "校准模型比较",
        "同一批 98 个工况的后续研究。数量是全部折外预测数，按单次实测计分时每轮有 110 条。",
        z[
            z.model.isin(
                ["material", "free_grid", "continuous", "local", "equal", "xgb"]
            )
        ],
    )
    z = csv(MATERIAL / "predictions.csv").query("suite=='repeat'").copy()
    keys = ["group", "members", "x50_m", *NEW]
    for model in NEW:
        err = model + "_err"
        z[err] = z[model] - z.x50_m
        z[err + "_abs"] = z[err].abs()
        keys.extend([err, err + "_abs"])
    yield (
        "校准折外1960",
        "同一 98 个工况各验证 20 轮，按工况均值计分。误差为预测减实测。任务号沿用 CSV 中的零起始编号。",
        z[[*keys, "repeat", "split_id", "local", "equal", "xgb"]],
    )
    yield (
        "校准偏差98",
        "正则校准模型的二十次五折，按平方误差占比排序。平均支持数为每次同 E、Xb 的训练工况数的均值。",
        csv(MATERIAL / "conditions.csv"),
    )
    z = csv(MATERIAL / "paired.csv").rename(
        columns={"lower": "low95", "upper": "high95"}
    )
    z["metric"] = z.metric.replace({"mae": "MAE (m)", "rmse": "RMSE (m)", "r2": "R²"})
    yield (
        "校准配对",
        "正则校准减对照，误差越低越好，R² 越高越好。按工况重采样 20,000 次，保留每组的全部轮次。未重训。",
        z,
    )
    z = csv(MATERIAL / "stability.csv")
    for key in ["mean", "p95", "max"]:
        z[key + "_mm"] = z.pop(key + "_m") * 1000
    z["change"] = np.where(
        z.change == "abs001",
        np.where(z.feature == "e_gpa", "±0.01 GPa", "±0.01 m"),
        z.change.map({"pct1": "±1%", "pct2": "±2%"}),
    )
    z["feature"] = z.feature.map({"e_gpa": "E", "x_b": "Xb"})
    yield (
        "校准稳定性",
        "每行 3,920 次比较，仅模拟输入读数变化时预测值的波动。单位为毫米，变化后的输入没有实测标签。",
        z,
    )
    yield (
        "现场补录策略",
        "历史回放采用 96 个工况。每个待测工况的备选同类工况不同。三个方案同样排除待测本身，按工况等权。",
        csv(IT / "support" / "metrics.csv"),
    )
    yield (
        "跨来源对照",
        "E 或样本编号前缀仅作来源代理。遇到训练集未见的 E 时，以全局幂函数替代局部校准的估计，另列原模型。",
        csv(IT / "domain" / "metrics.csv").query(
            "unit=='condition' and suite in ['prefix','unseen_e']"
        ),
    )
    selected = []
    for folder, methods in [
        (
            "forests",
            {"all_mix": "随机森林与极端随机树融合", "top3_mix": "袋外前三融合"},
        ),
        (
            "hier_gp",
            {
                "center_mix": "固定分层高斯过程融合",
                "nsga16_mix": "NSGA-II 前 16 组融合",
                "pareto_mix": "非支配解融合",
            },
        ),
        ("rock", {"equal_3_hps": "相同 E、Xb 局部校准"}),
        (
            "calibration_search",
            {
                "shrink_pso": "重加权正则 PSO",
                "pso": "三参数 PSO",
                "hps_both": "固定组合趋势",
            },
        ),
        (
            "trend",
            {"regular16": "趋势搜索正则前 16 组", "all": "全部 2,240 种趋势平均"},
        ),
        (
            "material",
            {
                "material": MODEL["material"],
                "free_grid": MODEL["free_grid"],
                "continuous": MODEL["continuous"],
            },
        ),
    ]:
        comp = (
            csv(IT / folder / "metrics.csv")
            .query("unit=='condition' and suite=='repeat'")
            .copy()
        )
        comp = comp[comp.model.isin(methods)].copy()
        comp["model"] = comp.model.map(methods)
        selected.append(comp)
    yield (
        "追加寻优",
        "探索性研究。全部采用相同的 20 轮五折。表中展示代表性候选，全部候选和参数轨迹见 iteration2 目录。",
        pd.concat(selected, ignore_index=True),
    )


def make_book(path):
    file = xlsxwriter.Workbook(
        str(path), {"strings_to_formulas": False, "strings_to_urls": False}
    )
    file.set_properties(
        {
            "title": "X50 爆破块度点预测与工况追溯",
            "author": "Predict",
            "comments": "原始观测保留，预测单位为米。",
        }
    )

    def fmt(**kw):
        return file.add_format(
            {
                "font_name": FONT,
                "font_size": 10,
                "font_color": NAVY,
                "valign": "vcenter",
                **kw,
            }
        )

    title = fmt(bold=True, font_size=15, font_color="white", bg_color=NAVY, indent=1)
    note = fmt(text_wrap=True, bg_color="#EAF4F3", indent=1)
    head = fmt(
        bold=True, bg_color=TEAL, font_color="white", align="center", text_wrap=True
    )
    link = fmt(
        font_color=TEAL, bold=True, underline=1, align="center", bg_color="#EAF4F3"
    )
    warn = fmt(font_color=RUST, bg_color="#FDEFE4", bold=True)
    formats = {}
    for kind, pattern in {
        "text": None,
        "int": "0",
        "dec": "0.00000",
        "percent": "0.00%",
        "r2": "0.0000",
        "input": "0.00##",
    }.items():
        for alt in [0, 1]:
            style = {
                "bg_color": ["#FFFFFF", "#F2F6F8"][alt],
                "align": "left" if kind == "text" else "right",
                "indent": 1,
            }
            if pattern:
                style["num_format"] = pattern
            formats[kind, alt] = fmt(**style)
    first = file.add_worksheet("结果概览")
    first.hide_gridlines(2)
    first.set_tab_color(TEAL)
    first.set_landscape()
    first.fit_to_pages(1, 1)
    first.set_zoom(90)
    first.freeze_panes(4, 0)
    for j, w in enumerate([21, 23, 13, 16, 16, 15, 19, 24]):
        first.set_column(j, j, w)
    first.merge_range(0, 0, 0, 7, "X50  /  爆破块度点预测与数据追溯", title)
    first.set_row(0, 38)
    first.merge_range(
        1,
        0,
        1,
        7,
        "原始 110 条实测，合并为 98 个工况。重复输入保留实测明细，以组均值为主目标。单位为米。",
        note,
    )
    first.set_row(1, 30)
    first.write_row(
        3,
        0,
        [
            "评估方式",
            "模型",
            "每轮数量",
            "RMSE (m)",
            "MAE (m)",
            "R²",
            "绝对误差 ≤ 5 cm",
            "查看明细",
        ],
        head,
    )
    first.set_row(3, 28)
    table = csv(SUMMARY / "scores.csv")
    for i, (sh, tag, unit, n) in enumerate(
        [
            ("留出20", "heldout", "condition", 20),
            ("工况折外490", "nested", "condition", 490),
            ("实测折外550", "nested", "event", 550),
        ]
    ):
        for j, alg in enumerate(["local", "xgb"]):
            row = 4 + 2 * i + j
            sel = table[
                (table.unit == unit) & (table.model == alg) & (table.evaluation == tag)
            ].iloc[0]
            label = ["固定留出", "五次五折 · 工况", "五次五折 · 实测"][i]
            first.set_row(row, 25)
            first.write(row, 0, label, formats["text", i % 2])
            first.write(row, 1, MODEL[alg], formats["text", i % 2])
            first.write(row, 2, sel.n, formats["int", i % 2])

            def col(letter, sh=sh, n=n):
                return f"'{sh}'!${letter}$5:${letter}${n + 4}"

            err = col("H" if j else "F")
            ab = col("I" if j else "G")
            truth = col("C")
            for ix, (formula, value, kind) in enumerate(
                [
                    (f"=SQRT(SUMSQ({err})/COUNT({err}))", sel.rmse, "dec"),
                    (f"=AVERAGE({ab})", sel.mae, "dec"),
                    (f"=1-SUMSQ({err})/DEVSQ({truth})", sel.r2, "r2"),
                    (f'=COUNTIF({ab},"<=0.05")/COUNT({ab})', sel.within_5cm, "percent"),
                ]
            ):
                first.write_formula(row, ix + 3, formula, formats[kind, i % 2], value)
            first.write_url(row, 7, f"internal:'{sh}'!A1", link, sh)
    for j, line in enumerate(
        [
            "固定留出使用 78 个开发工况。论文参数 XGBoost 在本次留出上误差更低，Db10 占局部回归留出平方误差的 80.84%。",
            "五次五折为内部验证。每轮 98 个工况各预测一次，同一工况的多次预测不能当作独立样本。",
            "局部回归未施加强单调约束。分析 Pf 或 Xb 的变化方向时宜选单调 XGBoost。新来源预测需要现场校准。",
            "校准模型只估计点值，未施加强单调约束。“校准偏差98”列出大误差，“现场补录策略”比较补录实测的影响。",
        ]
    ):
        first.merge_range(11 + j, 0, 11 + j, 7, line, note)
        first.set_row(11 + j, 24)
    first.merge_range(15, 0, 15, 7, "后续探索   /   二十次五折，仍需新实测确认", title)
    first.set_row(15, 29)
    panel = (
        csv(MATERIAL / "metrics.csv")
        .query("unit=='condition' and suite=='repeat'")
        .set_index("model")
    )
    detail = csv(MATERIAL / "predictions.csv").query("suite=='repeat'")
    assert len(detail) == 1960
    for i, alg in enumerate(NEW):
        row = 16 + i
        first.set_row(row, 24)
        first.write(row, 0, "二十次五折 · 工况", formats["text", i % 2])
        first.write(row, 1, MODEL[alg], formats["text", i % 2])
        first.write(row, 2, 98, formats["int", i % 2])

        def span(letter):
            return f"'校准折外1960'!${letter}$5:${letter}$1964"

        err = span("GIK"[i])
        absolute = span("HJL"[i])
        truth = span("C")
        sel = panel.loc[alg]
        ratio = (abs(detail[alg] - detail.x50_m) <= 0.05).mean()
        for j, (formula, value, kind) in enumerate(
            [
                (f"=SQRT(SUMSQ({err})/COUNT({err}))", sel.rmse, "dec"),
                (f"=AVERAGE({absolute})", sel.mae, "dec"),
                (f"=1-SUMSQ({err})/DEVSQ({truth})", sel.r2, "r2"),
                (f'=COUNTIF({absolute},"<=0.05")/COUNT({absolute})', ratio, "percent"),
            ]
        ):
            first.write_formula(row, j + 3, formula, formats[kind, i % 2], value)
        first.write_url(row, 7, "internal:'校准折外1960'!A1", link, "校准折外1960")
    first.merge_range(
        20, 0, 20, 7, "工作表目录     /     点击名称跳转，明细页左上角返回", title
    )
    first.set_row(20, 32)
    sizes = {}
    for i, (name, desc, frame) in enumerate(materials()):
        tab = decorate(frame)
        sizes[name] = tab.shape
        r = 21 + i // 4
        c = 2 * (i % 4)
        first.merge_range(r, c, r, c + 1, "", link)
        first.set_row(r, 24)
        first.write_url(
            r, c, f"internal:'{name}'!A1", link, f"{name}  ·  {len(tab):,} 行"
        )
        sheet = file.add_worksheet(name)
        sheet.hide_gridlines(2)
        sheet.set_tab_color(TEAL if i < 8 else (NAVY if i < 15 else RUST))
        sheet.freeze_panes(4, 2)
        sheet.set_landscape()
        sheet.set_zoom(90)
        sheet.fit_to_pages(1, 0)
        sheet.set_footer("&L爆破块度 X50   /   &A&R&P / &N")
        sheet.repeat_rows(0, 3)
        n = len(tab.columns)
        sheet.write_url(0, 0, "internal:'结果概览'!A1", link, "返回概览")
        sheet.merge_range(0, 1, 0, n - 1, name, title)
        sheet.set_row(0, 34)
        sheet.merge_range(1, 0, 1, n - 1, desc, note)
        sheet.set_row(1, 40 if n < 8 else 29)
        sheet.set_row(2, 6)
        sheet.set_row(3, 31)
        sheet.autofilter(3, 0, 3 + len(tab), n - 1)
        for j, key in enumerate(tab.columns):
            col = tab[key]
            w = max(13 if n >= 8 else 18, width(HEAD[key]) + 6)
            if col.dtype.kind in "iu":
                kind = "int"
            elif col.dtype.kind == "f":
                if key in [
                    "share_sse",
                    "share",
                    "fraction_better",
                    "sse_pct",
                    "hit_fraction",
                    "false_fraction",
                    "fraction_below_fixed",
                    "within_half_mm",
                    "within_5cm",
                    "over_5cm",
                    "exact_rate",
                    "max_relative_input_gap",
                ]:
                    kind = "percent"
                elif key in ["r2", "paper_r2"]:
                    kind = "r2"
                else:
                    kind = "input" if key in FIELDS else "dec"
            else:
                kind = "text"
                w = max(w, max(map(width, col.astype(str))) + 4)
            sheet.set_column(j, j, min(44, w))
            sheet.write(3, j, HEAD[key], head)
            for k, val in enumerate(col):
                form = formats[kind, k % 2]
                if pd.isna(val):
                    sheet.write_blank(4 + k, j, None, form)
                elif name == "校准折外1960" and 6 <= j <= 11:
                    irow = 5 + k
                    letter = "DEF"[(j - 6) // 2]
                    prev = "GIK"[(j - 6) // 2]
                    f = (
                        f"={letter}{irow}-C{irow}"
                        if j % 2 == 0
                        else f"=ABS({prev}{irow})"
                    )
                    sheet.write_formula(4 + k, j, f, form, val)
                elif name in ["留出20", "工况折外490", "实测折外550"] and 5 <= j <= 8:
                    f = ["=D{r}-C{r}", "=ABS(F{r})", "=E{r}-C{r}", "=ABS(H{r})"][
                        j - 5
                    ].format(r=k + 5)
                    sheet.write_formula(4 + k, j, f, form, val)
                else:
                    sheet.write(4 + k, j, val, form)
            if key in [
                "absolute_error_m",
                "xgb_abs",
                "oof_mae",
                "paper_oof_mae",
                "delta_x50_m",
            ]:
                sheet.conditional_format(
                    4,
                    j,
                    3 + len(tab),
                    j,
                    {"type": "cell", "criteria": ">", "value": 0.1, "format": warn},
                )
    first.activate()
    file.close()
    return sizes


def inspect(path, sizes):
    m = openpyxl.load_workbook(path, data_only=True, read_only=True)
    assert m.sheetnames == ["结果概览", *sizes]
    for key, (rows, cols) in sizes.items():
        sheet = m[key]
        assert sheet.max_row == 4 + rows and sheet.max_column == cols
    tab = csv(SUMMARY / "scores.csv")
    rows = tab[
        (tab.evaluation == "nested")
        | ((tab.evaluation == "heldout") & (tab.unit == "condition"))
    ]
    x = m.worksheets[0]
    for j, row in enumerate(rows.itertuples(), 5):
        values = [x.cell(j, i).value for i in range(4, 8)]
        np.testing.assert_allclose(
            values, [row.rmse, row.mae, row.r2, row.within_5cm], rtol=0, atol=1e-13
        )
    data = (
        csv(MATERIAL / "metrics.csv")
        .query("unit=='condition' and suite=='repeat'")
        .set_index("model")
    )
    for j, name in enumerate(NEW, 17):
        row = data.loc[name]
        np.testing.assert_allclose(
            [x.cell(j, i).value for i in range(4, 7)], [row.rmse, row.mae, row.r2]
        )
    m.close()
    m = openpyxl.load_workbook(path, data_only=False, read_only=True)
    assert "SUMSQ" in m.worksheets[0]["D5"].value
    assert "DEVSQ" in m.worksheets[0]["F17"].value
    assert m["校准折外1960"]["L1964"].value == "=ABS(K1964)"
    assert m["实测折外550"]["H554"].value == "=E554-C554"
    m.close()
    print(
        "Workbook checked",
        len(sizes) + 1,
        "sheets",
        sum(r for r, c in sizes.values()),
        "detail rows",
    )


if __name__ == "__main__":
    path = TARGET.with_suffix(".tmp.xlsx")
    s = make_book(path)
    inspect(path, s)
    path.replace(TARGET)
    print(TARGET)
