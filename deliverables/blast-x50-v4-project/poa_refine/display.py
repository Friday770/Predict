"""Shared Chinese labels for the report and the verification workbook."""

from functools import lru_cache

import pandas as pd

from .base import OUT

NAME = "X50典型值预测与复核"
BOOK = OUT / "X50典型值实验复核表.xlsx"
METRIC = {"rmse": "RMSE (m)", "mae": "MAE (m)", "r2": "R²"}
METHODS = {
    "poa": "论文 POA 树",
    "mixed": "旧混合标签树",
    "v2": "第二轮局部融合",
    "mild": "限幅标签单树",
    "eprior": "同 E 先验残差",
    "mono": "单行方向版",
    "flex": "单行灵活版",
    "batch": "批量版",
    "guarded": "同批方向版",
    "capmat": "原均值限幅材料版",
    "capped": "原均值限幅单树",
    "caplocal": "原均值限幅局部版",
    "pre_capmat": "限幅材料变换前",
    "v2_material_raw": "原均值材料单行版",
    "lightmat": "轻度材料单行版",
    "caporder": "限幅方向组合",
    "lightorder": "轻度方向组合",
    "capblend": "限幅灵活组合",
    "lightblend": "轻度灵活组合",
    "pre_caplocal": "限幅局部版投影前",
    "kriging": "克里金与 POA 树",
    "kriging_fixed": "克里金与固定树",
    "kriging_half": "克里金与材料等权",
    "pre_batch": "批量版投影前",
    "joint_local_batch": "去掉树的批量版",
    "joint_v2_material_raw": "原均值材料回归",
    "joint_v2_balanced": "材料回归加同 E 中心",
    "joint_v2_trend_raw": "原均值邻域趋势",
    "stack": "内层非负组合",
    "equal": "五模型等权",
    "wide_batch": "宽范围逐折重选",
    "typical_e": "同 E 训练典型均值",
    "joint_poa": "论文树加批量变换",
    "joint_mild": "限幅树加批量变换",
    "joint_flex": "单行灵活加批量变换",
}
SCOPES = {
    "fixed": "固定划分",
    "full": "全量拟合",
    "cv3": "三次五折",
    "cv20": "原20次五折",
    "fresh20": "新增20次五折",
    "balanced": "均衡三折",
    "near": "近似工况分组",
    "source": "来源留出",
    "elastic": "整组留E",
    "ward": "200次重划分",
    "cv": "原20次五折",
    "fresh": "新增20次五折",
}
OBJECTS = {
    "typical": "典型值",
    "light": "轻度处理值",
    "mean": "工况均值",
    "event": "单次实测",
    "typical_for_event": "典型区间对实测",
    "y": "工况均值",
    "x50_m": "单次实测",
}
ROLE = {"test": "验证", "train": "拟合"}


@lru_cache(None)
def read(path):
    return pd.read_csv(OUT / path)


def point(scope, kind="batch", target="typical", role="test", core=False):
    is_extra = (
        kind in ("lightmat", "caporder", "lightorder", "capblend", "lightblend")
        or target == "light"
    )
    folder = (
        "standalone_light"
        if is_extra and core
        else "lightmat"
        if is_extra
        else "core"
        if core
        else "review"
    )
    d = read(folder + "/metrics.csv")
    f = d[
        (d.scope == scope)
        & (d.role == role)
        & (d.method == kind)
        & (d.target == target)
    ]
    assert len(f) == 1, (scope, kind, target, role)
    return f.iloc[0]


def interval(scope, target="typical", kind="batch", role="test"):
    d = read("interval_summary.csv")
    f = d[
        (d.scope == scope)
        & (d.role == role)
        & (d.method == kind)
        & (d.target == target)
    ]
    assert len(f) == 1
    return f.iloc[0]
