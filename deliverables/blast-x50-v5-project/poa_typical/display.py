"""Shared titles and score selectors for the Chinese report, workbook, and paper figures."""

from functools import lru_cache

import pandas as pd

from .base import OUT
from .summary import PRED

FIG = OUT / "figures"
POINT = {
    "poa": "POA-XGBoost",
    "mixed": "混合标签 POA",
    "resp_mixed": "混合标签加响应筛选",
    "resp_poa": "纯典型值加响应筛选",
    "default": "默认 XGBoost",
    "default_prior": "默认参数加先验",
    "rf": "POA-RF",
    "bp": "POA-BPNN",
    "svr": "POA-SVR",
    "cat": "POA-CatBoost",
    "lgb": "POA-LightGBM",
    "v2": "上轮方案二融合",
    "mean_e": "同 E 训练均值",
    "typical_e": "同 E 典型值均值",
    "seven": "保留七项输入",
    "nobd": "剔除 B/D",
    "free": "取消单调约束",
    "diverse": "改进 POA",
    "means": "实测均值训练",
    "events": "单次实测训练",
    "paper": "论文表 2 固定参数",
    "paper_raw": "表 2 参数加实测均值",
    "dual": "双模型预测加权",
    "free_locked": "固定参数去约束",
    "seven_locked": "固定参数七输入",
    "nobd_locked": "固定参数去 B/D",
    "means_locked": "固定参数改均值",
    "mix_locked": "固定参数混合标签",
}
STAGE = {
    "rq": "典型值残差",
    "actual": "主模型加单次残差",
    "direct": "典型值直接分位数",
    "events": "单次实测两阶段",
    "direct_events": "实测直接分位数",
    "mixed": "混合模型典型值",
    "mixed_actual": "混合模型单次实测",
    "resp": "响应筛选典型值",
    "resp_actual": "响应筛选单次实测",
    "means": "实测均值两阶段",
}
TARGET = {
    "typical": "平滑典型值",
    "means": "实测均值",
    "events": "单次实测",
    "mixed_label": "混合训练标签",
}
VARIANT = {
    "complete": "完整模型",
    "no_correction": "关闭尺度修正",
    "no_scale": "关闭标准化",
    "no_shrink": "关闭收缩",
    "no_augmentation": "关闭增强",
}
SCHEME = {
    "near": "相近工况五折",
    "fixed": "固定 78/20",
    "cv": "3 次分组五折",
    "five20": "20 次分组五折",
    "balanced": "20 次均衡三折",
    "inner": "训练集内层五折",
    "source": "按编号前缀留出",
    "elastic": "按 E 留出",
    "full": "全量 98 组",
}
ROLE = {"train": "训练集", "test": "测试或验证", "validation": "内层验证"}


@lru_cache(None)
def rd(name):
    return pd.read_csv(PRED / (name + ".csv"))


def fetch(name, **kw):
    table = rd(name)
    for k, val in kw.items():
        table = table[table[k] == val]
    if len(table) != 1:
        raise ValueError((name, kw, len(table)))
    return table.iloc[0]


def point(model="poa", design="fixed", role="test", target="typical"):
    return fetch("point_metrics", method=model, design=design, role=role, target=target)


def interval(
    method="rq", target="typical", design="cv", role="test", variant="complete"
):
    return fetch(
        "interval_metrics",
        method=method,
        design=design,
        role=role,
        target=target,
        variant=variant,
    )


def rel(method, target):
    a = rd("reliability")
    return a[
        (a.design == "cv")
        & (a.method == method)
        & (a.target == target)
        & (a.role == "test")
    ]
