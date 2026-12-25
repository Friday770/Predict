"""Common names and source lookups shared by the comparison tables, report and workbook."""

from functools import lru_cache

import pandas as pd

from poa_refine.display import METHODS as PREVIOUS

from .common import OUT
from .score_interval import SCORES

NAME = "X50第四轮对比实验"
BOOK = OUT / "X50对比实验复核表.xlsx"
FIG = OUT / "figures"
MODELS = {
    **PREVIOUS,
    "poa": "POA-XGBoost",
    "batch": "第四轮批量版",
    "default": "默认 XGBoost",
    "rf": "POA-RF",
    "svr": "POA-SVR",
    "bp": "POA-BPNN",
    "lgb": "POA-LightGBM",
    "cat": "POA-CatBoost",
    "seven": "XGB 保留七输入",
    "nobd": "XGB 去 B/D",
    "free": "XGB 去单调约束",
    "no_local": "去局部回归",
    "no_tree": "有同 E 时去树",
    "no_batch": "去同批变换",
    "tree_seven": "树分支保留七输入",
    "tree_nobd": "树分支去 B/D",
    "tree_free": "树分支去单调约束",
    "tree_single": "批量版树单独输出",
    "labels_raw": "两分支用实测均值",
    "labels_typical": "两分支用典型值",
    "no_tree_cap": "取消树标签限幅",
    "same_tree_batch": "改用独立 XGB 选参结果",
    "mean_e": "同 E 训练实测均值",
    "joint_local_batch": "局部回归与旧树回退",
    "joint_v2": "第二轮融合加同批变换",
    "joint_v2_material_raw": "原均值材料回归",
    "equal": "五模型等权",
    "stack": "内层非负组合",
}
NAMES = {
    "direct": "直接分位数",
    "direct_cal": "直接分位数附加校准",
    "rq": "论文树残差分位数",
    "batch": "第四轮批量版",
    "no_scale": "去残差标准化",
    "no_augmentation": "去数据增强",
    "no_shrink": "去分位数收缩",
    "no_correction": "去尺度修正",
}
POINTS = ["default", "rf", "bp", "svr", "cat", "lgb", "poa", "batch"]
STANDALONE = ["seven", "nobd", "free"]
MATCH = ["poa", "default", "rf", "bp", "svr", "cat", "lgb"]
ABLATIONS = [
    "batch",
    "no_local",
    "no_batch",
    "no_tree",
    "tree_seven",
    "tree_nobd",
    "tree_free",
    "no_tree_cap",
    "labels_typical",
    "labels_raw",
]
OTHERS = ["v2", "flex", "guarded", "capmat", "stack", "equal", "joint_v2_material_raw"]
AUX = ["batch", "no_scale", "no_augmentation", "no_shrink", "no_correction"]
DIST = ["direct", "direct_cal", "rq", "batch"]
FORMS = {"typical": "典型值", "mean": "工况实测均值", "event": "单次实测"}
SCOPES = {
    "fixed": "固定划分",
    "cv3": "三次五折",
    "cv20": "原 20 次",
    "fresh20": "新增 20 次",
    "all40": "合并 40 次",
}
for name in MATCH + STANDALONE:
    MODELS["project_" + name] = MODELS[name] + " 加同批变换"
OPT = {
    "POA": "POA",
    "POA-diverse": "改进 POA",
    "PSO": "PSO",
    "TPE": "TPE",
    "GA": "GA",
    "WOA": "WOA",
    "random": "随机搜索",
    "grid": "全网格",
}


@lru_cache(maxsize=36)
def read(name):
    return pd.read_csv(SCORES / (name + ".csv"))


@lru_cache(maxsize=20)
def index(name):
    df = read(name).set_index(["scope", "role", "target", "method"])
    assert df.index.is_unique
    return df


def point(method, scope="all40", target="typical", role="test", short=False):
    return index(("first_" if short else "") + "point_metrics").loc[
        (scope, role, target, method)
    ]


def interval(method, scope="all40", target="typical", role="test", short=False):
    return index(("first_" if short else "") + "interval_metrics").loc[
        (scope, role, target, method)
    ]


def f(v, n=5):
    return f"{v:.{n}f}"


def pc(v):
    return f"{v:.2%}"


def trip(m):
    return [f(m.rmse), f(m.mae), f(m.r2, 4)]


def qtrip(m):
    return [pc(m.picp80), f(m.mpiw80), f(m.wis)]
