"""Manuscript tables and model selection record driven by checked score files."""

import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import pandas as pd

from comparison_v4.paper_tables import Manuscript
from poa_typical.base import config, digest, write
from poa_typical.document import f, pc

from .score import ORIGINAL
from .train import FORMS, INTERVAL, METHOD, MODELS, OPTIMIZER, OUT, POINT, ROOT, SEED
from .verify import CHECKS, SCORES, SELECTED, frozen

NAME = "X50改进POA实验存档"
BOOK = "X50改进POA复核表"
POINT_NAMES = {
    SELECTED: "改进 POA 批量融合",
    ORIGINAL: "原版 POA 批量融合",
    "poa": "POA-XGBoost",
    "project_poa": "POA-XGBoost 加批内变换",
    "default": "默认 XGBoost",
    "rf": "POA-RF",
    "bp": "POA-BPNN",
    "svr": "POA-SVR",
    "cat": "POA-CatBoost",
    "lgb": "POA-LightGBM",
    "joint_v2_material_raw": "原均值材料回归",
    "equal": "五模型等权",
    "stack": "内层非负组合",
}
AB = {
    "no_local": "去局部回归",
    "no_batch": "去批内变换",
    "no_tree": "有同 E 支持时去树",
    "tree_free": "树分支去单调约束",
}
INTERVAL_NAMES = {
    SELECTED: "改进 POA 融合残差法",
    ORIGINAL: "原版 POA 融合残差法",
    "rq": "POA-XGBoost 残差法",
    "direct": "直接分位数 LightGBM",
    "direct_cal": "直接法加尺度校准",
    "no_correction": "去尺度修正",
    "no_shrink": "去分位数收缩",
    "no_scale": "去残差标准化",
    "no_augmentation": "去训练增强",
}
TARGETS = {"typical": "批内典型值", "mean": "工况均值", "event": "单次实测"}
SCOPES = [
    ("fixed", "train", "固定训练"),
    ("fixed", "test", "固定留出"),
    ("cv3", "test", "前三次五折"),
    ("cv20", "test", "原 20 次五折"),
    ("fresh20", "test", "新增 20 次五折"),
    ("all40", "test", "合并 40 次五折"),
]


@cache
def frame(name):
    return pd.read_csv(SCORES / (name + ".csv"))


def metric(kind="point", method=SELECTED, target="typical", scope="all40", role="test"):
    d = frame(kind + "_metrics")
    hit = d[
        d.method.eq(method) & d.target.eq(target) & d.scope.eq(scope) & d.role.eq(role)
    ]
    assert len(hit) == 1
    return hit.iloc[0]


def solver_table():
    s = pd.read_csv(CHECKS / "optimizer_metrics.csv")
    return s[
        (s.scope == "cv3")
        & (s.target == "typical")
        & (s.budget == 240)
        & (s.model == "batch")
    ].sort_values("rmse")


def trip(r):
    return [f(r.rmse, 6), f(r.mae, 6), f(r.r2, 5)]


def pair(kind, control, metric):
    z = frame(kind + "_paired")
    a = z[
        (z.unit == "source")
        & (z.target == "typical")
        & (z.control == control)
        & (z.metric == metric)
    ]
    assert len(a) == 1
    return a.iloc[0]


def point_page(d):
    d.heading("1　改进鹈鹕优化算法的 X50 典型值预测")
    d.par(
        "改进鹈鹕优化算法（POA-diverse）为先验约束 XGBoost 选参。训练集有相同弹性模量 E 时，树与局部回归的权重为 10% 和 90%，否则仅用树。最后平滑同批、同 E 工况的预测值。"
    )
    d.par(
        "110 条原始实测按七项输入合并为 98 个工况。训练与留出子集分别构造典型值，同一工况始终在同一折。外层进行 40 次分组五折，内层三次五折。主试验种子 20260，每次评估 240 种不同配置。"
    )
    d.par(
        "当离散超参数组合重复时，从当前前三名中抽取个体并扰动一个参数，最多尝试 6 次，再尝试 Sobol 序列。所有算法比较均沿用事先规定的候选预算。",
        True,
    )
    rows = []
    for scope, role, label in SCOPES:
        r = metric(scope=scope, role=role)
        e = metric(target="event", scope=scope, role=role)
        rows.append([label, str(r.N), *trip(r), str(e.N), f(e.rmse, 5), f(e.r2, 5)])
    d.tab(
        "表 1　同一点预测在两种评分目标上的表现",
        [
            "数据范围",
            "工况数",
            "典型 RMSE",
            "典型 MAE",
            "典型 R²",
            "实测数",
            "实测 RMSE",
            "实测 R²",
        ],
        rows,
        [3.13, 1.62, 2.45, 2.18, 1.98, 1.64, 2.45, 1.98],
    )
    d.par(
        "误差单位为 m。固定留出仅用于历史回放，前三次包含在原 20 次中。合并指标用全部折外预测重算。3,920 个工况条目和 4,400 个实测条目来自相同的历史数据，未使用独立矿山外测。",
        True,
    )
    rows = [
        [label, *trip(metric(method=k, scope="fixed")), *trip(metric(method=k))]
        for k, label in POINT_NAMES.items()
    ]
    d.tab(
        "表 2　相同划分下的典型值预测对照",
        [
            "模型",
            "留出 RMSE",
            "留出 MAE",
            "留出 R²",
            "折外 RMSE",
            "折外 MAE",
            "折外 R²",
        ],
        rows,
        [4.98, 2.25, 2.14, 1.95, 2.25, 2.14, 1.95],
    )
    sel = metric()
    base = metric(method="poa")
    pair_old = pair("point", ORIGINAL, "rmse")
    d.par(
        f"相对逐行 POA-XGBoost，选定模型的折外 RMSE 下降 {pc(1 - sel.rmse / base.rmse)}，这包含融合和批内处理的作用。仅换优化器，RMSE 上升 {pair_old.delta * 1000:.3f} mm。原均值材料回归、五模型等权和内层非负组合的 RMSE 更低。"
    )
    d.par(
        f"按 10 个编号前缀成组配对重采样 50,000 次，改进版减原版融合的 RMSE 差值 95% 经验范围为 [{pair_old.p025 * 1000:.3f}, {pair_old.p975 * 1000:.3f}] mm。范围只反映样本构成的影响，来源以前缀近似。",
        True,
    )
    sol = solver_table().set_index("method")
    d.par(
        f"在前三次五折的 12 个种子对比中，内层网格最优命中率从原版的 {pc(sol.loc['POA', 'optimal_rate'])} 升至 {pc(sol.loc[OPTIMIZER, 'optimal_rate'])}。改进版平均折外 RMSE 为 {sol.loc[OPTIMIZER, 'rmse']:.6f} m，GA 为 {sol.loc['GA', 'rmse']:.6f} m。此处均值与表 1 的单种子结果分列。",
        True,
    )


def interval_page(d):
    d.heading("2　X50 预测区间与消融对比")
    d.par(
        "第二阶段分别拟合批内典型值和单次实测的残差分布。每个训练折用 TPE 比较 32 组参数，按内层加权区间得分（WIS）选择 19 个分位点的 LightGBM 模型及尺度系数。下表汇总 40 次分组五折的留出结果。"
    )
    t = metric("interval")
    e = metric("interval", target="event")
    rows = []
    for p in (80, 85, 90, 95):
        row = [f"{p}%"]
        for r in (t, e):
            row.extend([str(int(r[f"hits{p}"])), pc(r[f"picp{p}"]), f(r[f"mpiw{p}"])])
        rows.append(row)
    d.tab(
        "表 3　两种目标的区间覆盖率和平均宽度",
        [
            "标称水平",
            "典型命中数",
            "典型覆盖率",
            "典型宽度",
            "实测命中数",
            "实测覆盖率",
            "实测宽度",
        ],
        rows,
        [2.2, 2.5, 2.65, 2.35, 2.5, 2.65, 2.35],
    )
    rows = []
    for k, label in INTERVAL_NAMES.items():
        row = [label]
        for target in ("typical", "event"):
            r = metric("interval", k, target)
            row += [pc(r.picp80), f(r.mpiw80), f(r.wis, 6)]
        rows.append(row)
    d.tab(
        "表 4　标称 80% 区间与多水平 WIS",
        [
            "模型",
            "典型覆盖率",
            "典型宽度",
            "典型 WIS",
            "实测覆盖率",
            "实测宽度",
            "实测 WIS",
        ],
        rows,
        [4.9, 2.43, 2.04, 2.17, 2.43, 2.04, 2.17],
    )
    d.par(
        "宽度和 WIS 单位均为 m。WIS 越小越好，综合 80%、85%、90%、95% 区间和中位数。表 4 最后四行逐项关闭改进版的相应组件，其余参数不变。覆盖率应结合宽度与标称水平解读。",
        True,
    )
    off = metric("interval", "no_correction")
    k = pair("interval", "no_augmentation", "wis")
    d.par(
        f"关闭尺度修正后，典型值的 80% 区间覆盖率降至 {pc(off.picp80)}。关闭增强后 WIS 略低。完整模型与无增强模型的 WIS 差值（前者减后者）95% 经验范围为 [{k.p025 * 1000:.3f}, {k.p975 * 1000:.3f}] mm，包含零。"
    )
    rows = []
    for name, label in {SELECTED: "选定模型", **AB}.items():
        rows.append(
            [
                label,
                *trip(metric(method=name)),
                *trip(metric(method=name, target="event")),
            ]
        )
    d.tab(
        "表 5　固定各折已选参数的点预测消融",
        [
            "模型",
            "典型 RMSE",
            "典型 MAE",
            "典型 R²",
            "实测 RMSE",
            "实测 MAE",
            "实测 R²",
        ],
        rows,
        [4.3, 2.3, 2.24, 1.98, 2.3, 2.24, 1.98],
    )
    d.par(
        "批内变换降低了典型值的误差，但单次实测的误差有所上升。去掉局部回归后，两种目标的误差均增大。若要判断某次爆破的波动，应查看单次实测区间。"
    )
    d.par(
        "部署版使用全部 98 个工况。批次须按实际计划预先确定，同批相同 E 的其他输入会影响结果。只有树分支约束 Pf 非增、Xb 非减，融合输出没有整体单调保证。外推至未见 E 或新场地时需现场数据复核。",
        True,
    )


def selection():
    versions = {}
    for stage in ("fixed", "full"):
        b = config(POINT / METHOD / stage / "best.json")
        models = MODELS / stage
        versions[stage] = {
            "training_groups": len(b["inner_group_ids"]),
            "winning_code": b["code"],
            "step": b["step"],
            "inner_rmse_m": b["objective"],
            "tree_params": b["params"],
            "trace_sha256": b["trace_sha256"],
            "interval_params": {
                form: config(INTERVAL / METHOD / form / stage / "best.json")[
                    "parameters"
                ]
                for form in FORMS
            },
            "files_sha256": {
                str(p.relative_to(ROOT)): digest(p)
                for p in sorted(models.rglob("*"))
                if p.is_file()
            },
        }
    assert all(len(s["files_sha256"]) == 42 for s in versions.values())
    files = ["point_metrics", "interval_metrics"]
    write(
        ROOT / "selection.json",
        {
            "version": "v5",
            "optimizer": OPTIMIZER,
            "source": "user selection",
            "method": "batch",
            "entrypoint": "python -m poa_diverse.predict",
            "default_stage": "full",
            "outcome": "within-batch typical X50 in m",
            "original_data_sha256": digest(ROOT.parent / "blast.csv"),
            "protocol_sha256": digest(ROOT / "选定方案.md"),
            "previous_comparison_manifest_sha256": digest(
                ROOT.parent / "comparison_v4" / "X50对比实验成果" / "delivery.sha256"
            ),
            "first_stage": {
                "algorithm": "constrained XGBoost + local regression + batch transform",
                "population": 12,
                "seed": SEED,
                "budget": 240,
                "tree_seed": 2026,
                "tree_weight_if_seen_E": 0.1,
                "tree_weight_if_unseen_E": 1.0,
            },
            "second_stage": {
                "algorithm": "TPE + RQ-LightGBM",
                "seed": 48160,
                "budget": 32,
                "quantiles": 19,
                "targets": list(FORMS),
            },
            "validation": {
                "inner": [8040, 8041, 8042],
                "outer": [*range(612071, 612091), *range(732401, 732421)],
                "outer_folds": 5,
                "groups": 98,
                "raw_rows": 110,
                "external_test": False,
            },
            "models": versions,
            "metrics": {
                k: frame(k).query('method=="poa_diverse"').to_dict(orient="records")
                for k in files
            },
            "checks": config(OUT / "verified.json"),
            "resampling": config(SCORES / "resample.json"),
        },
    )


def main():
    frozen()
    selection()
    d = Manuscript()
    d.doc.core_properties.title = "X50 改进 POA 典型值与区间预测"
    d.doc.sections[0].footer.paragraphs[0].runs[
        0
    ].text = "X50    /    方案二　改进 POA 批量融合　·　V5"
    d.parts = [
        "# 爆破块度 X50 的改进 POA 实验存档\n",
        f"[可编辑 Word](results/{NAME}.docx) · [PDF](results/{NAME}.pdf) · [Excel 复核表](results/{BOOK}.xlsx) · [方法与复现](README.md)\n",
    ]
    point_page(d)
    interval_page(d)
    (ROOT / "实验存档.md").write_text("\n".join(d.parts), encoding="utf-8")
    doc = OUT / (NAME + ".docx")
    d.doc.save(doc)
    with tempfile.TemporaryDirectory(prefix="x50-report-") as tmp:
        path = Path(tmp)
        subprocess.run(
            [
                "libreoffice",
                "-env:UserInstallation=" + (path / "profile").as_uri(),
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(path),
                str(doc),
            ],
            check=True,
            timeout=240,
        )
        shutil.copyfile(path / (NAME + ".pdf"), OUT / (NAME + ".pdf"))


if __name__ == "__main__":
    main()
