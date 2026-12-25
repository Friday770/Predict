"""Release the audited score tables as a filterable, offline Excel workbook."""

import unicodedata
from functools import cache

import numpy as np
import pandas as pd
import xlsxwriter
from openpyxl import load_workbook

from comparison_v4.display import MODELS as PRIOR_NAMES

from .report import (
    AB,
    BOOK,
    INTERVAL_NAMES,
    POINT_NAMES,
    SCOPES,
    TARGETS,
    frame,
    metric,
    solver_table,
)
from .train import OUT
from .verify import SCORES, SELECTED

HEAD = {
    "method": "模型编号",
    "target": "评价目标",
    "role": "用途",
    "scope": "评价范围",
    "N": "条目数",
    "rmse": "RMSE (m)",
    "mae": "MAE (m)",
    "r2": "R²",
    "bias": "偏差 (m)",
    "worst": "最大绝对误差 (m)",
    "within20": "±20% 内",
    "within_5cm": "±5 cm 内",
    "wis": "WIS (m)",
    "crps": "CRPS (m)",
    "brier": "Brier",
    "prob": "平均超限概率",
    "repeat": "重复编号",
    "task": "划分编号",
    "group": "工况编号",
    "y": "工况均值 (m)",
    "members": "原记录编号",
    "n": "实测次数",
    "source": "编号前缀",
    "sample_id": "样本编号",
    "x50_m": "实测 X50 (m)",
    "typical": "典型值 (m)",
    "tree_train_m": "树训练值 (m)",
    "local_train_m": "局部训练值 (m)",
    "fixed_typical": "固定划分典型值 (m)",
    "fixed_prediction_m": "固定划分预测 (m)",
    "fit_full_m": "全量拟合 (m)",
    "observations": "原始实测 (m)",
    "status": "重复情况",
    "e_gpa": "E (GPa)",
    "objective": "内层 RMSE (m)",
    "step": "最优步次",
    "code": "参数编码",
    "winner": "最优轮次",
    "budget": "搜索预算",
    "seed": "随机种子",
    "trials": "试验数",
    "proposals": "提议数",
    "diverse_steps": "多样化步数",
    "optimal_rate": "网格最优命中率",
    "seeds": "种子数",
    "searches": "搜索次数",
    "gap_mm": "内层差距 (mm)",
    "control": "对照编号",
    "metric": "指标",
    "unit": "抽样单位",
    "draws": "有效抽样数",
    "delta": "选定减对照",
    "clusters": "簇数",
    "p025": "2.5% 分位",
    "p975": "97.5% 分位",
    "replayed": "已回放",
    "max_refit_error": "重拟合最大差",
    "typical_minus_observed_m": "典型值减实测 (m)",
    "typical_minus_mean_m": "典型值减均值 (m)",
    "fixed_role": "固定划分用途",
    "train": "训练数",
    "test": "留出数",
    "augmented": "含增强条目数",
    "method_label": "模型名称",
    "absolute_error": "绝对误差 (m)",
    SELECTED: "选定模型预测 (m)",
}
for level in [80, 85, 90, 95]:
    HEAD.update(
        {
            f"picp{level}": f"{level}% 覆盖率",
            f"hits{level}": f"{level}% 命中数",
            f"mpiw{level}": f"{level}% 宽度 (m)",
        }
    )
NAMES = {**PRIOR_NAMES, **POINT_NAMES, **AB}
SC = {k: v for k, r, v in SCOPES if k != "fixed"}
SC["fixed"] = "固定划分"
SC["cv3"] = "前三次五折"
STATUS = {"single": "单次", "repeat_same": "重复同值", "repeat_different": "重复异值"}
ROLES = {"train": "训练", "test": "留出"}


def width(s):
    return sum(2 if unicodedata.east_asian_width(c) in "FW" else 1 for c in str(s))


def label(m, kind):
    if kind == "interval":
        return INTERVAL_NAMES.get(m, m)
    if m.startswith("project_"):
        return NAMES.get(m[8:], m[8:]) + " 加批内变换"
    return NAMES.get(m, m)


def table(kind, view, only=False):
    d = frame(kind + "_" + view).copy()
    if only:
        d = d[d.method == SELECTED]
    d["method_label"] = d.method.map(lambda m: label(m, kind))
    keys = ["scope", "repeat", "task", "role", "target", "method_label", "method", "N"]
    cols = (
        ["rmse", "mae", "r2", "bias", "within20", "within_5cm", "worst"]
        if kind == "point"
        else [
            "wis",
            "crps",
            "brier",
            "prob",
            *[
                f"{name}{level}"
                for level in (80, 85, 90, 95)
                for name in ("picp", "mpiw", "hits")
            ],
        ]
    )
    return d[[k for k in keys + cols if k in d]]


def sheets():
    p = table("point", "metrics")
    q = table("interval", "metrics")
    yield (
        "选定模型",
        "原始实测与典型值分开评价，固定划分用于历史回放。",
        p[p.method == SELECTED],
    )
    yield "点预测对比", "同折对比含基准、强对照和消融，模型编号与 CSV 一致。", p
    yield "区间对比", "标称 80% 至 95% 的覆盖率和平均宽度，超限阈值 0.20 m。", q
    yield (
        "优化器对比",
        "历史前三次五折，批量融合，12 个种子，240 个不同候选。",
        solver_table()[
            [
                "method",
                "seeds",
                "searches",
                "budget",
                "N",
                "rmse",
                "mae",
                "r2",
                "optimal_rate",
                "sd_rmse",
                "gap_mm",
            ]
        ],
    )
    for kind, name in [("point", "点预测"), ("interval", "区间")]:
        yield (
            name + "逐次",
            "重复编号 0 至 19 为原 20 次，20 至 39 为新增 20 次。",
            table(kind, "repeats", True),
        )
        yield (
            name + "逐折",
            "固定划分列出训练和留出，其他行均为折外。",
            table(kind, "folds", True),
        )
        yield (
            name + "配对",
            "固定折外预测配对重采样，差值方向为选定模型减对照。",
            frame(kind + "_paired").drop(columns=["method", "scope"]),
        )
        yield (
            name + "参数",
            "固定、全量以及 200 个外折的获选参数。",
            frame(kind + "_parameters").drop(columns=["method"]),
        )
    z = pd.read_csv(SCORES / "point_cases.csv.gz")
    z["absolute_error"] = (z.typical - z[SELECTED]).abs()
    z = z[
        [
            "task",
            "role",
            "group",
            "members",
            "n",
            "e_gpa",
            "y",
            "typical",
            SELECTED,
            "absolute_error",
            "original_batch",
            "poa",
            "no_batch",
            "no_tree",
            "no_local",
        ]
    ]
    yield (
        "固定预测",
        "固定 78 个训练工况与 20 个历史留出工况分开预测。",
        z[z.task == "fixed"],
    )
    yield (
        "折外预测",
        "每次五折中每个工况留出一次，40 次共 3,920 条预测。",
        z[z.task != "fixed"],
    )
    yield (
        "重复工况",
        "共 8 组，7 组实测值有差异。全量工况表只用于查看处理过程。",
        frame("repeated_inputs"),
    )
    yield (
        "工况处理",
        "全量典型值与两个分支的训练值按列保存。固定留出组的训练值留空。",
        frame("conditions"),
    )
    yield (
        "逐条实测",
        "保留原始 110 条实测值和编号。全量训练值不用于外折验证。",
        frame("observations"),
    )
    yield (
        "同种子复核",
        "固定划分及前 15 个外折，与之前种子 20260 的搜索和预测逐项比对。",
        frame("historical_match"),
    )


def build():
    dest = OUT / (BOOK + ".xlsx")
    tabs = list(sheets())
    with xlsxwriter.Workbook(
        dest, {"strings_to_urls": False, "strings_to_formulas": False}
    ) as book:
        book.set_properties(
            {"title": "X50 改进 POA 实验复核", "author": "X50 实验项目"}
        )

        def style(**kw):
            return book.add_format(
                {
                    "font_name": "Microsoft YaHei",
                    "font_size": 10,
                    "valign": "vcenter",
                    "font_color": "#163347",
                    **kw,
                }
            )

        title = style(
            bold=True, bg_color="#15334A", font_color="#FFFFFF", font_size=14, indent=1
        )
        sub = style(bg_color="#EAF4F3", font_color="#006D66", indent=1)
        head = style(
            bold=True, bg_color="#24536A", font_color="#FFFFFF", align="center"
        )
        link = style(font_color="#006D66", underline=True, bold=True)

        @cache
        def fmt(i, code="General"):
            return style(
                num_format=code,
                bold=i == 2,
                bg_color=["#FFFFFF", "#F3F7FA", "#D8F2ED"][i],
                font_color="#00685E" if i == 2 else "#163347",
            )

        index = book.add_worksheet("存档索引")
        index.hide_gridlines(2)
        index.set_zoom(95)
        index.set_column(0, 0, 23)
        index.set_column(1, 5, 16)
        index.set_default_row(22)
        index.set_row(0, 37)
        index.merge_range(0, 0, 0, 5, "X50　/　改进 POA 批量融合模型　·　V5", title)
        index.merge_range(
            1,
            0,
            1,
            5,
            "110 条实测　|　98 个工况　|　40 次分组五折　|　每个训练集 240 组 POA 候选　|　种子 20260",
            sub,
        )
        index.write_row(
            3, 0, ["范围", "评价目标", "条目数", "RMSE (m)", "MAE (m)", "R²"], head
        )
        key = [
            ("fixed", "train", "typical", "固定训练"),
            ("fixed", "test", "typical", "固定留出"),
            ("all40", "test", "typical", "合并 40 次五折"),
            ("all40", "test", "event", "合并 40 次五折"),
        ]
        for i, (scope, role, target, desc) in enumerate(key, 4):
            r = metric(scope=scope, role=role, target=target)
            for j, val in enumerate([desc, TARGETS[target], r.N, r.rmse, r.mae, r.r2]):
                index.write(
                    i,
                    j,
                    val,
                    fmt(2 if i == 6 else i % 2, "0.000000" if j >= 3 else "General"),
                )
        index.merge_range(
            9,
            0,
            9,
            5,
            "固定留出用于历史回放。重复预测来自相同的工况，不能视为独立外部测试。",
            sub,
        )
        index.merge_range(
            10,
            0,
            10,
            5,
            "选定版本为 POA-diverse。与原版融合相比，典型值折外 RMSE 高约 0.022 mm。",
            sub,
        )
        index.merge_range(12, 0, 12, 5, "工作表导航　/　单击表名查看数据", head)
        for i, (name, desc, df) in enumerate(tabs, 13):
            index.write_url(i, 0, f"internal:'{name}'!A1", link, name)
            index.merge_range(i, 1, i, 5, desc, fmt(i % 2))
            ws = book.add_worksheet(name)
            ws.hide_gridlines(2)
            ws.set_default_row(18)
            ws.set_zoom(90)
            ws.set_row(0, 30)
            ws.set_row(1, 23)
            ws.set_row(2, 26)
            ws.set_tab_color("#00796C" if i <= 16 else "#37647D")
            ws.merge_range(0, 0, 0, 5, name + "　/　" + str(len(df)) + " 行", title)
            ws.write_url(1, 0, "internal:'存档索引'!A1", link, "返回索引")
            ws.merge_range(1, 1, 1, 6, desc, sub)
            ws.freeze_panes(3, 2)
            ws.autofilter(2, 0, len(df) + 2, len(df.columns) - 1)
            codes = []
            for j, k in enumerate(df.columns):
                h = HEAD.get(k, k)
                wid = max(16, 5 + width(h))
                code = "General"
                if k.startswith("picp") or k in (
                    "within20",
                    "within_5cm",
                    "optimal_rate",
                ):
                    code = "0.00%"
                elif pd.api.types.is_float_dtype(df[k]):
                    code = (
                        "0.00000000"
                        if k in ("delta", "p025", "median", "p975")
                        else "0.000000"
                    )
                elif not pd.api.types.is_numeric_dtype(df[k]):
                    wid = max(
                        wid,
                        min(72, max(width(a) for a in df[k].astype(str).unique()) + 4),
                    )
                ws.set_column(j, j, wid)
                ws.write(2, j, h, head)
                codes.append(code)
            mark = (
                df.method.eq(SELECTED).tolist()
                if "method" in df and df.method.nunique() > 1
                else [False] * len(df)
            )
            translations = {
                "role": ROLES,
                "target": TARGETS,
                "scope": SC,
                "fixed_role": ROLES,
                "status": STATUS,
            }
            for row, values in enumerate(df.itertuples(index=False, name=None)):
                color = 2 if mark[row] else row % 2
                for j, (field, val) in enumerate(zip(df.columns, values, strict=True)):
                    if pd.isna(val):
                        val = None
                    elif field in translations:
                        val = translations[field].get(val, val)
                    ws.write(row + 3, j, val, fmt(color, codes[j]))
            ws.set_landscape()
            ws.fit_to_pages(1, 0)
            ws.repeat_rows(0, 2)
        index.set_portrait()
        index.fit_to_pages(1, 1)
    wb = load_workbook(dest, read_only=True, data_only=True)
    assert wb.sheetnames == ["存档索引", *[s[0] for s in tabs]]
    for row, (scope, role, target, _) in enumerate(key, 5):
        r = metric(scope=scope, role=role, target=target)
        np.testing.assert_allclose(
            [wb.worksheets[0].cell(row, j).value for j in (3, 4, 5, 6)],
            [r.N, r.rmse, r.mae, r.r2],
            rtol=0,
            atol=1e-12,
        )
    for name, _, df in tabs:
        sheet = wb[name]
        assert sheet.max_row == 3 + len(df)
        assert sheet.max_column == len(df.columns)
    print(
        "Verified",
        len(wb.sheetnames),
        "sheets,",
        sum(len(t[2]) for t in tabs),
        "data rows.",
    )
    wb.close()


if __name__ == "__main__":
    build()
