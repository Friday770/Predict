"""Excel review sheets. All displayed scores are numbers, with a separate formula check."""

import numpy as np
import pandas as pd
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name

from poa_typical.base import data

from .display import (
    ABLATIONS,
    AUX,
    BOOK,
    DIST,
    FORMS,
    MATCH,
    MODELS,
    NAMES,
    OPT,
    OTHERS,
    POINTS,
    SCOPES,
    STANDALONE,
    f,
    interval,
    pc,
    point,
    read,
)
from .document import pairing, row, wins
from .score_interval import SCORES

TEAL = "#00796C"
NAVY = "#15334A"
SHADE = "#E1F3EF"
TEXT = "#344F61"
FONT = "Noto Sans CJK SC"
NUMBER_FORMATS = {
    "num": "0.00000",
    "r2": "0.0000",
    "d6": "0.000000",
    "pct": "0.00%",
    "int": "0",
    "mm": "+0.000;-0.000;0.000",
    "fine": "0.000",
    "code": "General",
    "txt": "General",
    "sci": "0.00E+00",
}
PARTS = {"train": "固定训练", "test": "留出评分"}
UNITS = {"group": "工况", "source": "编号前缀", "e_gpa": "弹性模量 E"}
PREDICTIONS = (
    POINTS
    + STANDALONE
    + ["project_" + m for m in MATCH]
    + [
        "no_batch",
        "no_tree",
        "no_local",
        "flex",
        "guarded",
        "equal",
        "joint_v2_material_raw",
        "stack",
    ]
)


def ref(scope, role):
    if scope == "fixed":
        return "固定训练" if role == "train" else "固定测试"
    return SCOPES[scope]


def trio(a):
    return [a.rmse, a.mae, a.r2]


def trio_titles(name):
    return [name + " RMSE", name + " MAE", name + " R²"]


def itr(a):
    return [a.picp80, a.mpiw80, a.wis]


def spec(names, styles, widths=None):
    if isinstance(styles, str):
        styles = styles.split()
    default = {
        "txt": 23,
        "num": 14,
        "r2": 12,
        "pct": 13,
        "int": 10,
        "d6": 15,
        "mm": 15,
        "code": 18,
        "fine": 13,
        "sci": 15,
    }
    if widths is None:
        widths = [default[c] for c in styles]
    return list(zip(names, styles, widths, strict=True))


class Sheets:
    def __init__(self, path):
        self.b = xlsxwriter.Workbook(
            path,
            {
                "strings_to_urls": False,
                "strings_to_formulas": False,
                "nan_inf_to_errors": False,
            },
        )
        self.b.set_properties(
            {"title": "爆破块度 X50 对比实验复核表", "author": "X50 研究项目"}
        )
        self.home = self.b.add_worksheet("目录")
        self.sheets = []
        self.formats = {}
        self.title = self.style(
            bold=True, bg_color=NAVY, font_color="#FFFFFF", font_size=14, indent=1
        )
        self.desc = self.style(
            bg_color="#E8F1F7", font_color=TEXT, font_size=10, indent=1, text_wrap=True
        )
        self.link = self.style(
            bold=True, font_color=TEAL, bg_color="#ECF8F6", underline=True, indent=1
        )
        self.nav = self.style(
            bold=True,
            font_color="#FFFFFF",
            bg_color=TEAL,
            align="center",
            underline=True,
        )
        self.header = self.style(
            font_color="#FFFFFF",
            bg_color=TEAL,
            bold=True,
            text_wrap=True,
            align="center",
        )
        self.note = self.style(
            font_color=TEXT, bg_color="#F4F8FA", indent=1, text_wrap=True
        )
        self.value = self.style(bold=True, font_color=TEAL, bg_color=SHADE, indent=1)

    def style(self, **kwargs):
        return self.b.add_format(
            {
                "font_name": FONT,
                "font_size": 10,
                "valign": "vcenter",
                "font_color": NAVY,
                **kwargs,
            }
        )

    def fmt(self, kind, color):
        key = (kind, color)
        if key not in self.formats:
            left = kind in ("txt", "code")
            self.formats[key] = self.style(
                align="left" if left else "right",
                indent=1,
                font_color=TEAL if color == 2 else NAVY,
                bold=color == 2,
                bg_color=("#FFFFFF", "#F2F6F9", SHADE)[color],
                num_format=NUMBER_FORMATS[kind],
            )
        return self.formats[key]

    def base(self, w):
        w.hide_gridlines(2)
        w.set_zoom(88)
        w.set_paper(9)
        w.set_landscape()
        w.fit_to_pages(1, 0)
        w.set_margins(0.25, 0.25, 0.52, 0.42)
        w.set_footer("&LX50   /   工况对比&R&P / &N")
        w.set_default_row(18)

    def sheet(
        self,
        name,
        title,
        info,
        cols,
        rows,
        nfreeze=1,
        hot=None,
        tab=TEAL,
        filter_rows=True,
    ):
        assert len(cols) > 2 and len(rows) > 0, name
        w = self.b.add_worksheet(name)
        self.sheets.append((name, title, info, len(rows)))
        self.base(w)
        w.set_tab_color(tab)
        w.freeze_panes(3, nfreeze)
        w.repeat_rows(0, 2)
        w.set_row(0, 30)
        w.set_row(1, 36)
        w.set_row(2, 35)
        w.write_url(0, 0, "internal:'目录'!A1", self.nav, "回目录")
        # Limit the title and description width so the text stays in view on wide data sheets.
        nr = min(len(cols) - 1, 9)
        w.merge_range(0, 1, 0, nr, title, self.title)
        w.merge_range(1, 0, 1, nr, info, self.desc)
        for j, (head, kind, width) in enumerate(cols):
            w.set_column(j, j, width)
            w.write(2, j, head, self.header)
        for i, line in enumerate(rows):
            assert len(line) == len(cols), (name, i, len(line), len(cols))
            color = 2 if hot and hot(line) else i % 2
            for j, (val, (_, kind, width)) in enumerate(zip(line, cols, strict=True)):
                fm = self.fmt(kind, color)
                if isinstance(val, tuple):
                    formula, cached = val
                    assert np.isfinite(cached)
                    w.write_formula(3 + i, j, formula, fm, float(cached))
                elif val is None or pd.isna(val):
                    w.write_blank(3 + i, j, None, fm)
                elif kind in ("txt", "code"):
                    w.write_string(3 + i, j, str(val), fm)
                else:
                    assert np.isfinite(val), (name, i, j, val)
                    w.write_number(3 + i, j, float(val), fm)
        if filter_rows:
            w.autofilter(2, 0, 2 + len(rows), len(cols) - 1)
        return w

    def finish(self):
        w = self.home
        self.base(w)
        w.set_tab_color(NAVY)
        w.freeze_panes(7, 1)
        for i, width in enumerate((27, 41, 12, 78)):
            w.set_column(i, i, width)
        w.set_row(0, 36)
        w.merge_range("A1:D1", "X50 爆破块度    /    第四轮模型对比与复核", self.title)
        a, b = point("batch"), point("poa")
        q = interval("batch")
        headlines = [
            f"典型值折外　第四轮 RMSE {f(a.rmse)} m，MAE {f(a.mae)} m，R² {f(a.r2, 4)}。论文 POA-XGBoost 的 RMSE 为 {f(b.rmse)} m，相对降幅 {pc(1 - a.rmse / b.rmse)}。",
            f"标称 80%　典型值覆盖率 {pc(q.picp80)}，平均宽度 {f(q.mpiw80)} m，WIS {f(q.wis)} m。改按单次实测计分，点预测 R² 为 {f(point('batch', target='event').r2, 4)}。",
            "110 次实测按七输入完全相同归为 98 个工况。原 20 次和新增 20 次分组五折分别得 1,960 条折外记录，首三次已包含在原 20 次中。",
            "固定划分为 78 组训练、20 组测试。重复划分沿用相同历史工况。典型值按各自子集独立计算。覆盖率越接近标称值越好，WIS、CRPS 和 Brier 越小越好。",
            "点击第一列打开工作表。主模型用绿色突出。除单独标注，粒径、误差、宽度及分布得分单位为 m。完整数值保留在单元格中。原始逐折轨迹和分位数见同目录 scores。",
        ]
        for k, s in enumerate(headlines, 1):
            w.set_row(k, 24)
            w.merge_range(k, 0, k, 3, s, self.value if k <= 2 else self.note)
        w.set_row(6, 24)
        for j, name in enumerate(("工作表", "内容", "数据行", "读表说明")):
            w.write(6, j, name, self.header)
        for i, (name, title, note, count) in enumerate(self.sheets, 7):
            w.set_row(i, 43)
            w.write_url(i, 0, "internal:'" + name + "'!A1", self.link, name)
            w.write(i, 1, title, self.note)
            w.write(i, 2, count, self.fmt("int", i % 2))
            w.write(i, 3, note, self.note)
        w.repeat_rows(0, 6)
        self.b.close()


def models(s):
    pn = POINTS + STANDALONE
    rows = []
    for m in pn:
        rows.append(
            [
                MODELS[m],
                *trio(point(m, "fixed", role="train")),
                *trio(point(m, "fixed")),
                *trio(point(m)),
                *trio(point(m, target="event")),
            ]
        )
    headers = [
        "模型",
        *[
            title
            for k in ["固定训练", "固定测试", "40 次折外", "单次实测"]
            for title in trio_titles(k)
        ],
    ]
    highlight = lambda x: x[0] == MODELS["batch"]
    s.sheet(
        "表3点预测",
        "表 3　固定划分和 40 次五折",
        "前三组数值均对照方案二典型值，最后三列对照 4,400 条单次实测。末尾三个变体分别重新寻优。除默认 XGBoost 外，每折 240 个不同组合。",
        spec(headers, ["txt"] + ["num", "num", "r2"] * 4, [25] + [16, 15, 14] * 4),
        rows,
        hot=highlight,
    )
    rows = []
    for m in pn:
        rows.append(
            [
                MODELS[m],
                *trio(point(m, "cv20")),
                *trio(point(m, "fresh20")),
                *trio(point(m)),
                wins(m) if m != "batch" else None,
            ]
        )
    s.sheet(
        "两套五折",
        "两套 20 次分组五折的复核",
        "每次五折均让 98 个工况留出一遍。最后一列统计批量版典型值 RMSE 低于本行对照的完整重复次数。",
        spec(
            [
                "模型",
                *trio_titles("原 20 次"),
                *trio_titles("新增 20 次"),
                *trio_titles("合并"),
                "批量版胜出次数",
            ],
            ["txt"] + ["num", "num", "r2"] * 3 + ["int"],
            [25] + [16, 15, 14] * 3 + [17],
        ),
        rows,
        hot=highlight,
    )
    rows = []
    for m in MATCH + STANDALONE:
        a = point(m)
        b = point("project_" + m)
        rows.append([MODELS[m], *trio(a), *trio(b), 1000 * (b.rmse - a.rmse)])
    s.sheet(
        "同批信息",
        "单行模型施加相同的批内变换",
        "保持各基准已选参数，变换只读取同批输入和预测。变化为同批 RMSE 减原 RMSE。表内均为 40 次五折典型值结果。",
        spec(
            ["模型", *trio_titles("逐行"), *trio_titles("同批"), "变化 (mm)"],
            "txt num num r2 num num r2 mm",
            [25, 15, 15, 13, 15, 15, 13, 16],
        ),
        rows,
    )
    for name, title, desc, names in [
        (
            "点预测消融",
            "第四轮点预测逐项关闭",
            "沿用完整模型获选超参数。无同 E 支持时仍保留树回退。差值为本行减批量版。",
            ABLATIONS + ["same_tree_batch", "tree_single"],
        ),
        (
            "强对照",
            "不同目标和强对照的比较",
            "同一预测分别对照典型值、未经平滑工况均值和单次实测。后两者的误差反映原始数据的离散程度。",
            ["batch", "poa", "no_batch", "mono", "typical_e", "mean_e", *OTHERS],
        ),
    ]:
        rows = []
        for m in names:
            rows.append(
                [
                    MODELS[m],
                    *trio(point(m)),
                    *trio(point(m, target="mean")),
                    *trio(point(m, target="event")),
                    1000 * (point(m).rmse - point("batch").rmse),
                ]
            )
        s.sheet(
            name,
            title,
            desc,
            spec(
                [
                    "方法",
                    *trio_titles("典型"),
                    *trio_titles("均值"),
                    *trio_titles("实测"),
                    "典型 RMSE 差值 (mm)",
                ],
                ["txt"] + ["num", "num", "r2"] * 3 + ["mm"],
                [29] + [15, 14, 13] * 3 + [19],
            ),
            rows,
            hot=highlight,
        )


def distributions(s):
    levels = [80, 85, 90, 95]
    rows = []
    for target in ["typical", "event"]:
        a = interval("batch", target=target)
        b = row(read("interval_inner"), target=target, method="batch")
        c = interval("batch", "fixed", target)
        for n in levels:
            k = "picp" + str(n)
            w = "mpiw" + str(n)
            rows.append(
                [
                    FORMS[target],
                    n / 100,
                    a.N,
                    a["hits" + str(n)],
                    a[k],
                    a[w],
                    b.N,
                    b[k],
                    b[w],
                    c.N,
                    c[k],
                    c[w],
                ]
            )
    s.sheet(
        "表4覆盖率",
        "表 4　四档覆盖率和平均区间宽度",
        "内层为固定训练集三次五折的选参记录。折外为 40 次分组五折。固定测试只有 20 个工况及 21 条实测。覆盖率需与标称值比较。",
        spec(
            [
                "评分目标",
                "标称",
                "折外条目",
                "折外命中",
                "折外覆盖",
                "折外宽度",
                "内层条目",
                "内层覆盖",
                "内层宽度",
                "测试条目",
                "测试覆盖",
                "测试宽度",
            ],
            "txt pct int int pct num int pct num int pct num",
        ),
        rows,
        hot=lambda x: x[1] == 0.8,
    )
    rows = []
    for scope in ("all40", "cv20", "fresh20", "cv3", "inner", "fixed"):
        for t in ("typical", "event"):
            for m in DIST:
                a = (
                    row(read("interval_inner"), target=t, method=m)
                    if scope == "inner"
                    else interval(m, scope, t)
                )
                rows.append(
                    [
                        "固定训练内层" if scope == "inner" else ref(scope, "test"),
                        FORMS[t],
                        NAMES[m],
                        a.N,
                        *itr(a),
                        a.crps,
                        a.brier,
                        a.picp85,
                        a.picp90,
                        a.picp95,
                    ]
                )
    s.sheet(
        "表5区间对比",
        "表 5　直接与残差分位数方法",
        "覆盖、宽度指 80% 区间，WIS 同时评价中位数和四档区间。直接法有固定 κ = 1 和在相同 32 个候选中重选 κ 的两个版本。Brier 对应 0.20 m 阈值。",
        spec(
            [
                "范围",
                "目标",
                "方法",
                "条目",
                "80% 覆盖",
                "80% 宽度",
                "WIS",
                "CRPS",
                "Brier",
                "85% 覆盖",
                "90% 覆盖",
                "95% 覆盖",
            ],
            "txt txt txt int pct num num num num pct pct pct",
            [18, 16, 29, 11, 15, 15, 14, 14, 14, 14, 14, 14],
        ),
        rows,
        nfreeze=3,
        hot=lambda x: x[2] == NAMES["batch"],
    )
    rows = []
    cfg = read("interval_parameters")
    cfg = cfg[(cfg.task != "fixed") & (cfg.method == "batch")]
    for target in ("typical", "event"):
        for m in AUX:
            a = interval(m, target=target)
            if m == "batch":
                count = 200
                delta = [0.0, None, None]
            else:
                key, v = {
                    "no_scale": ("beta", 0),
                    "no_shrink": ("omega", 0),
                    "no_augmentation": ("jitter", 0),
                    "no_correction": ("kappa", 1),
                }[m]
                count = cfg.loc[cfg.target == target, key].ne(v).sum()
                delta = [1000 * k for k in pairing("interval", m, "wis", target)]
            rows.append(
                [
                    FORMS[target],
                    NAMES[m],
                    count,
                    *itr(a),
                    a.crps,
                    *delta,
                    wins(m, "wis", target) if m != "batch" else None,
                ]
            )
    s.sheet(
        "表6区间消融",
        "表 6　第四轮的四项区间消融",
        "完整模型启用相应环节的折数最多为 200。差值为消融减完整的 WIS，单位 mm。范围按编号前缀成组重采样 50,000 次。末列为 40 次中批量版 WIS 较低的次数。",
        spec(
            [
                "目标",
                "处理",
                "启用折数",
                "80% 覆盖",
                "80% 宽度",
                "WIS",
                "CRPS",
                "差值 (mm)",
                "2.5% (mm)",
                "97.5% (mm)",
                "批量版胜出",
            ],
            "txt txt int pct num num num mm mm mm int",
            [17, 23, 13, 15, 15, 14, 14, 15, 15, 15, 14],
        ),
        rows,
        nfreeze=2,
        hot=lambda x: x[1] == NAMES["batch"],
    )


def search(s):
    z = read("optimizer_metrics")
    z = z.sort_values(
        ["scope", "target", "model", "budget", "method"],
        ascending=[True, False, True, False, True],
    )
    rows = [
        [
            SCOPES[v.scope],
            FORMS[v.target],
            MODELS[v.model],
            OPT[v.method],
            v.budget,
            v.searches,
            v.seeds,
            v.N,
            *trio(v),
            v.sd_rmse * 1000,
            v.optimal_rate,
            v.gap_mm,
            v.within_half,
            v.inner_rmse,
        ]
        for v in z.itertuples()
    ]
    s.sheet(
        "优化器对比",
        "相同起点、相同预算的七种优化算法",
        "三次五折的 15 折各用 12 个种子，每次独立搜索。每个种子先合并折外预测，再平均指标。网格仅用于参照。最优率和差距以训练集内层 RMSE 计算。",
        spec(
            [
                "范围",
                "目标",
                "模型",
                "优化器",
                "预算",
                "搜索数",
                "种子数",
                "每种子条目",
                "RMSE",
                "MAE",
                "R²",
                "RMSE 标准差 (mm)",
                "最优率",
                "内层差距 (mm)",
                "距最优≤0.5 mm",
                "内层 RMSE",
            ],
            "txt txt txt txt int int int int d6 d6 r2 fine pct fine pct d6",
            [16, 15, 18, 17, 10, 11, 11, 14, 15, 15, 12, 17, 13, 17, 17, 16],
        ),
        rows,
        nfreeze=4,
        hot=lambda x: x[4] == 240 and x[3] == "POA",
    )
    seeds = read("optimizer_seed_metrics")
    rows = [
        [
            SCOPES[v.scope],
            FORMS[v.target],
            MODELS[v.model],
            OPT[v.method],
            v.seed,
            v.budget,
            v.N,
            *trio(v),
        ]
        for v in seeds.itertuples()
        if v.budget == 240
    ]
    s.sheet(
        "寻优种子",
        "240 次评价时各个随机种子的精度",
        "记录种子 20260 至 20271。固定留出和三次分组五折分开，所有种子均保留。完整种子、预算及逐折获选参数见 optimizer_winners.csv。",
        spec(
            [
                "范围",
                "目标",
                "模型",
                "算法",
                "种子",
                "预算",
                "条目",
                "RMSE",
                "MAE",
                "R²",
            ],
            "txt txt txt txt int int int d6 d6 r2",
            [16, 15, 19, 17, 13, 11, 11, 15, 15, 13],
        ),
        rows,
        nfreeze=3,
        hot=lambda x: x[3] == "POA" and x[4] == 20260,
    )


def complete_tables(s):
    point_metrics = read("point_metrics")
    rows = [
        [
            ref(v.scope, v.role),
            FORMS[v.target],
            MODELS[v.method],
            v.N,
            *trio(v),
            v.bias,
            v.within20,
            v.within_5cm,
            v.worst,
            v.method,
        ]
        for v in point_metrics.itertuples()
    ]
    s.sheet(
        "点指标全表",
        "所有目标、划分及点预测模型",
        "误差和偏差均以 m 计，偏差为预测减参考值。单次实测按原始观测逐条计权，工况均值和典型值按工况等权。模型代码可与原始 CSV 对照。",
        spec(
            [
                "范围",
                "目标",
                "模型",
                "条目",
                "RMSE",
                "MAE",
                "R²",
                "平均偏差",
                "±20% 内",
                "±5 cm 内",
                "最大绝对误差",
                "模型代码",
            ],
            "txt txt txt int d6 d6 r2 d6 pct pct num code",
            [18, 18, 34, 11, 15, 15, 12, 15, 15, 15, 17, 32],
        ),
        rows,
        3,
        hot=lambda x: x[-1] == "batch",
        tab="#426581",
    )
    rows = []
    for v in read("interval_metrics").itertuples():
        rows.append(
            [
                ref(v.scope, v.role),
                FORMS[v.target],
                NAMES[v.method],
                v.N,
                v.wis,
                v.crps,
                v.brier,
                *[
                    getattr(v, k + str(n))
                    for n in (80, 85, 90, 95)
                    for k in ("hits", "picp", "mpiw")
                ],
                v.method,
            ]
        )
    s.sheet(
        "区间指标全表",
        "四档区间指标及消融",
        "命中指参考值位于闭区间内。覆盖率为命中除以对应条目，宽度为上界减下界的均值。模型选择依据训练集内层 WIS。",
        spec(
            [
                "范围",
                "目标",
                "方法",
                "条目",
                "WIS",
                "CRPS",
                "Brier",
                *[
                    str(n) + "% " + k
                    for n in (80, 85, 90, 95)
                    for k in ("命中", "覆盖", "宽度")
                ],
                "方法代码",
            ],
            ["txt", "txt", "txt", "int", "d6", "d6", "d6"]
            + ["int", "pct", "num"] * 4
            + ["code"],
            [18, 16, 29, 11, 15, 15, 15] + [13, 14, 14] * 4 + [22],
        ),
        rows,
        3,
        hot=lambda x: x[2] == NAMES["batch"],
        tab="#426581",
    )
    rows = []
    for category, names in (("point", MODELS), ("interval", NAMES)):
        df = read(category + "_paired")
        df = df.loc[df.scope == "all40"]
        for x in df.itertuples():
            units = (
                "m"
                if x.metric in ("rmse", "mae", "wis", "crps", "mpiw80")
                else "比例"
                if x.metric in ("picp80", "absolute_calibration_error80")
                else "无量纲"
            )
            rows.append(
                [
                    "点预测" if category == "point" else "区间",
                    FORMS[x.target],
                    UNITS[x.unit],
                    x.clusters,
                    names[x.method],
                    names[x.control],
                    x.metric,
                    units,
                    x.delta,
                    x.p025,
                    x.median,
                    x.p975,
                    x.draws,
                ]
            )
    s.sheet(
        "配对重采样",
        "合并 40 次五折的成组配对差值",
        "本页保留 CSV 原方向，差值为左侧模型减右侧模型。图 1 和图 3 统一展示对照减批量版，点预测相应行符号相反。重采样保留同一单位下全部重复预测，不重新训练。",
        spec(
            [
                "类别",
                "目标",
                "抽样单位",
                "组数",
                "左侧模型",
                "右侧模型",
                "指标",
                "单位",
                "左减右",
                "2.5%",
                "中位数",
                "97.5%",
                "有效次数",
            ],
            "txt txt txt int txt txt code txt d6 d6 d6 d6 int",
            [15, 17, 19, 10, 32, 32, 34, 13, 15, 15, 15, 15, 14],
        ),
        rows,
        3,
        tab="#426581",
    )
    rows = []
    for v in read("wins").itertuples():
        if v.scope != "all40":
            continue
        label = MODELS if v.category == "point" else NAMES
        rows.append(
            [
                FORMS[v.target],
                label[v.control],
                v.metric,
                v.batch_lower,
                v.ties,
                v.control_lower,
                v.mean_gain * 1000,
                v.median_gain * 1000,
                v.min_gain * 1000,
                v.max_gain * 1000,
            ]
        )
    s.sheet(
        "胜出次数",
        "逐次分组五折的同折对比",
        "每次合并五折后比较本行指标，差值为对照减批量版，单位为 mm。一次完整五折视作一次比较。40 次划分相互关联。",
        spec(
            [
                "目标",
                "对照",
                "指标",
                "批量版较低",
                "持平",
                "对照较低",
                "平均差值",
                "中位差值",
                "最小差值",
                "最大差值",
            ],
            "txt txt code int int int mm mm mm mm",
            [18, 34, 14, 16, 12, 14, 15, 15, 15, 15],
        ),
        rows,
        2,
        tab="#426581",
    )
    repeats = read("point_repeats")
    repeats = repeats.loc[
        (repeats.scope == "all40")
        & repeats.method.isin(
            POINTS + ["joint_v2_material_raw", "equal", "guarded", "no_batch"]
        )
    ]
    rows = [
        [
            int(v.repeat) + 1,
            612071 + v.repeat if v.repeat < 20 else 732401 + v.repeat - 20,
            FORMS[v.target],
            MODELS[v.method],
            v.N,
            *trio(v),
        ]
        for v in repeats.itertuples()
    ]
    s.sheet(
        "逐次成绩",
        "点预测每次五折合并后的成绩",
        "第 1 至 20 次为原 20 次，第 21 至 40 次为新增 20 次。主表从全部预测合并重算 RMSE 与 R²，不能直接平均此表。",
        spec(
            ["次数", "外层种子", "目标", "模型", "条目", "RMSE", "MAE", "R²"],
            "int int txt txt int d6 d6 r2",
            [12, 17, 18, 25, 11, 16, 16, 15],
        ),
        rows,
        2,
        hot=lambda x: x[3] == MODELS["batch"],
        tab="#426581",
    )


def diagnostics(s):
    z = read("exceedance")
    rows = [
        [
            ref(a.scope, "test"),
            FORMS[a.target],
            NAMES[a.method],
            a.N,
            a.prob,
            a.frequency,
            a.brier,
            a.baseline,
            a.skill,
        ]
        for a in z.itertuples()
    ]
    s.sheet(
        "超限概率",
        "X50 严格大于 0.20 m",
        "训练集频率对照在每折重新计算。相对降幅 = 1 − 模型 Brier / 训练集频率 Brier。Brier 是超限概率与实际超限指示值之差的平方均值。",
        spec(
            [
                "范围",
                "目标",
                "方法",
                "条目",
                "预测概率",
                "超限频率",
                "Brier",
                "基线 Brier",
                "相对降幅",
            ],
            "txt txt txt int pct pct d6 d6 pct",
            [18, 16, 29, 11, 16, 16, 16, 16, 16],
        ),
        rows,
        2,
        hot=lambda x: x[2] == NAMES["batch"],
        tab="#375F78",
    )
    z = read("reliability")
    rows = [
        [
            FORMS[a.target],
            NAMES[a.method],
            a.lower,
            a.upper,
            a.N,
            a.prob,
            a.frequency,
            a.brier,
        ]
        for a in z.itertuples()
        if a.scope == "all40"
    ]
    s.sheet(
        "概率分档",
        "超限概率的分档校准",
        "合并 40 次五折，每 20 个百分点分一档，左闭右开，最后一档含 1。横轴使用档内平均预测概率。空档不显示。",
        spec(
            [
                "目标",
                "方法",
                "档位下限",
                "档位上限",
                "条目",
                "预测概率",
                "超限频率",
                "Brier",
            ],
            "txt txt pct pct int pct pct d6",
            [18, 30, 15, 15, 12, 17, 17, 16],
        ),
        rows,
        2,
        hot=lambda x: x[1] == NAMES["batch"],
        tab="#375F78",
    )
    labels = {
        "size_band": "按第四轮预测粒径",
        "members_E": "批内同 E 工况数",
        "support": "训练同 E 支持",
    }
    p = read("point_strata")
    q = read("interval_strata")
    rows = [
        [
            FORMS[a.target],
            labels[a.segment],
            a.part,
            MODELS[a.method],
            a.N,
            a.groups,
            a.mean_batch,
            a.mean_obs,
            a.rmse,
            a.mae,
            a.bias,
            a.mean_adjustment,
        ]
        for a in p.itertuples()
        if a.scope == "all40"
    ]
    s.sheet(
        "分段误差",
        "按粒径、同批信息和训练支持分段",
        "中间档为 0.20 m < 第四轮预测值 ≤ 0.45 m。批内同 E 数含当前工况。分段按当折输入或预测划分。同一工况可在不同轮次落入不同段。",
        spec(
            [
                "目标",
                "划分依据",
                "分组",
                "模型",
                "条目",
                "不同工况",
                "批量版均值",
                "参考均值",
                "RMSE",
                "MAE",
                "偏差",
                "典型值平均变动",
            ],
            "txt txt txt txt int int num num num num num num",
            [17, 24, 21, 26, 11, 14, 15, 15, 15, 15, 15, 19],
        ),
        rows,
        3,
        hot=lambda x: x[3] == MODELS["batch"],
        tab="#375F78",
    )
    rows = [
        [
            FORMS[a.target],
            labels[a.segment],
            a.part,
            NAMES[a.method],
            a.N,
            a.groups,
            *itr(a),
            a.picp85,
            a.picp90,
            a.picp95,
            a.crps,
            a.brier,
        ]
        for a in q.itertuples()
        if a.scope == "all40"
    ]
    s.sheet(
        "分段覆盖",
        "分段的覆盖率和分布得分",
        "各区间方法用同一批工况分档，分档依据与分段误差页一致。高覆盖可能由过宽的区间造成，需同时查看宽度和 WIS。",
        spec(
            [
                "目标",
                "划分依据",
                "分组",
                "方法",
                "条目",
                "不同工况",
                "80% 覆盖",
                "80% 宽度",
                "WIS",
                "85% 覆盖",
                "90% 覆盖",
                "95% 覆盖",
                "CRPS",
                "Brier",
            ],
            "txt txt txt txt int int pct num num pct pct pct num num",
            [17, 24, 21, 28, 11, 14] + [14] * 8,
        ),
        rows,
        3,
        hot=lambda x: x[3] == NAMES["batch"],
        tab="#375F78",
    )
    rows = [
        [
            MODELS[v.method],
            v.input,
            v.N,
            v.points,
            v.reversed,
            v.over5mm,
            v.max_reversal * 1000,
            v.flat,
        ]
        for v in read("ice_full").itertuples()
    ]
    s.sheet(
        "方向检查",
        "个体条件期望曲线的反向变化",
        "Pf 要求非增，Xb 要求非减。98 组全量拟合，改变单一输入，其他输入和批次成员固定。列出至少一次反向的曲线数、反向超过 5 mm 的曲线数及最大反向幅度。",
        spec(
            [
                "模型",
                "输入",
                "曲线数",
                "网格点数",
                "反向",
                "反向超 5 mm",
                "最大反向 (mm)",
                "完全平坦",
            ],
            "txt code int int int int fine int",
            [29, 15, 14, 15, 13, 19, 20, 15],
        ),
        rows,
        1,
        hot=lambda x: x[0] == MODELS["batch"],
        tab="#375F78",
    )
    rows = []
    for x in read("transfer").itertuples():
        lab = {"near": "近似成组", "elastic": "按 E 留出", "source": "按前缀留出"}[
            x.scope
        ]
        rows.append(
            [
                lab,
                FORMS[x.target],
                MODELS[x.method],
                x.N,
                *trio(x),
                x.within20,
                x.within_5cm,
            ]
        )
    s.sheet(
        "外推检查",
        "相近工况、编号前缀及弹性模量留出",
        "复用已有的压力测试。前缀只代表可能的来源，不能直接解释为矿山。按 E 留出意味着该折训练集中没有相同 E 水平。",
        spec(
            [
                "划分",
                "目标",
                "方法",
                "条目",
                "RMSE",
                "MAE",
                "R²",
                "±20% 内",
                "±5 cm 内",
            ],
            "txt txt txt int d6 d6 r2 pct pct",
            [19, 18, 26, 12, 16, 16, 16, 15, 15],
        ),
        rows,
        2,
        hot=lambda x: x[2] == MODELS["batch"],
        tab="#375F78",
    )
    a = read("rf_sensitivity")
    rows = [
        [
            ref(x.scope, "test"),
            x.N,
            x.label_max,
            x.changed,
            1000 * x.max_change,
            1000 * x.mean_change,
            x.original_rmse,
            x.alternative_rmse,
            x.original_r2,
            x.alternative_r2,
        ]
        for x in a.itertuples()
    ]
    s.sheet(
        "RF舍入敏感性",
        "固定已选参数，更换标签的等价计算顺序",
        "同一典型值公式改变浮点运算顺序，可能改变 CART 并列分裂。对照仅重新拟合获选参数，不重新寻优。变动条数按预测差大于 10⁻¹² m 统计。",
        spec(
            [
                "范围",
                "条目",
                "标签最大差 (m)",
                "变动条数",
                "最大变动 (mm)",
                "平均变动 (mm)",
                "原 RMSE",
                "复算 RMSE",
                "原 R²",
                "复算 R²",
            ],
            "txt int sci int fine fine d6 d6 r2 r2",
            [18, 11, 20, 15, 19, 18, 16, 16, 14, 14],
        ),
        rows,
        1,
        tab="#375F78",
    )


def observations(s):
    raw, grp, *_ = data()
    g = raw.merge(
        grp[["group", "n", "y", "minimum", "maximum", "split", "members"]],
        on="group",
        validate="many_to_one",
    )
    rows = [
        [
            v.sample_id,
            v.group,
            v.members,
            v.n,
            PARTS[v.split] if v.split == "train" else "固定测试",
            v.s_b,
            v.h_b,
            v.b_d,
            v.t_b,
            v.pf,
            v.x_b,
            v.e_gpa,
            v.x50_m,
            v.y,
            v.maximum - v.minimum,
        ]
        for v in g.itertuples()
    ]
    s.sheet(
        "原始110条",
        "实测、重复记录和工况均值",
        "完全相同的七项输入合为一个工况。8 组重复中有 7 组输出不同，所有观测均保留。工况编号沿用代码中的 0 至 97。",
        spec(
            [
                "记录编号",
                "工况",
                "同组成员",
                "次数",
                "划分",
                "S/B",
                "H/B",
                "B/D",
                "T/B",
                "Pf",
                "Xb",
                "E (GPa)",
                "实测 (m)",
                "均值 (m)",
                "极差 (m)",
            ],
            "code int code int txt fine fine fine fine fine fine fine num num num",
            [16, 11, 32, 10, 16] + [12] * 7 + [15] * 3,
        ),
        rows,
        2,
        hot=lambda x: x[3] > 1,
        tab="#855634",
    )
    z = read("influence")
    rows = [
        [
            v.group,
            v.members,
            v.source,
            v.e_gpa,
            v.y,
            v.adjustment,
            v.max_move,
            v.typical,
            v.estimate,
            v.rmse,
            v.poa_rmse,
            v.fraction,
        ]
        for v in z.itertuples()
        if v.scope == "all40"
    ]
    s.sheet(
        "工况误差",
        "典型值相对实测均值的变动及误差贡献",
        "逐工况汇总 40 次折外结果，按第四轮典型值误差平方和的占比降序。变动是每折典型值与原始工况均值之差的绝对值。没有据此剔除观测。",
        spec(
            [
                "工况",
                "原始编号",
                "前缀",
                "E (GPa)",
                "工况均值",
                "平均变动",
                "最大变动",
                "平均典型值",
                "平均预测",
                "批量 RMSE",
                "论文 RMSE",
                "平方误差占比",
            ],
            "int code code fine num num num num num num num pct",
            [12, 32, 12, 13] + [16] * 8,
        ),
        rows,
        2,
        tab="#855634",
    )
    z = read("reference_changes")
    rows = [
        [
            ref(a.scope, "test"),
            a.N,
            a.mean_change,
            a.median_change,
            a.p90_change,
            a.max_change,
            a.max_case,
            a.unchanged,
            a.above_3cm,
            a.above_10cm,
            a.unseen_e,
        ]
        for a in z.itertuples()
    ]
    s.sheet(
        "标签变化",
        "各折评分典型值相对实测工况均值的变动",
        "统计绝对差，单位为 m。平均、分位数和最大值均在该行所覆盖的折外预测条目上计算。最后一列指当折训练集中没有相同 E 的预测条目数。",
        spec(
            [
                "范围",
                "条目",
                "平均",
                "中位数",
                "90% 分位",
                "最大变动",
                "最大变动工况",
                "无变动",
                "大于 3 cm",
                "大于 10 cm",
                "未见 E",
            ],
            "txt int num num num num code int int int int",
            [18, 11, 15, 15, 15, 15, 28, 12, 13, 14, 13],
        ),
        rows,
        1,
        tab="#855634",
    )


def details(s):
    p = pd.read_csv(SCORES / "point_cases.csv.gz")
    base = p[p.task != "fixed"].sort_values(["task", "group"]).copy()
    assert len(base) == 3920 and base.role.eq("test").all()
    base["times"] = base.repeat + 1 + 20 * base.task.str.startswith("fresh_")
    base["fold1"] = base.fold + 1
    headers = [
        "次数",
        "折",
        "划分编号",
        "工况",
        "原始编号",
        "E (GPa)",
        "工况均值",
        "评分典型值",
    ]
    keys = ["times", "fold1", "task", "group", "members", "e_gpa", "y", "typical"]
    rows = base[keys + PREDICTIONS].values.tolist()
    cols = spec(
        headers + [MODELS[m] for m in PREDICTIONS],
        ["int", "int", "code", "int", "code", "fine", "num", "num"]
        + ["d6"] * len(PREDICTIONS),
        [12, 9, 18, 11, 32, 13, 15, 16]
        + [max(17, len(MODELS[m]) * 1.8 + 2) for m in PREDICTIONS],
    )
    s.sheet(
        "折外3920条",
        "各折留出的典型值与点预测",
        "40 次 × 98 个工况，每行一条折外预测。工况编号从 0 开始，次数和折从 1 开始。用于公式复算。原始均值、评分典型值和各模型预测均为 m。",
        cols,
        rows,
        4,
        tab="#855634",
    )
    fixed = p[p.task == "fixed"].copy()
    fixed["role"] = fixed.role.map({"train": "固定训练", "test": "固定测试"})
    rows = fixed[["role", *keys[3:], *PREDICTIONS]].values.tolist()
    s.sheet(
        "固定98条",
        "固定划分的拟合与预测",
        "训练 78 个工况、测试 20 个工况。原始工况均值和两侧独立计算的典型值均保留。全部预测以 m 计。",
        [("范围", "txt", 17), *cols[3:]],
        rows,
        3,
        hot=lambda x: x[0] == "固定测试",
        tab="#855634",
    )
    rows = []
    # Use formulas for an independent check; no rounded strings go into a calculation.
    for m in PREDICTIONS:
        label = xl_col_to_name(len(keys) + PREDICTIONS.index(m))
        src = f"'折外3920条'!{label}4:{label}3923"
        ref_y = "'折外3920条'!H4:H3923"
        v = point(m)
        num = len(rows) + 4
        rows.append(
            [
                MODELS[m],
                label,
                (f"=SQRT(SUMXMY2({src},{ref_y})/COUNT({ref_y}))", v.rmse),
                (f"=SUMPRODUCT(ABS({src}-{ref_y}))/COUNT({ref_y})", v.mae),
                (f"=1-SUMXMY2({src},{ref_y})/DEVSQ({ref_y})", v.r2),
                *trio(v),
                (f"=MAX(ABS(C{num}-F{num}),ABS(D{num}-G{num}),ABS(E{num}-H{num}))", 0),
            ]
        )
    s.sheet(
        "公式复算",
        "由 3,920 条折外预测直接复算三项指标",
        "公式读取“折外3920条”中的原始精度数值，与 CSV 汇总核对。R² = 1 − 残差平方和 / 离均差平方和。末列为三项最大绝对差。公式区域保持原始列和行位置。",
        spec(
            [
                "方法",
                "预测列",
                "公式 RMSE",
                "公式 MAE",
                "公式 R²",
                "CSV RMSE",
                "CSV MAE",
                "CSV R²",
                "最大差值",
            ],
            "txt code d6 d6 d6 d6 d6 d6 sci",
            [34, 12] + [16] * 7,
        ),
        rows,
        2,
        hot=lambda x: x[0] == MODELS["batch"],
        tab="#855634",
        filter_rows=False,
    )
    zz = pd.read_csv(SCORES / "interval_cases.csv.gz", keep_default_na=False)
    zz = zz[(zz.task != "fixed") & (zz.method == "batch")]
    q = pd.read_csv(SCORES / "interval_quantiles.csv.gz")
    q = q[(q.task != "fixed") & (q.method == "batch")]
    join = ["task", "target", "group"]
    z = zz.merge(q[join + ["q100", "q500", "q900"]], on=join, validate="many_to_one")
    z = z.merge(
        base[["task", "group", "times", "fold1", "batch"]],
        on=["task", "group"],
        validate="many_to_one",
    )
    assert len(z) == 8320
    np.testing.assert_array_equal(
        ((z.q100 <= z.ref) & (z.ref <= z.q900)).astype(int), z.hit80
    )
    z["target"] = z.target.map(FORMS)
    rows = z[
        [
            "target",
            "times",
            "fold1",
            "task",
            "group",
            "members",
            "sample_id",
            "ref",
            "batch",
            "q100",
            "q500",
            "q900",
            "hit80",
            "mpiw80",
            "wis",
            "crps",
            "prob",
            "brier",
        ]
    ].values.tolist()
    s.sheet(
        "批量版区间明细",
        "3,920 条典型值和 4,400 条单次实测",
        "两种目标的残差分布单独拟合。典型值每工况一条，单次实测按同一工况各条实测分别检查。点预测和分布中位数可不同。预测超限阈值为 0.20 m。",
        spec(
            [
                "目标",
                "次数",
                "折",
                "划分编号",
                "工况",
                "工况成员",
                "实测编号",
                "参考值",
                "点预测",
                "下界 P10",
                "中位 P50",
                "上界 P90",
                "命中",
                "宽度",
                "WIS",
                "CRPS",
                "超限概率",
                "Brier",
            ],
            "txt int int code int code code num num num num num int num num num pct num",
            [17, 10, 9, 17, 10, 32, 15, 15, 15, 15, 15, 15, 10, 15, 15, 15, 15, 15],
        ),
        rows,
        5,
        tab="#855634",
    )


def budgets(s):
    df = read("point_parameters")
    rows = [
        [
            v.task,
            MODELS[v.method],
            v.seed,
            v.budget,
            v.step,
            v.code,
            v.objective,
            v.params,
        ]
        for v in df.itertuples()
    ]
    s.sheet(
        "点模型选参",
        "每一折的 POA 获选配置",
        "内层目标为三次五折各自 RMSE 的平均值。默认 XGBoost 没有超参数搜索。参数列保存具体取值，完整内容可在编辑栏查看。",
        spec(
            [
                "划分编号",
                "模型",
                "种子",
                "预算",
                "获选步",
                "参数编号",
                "内层目标",
                "超参数",
            ],
            "code txt int int int int d6 code",
            [19, 26, 13, 11, 12, 14, 16, 108],
        ),
        rows,
        2,
        hot=lambda x: x[1] == MODELS["batch"],
        tab="#655785",
    )
    df = read("interval_parameters")
    rows = [
        [
            v.task,
            FORMS[v.target],
            NAMES[v.method],
            v.max_depth,
            v.iterations,
            v.learning_rate,
            v.minimum,
            v.lambda_l2,
            v.beta,
            v.jitter,
            v.omega,
            v.kappa,
        ]
        for v in df.itertuples()
    ]
    s.sheet(
        "区间选参",
        "每一折的分位数模型和尺度系数",
        "每次 TPE 探索 32 组不同结构参数，直接法附加校准在原始候选上重选，不重复计算搜索预算。列出 β、扰动、ω 和 κ 便于复核消融。",
        spec(
            [
                "划分编号",
                "目标",
                "方法",
                "深度",
                "轮数",
                "学习率",
                "最小样本",
                "L2",
                "β",
                "扰动",
                "ω",
                "κ",
            ],
            "code txt txt int int fine int fine fine fine fine fine",
            [19, 17, 29, 11, 11, 13, 14, 11, 11, 11, 11, 11],
        ),
        rows,
        3,
        hot=lambda x: x[2] == NAMES["batch"],
        tab="#655785",
    )


def build(path=BOOK):
    s = Sheets(path)
    for fn in (
        models,
        distributions,
        search,
        complete_tables,
        diagnostics,
        observations,
        details,
        budgets,
    ):
        fn(s)
    s.finish()
    print(
        "Saved", path, len(s.sheets) + 1, "sheets", sum(a[-1] for a in s.sheets), "rows"
    )


if __name__ == "__main__":
    build()
