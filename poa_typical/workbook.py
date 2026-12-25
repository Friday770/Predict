"""Readable workbook with auditable formulas and cached, independently computed values."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xlsxwriter
from openpyxl import load_workbook

from .display import (
    OUT,
    POINT,
    PRED,
    ROLE,
    SCHEME,
    STAGE,
    TARGET,
    VARIANT,
    interval,
    point,
    rd,
)
from .distribution import QCOLS
from .interval import ROOT
from .point import where

PATH = OUT / "X50论文方法实验复核.xlsx"
NAVY = "#163249"
TEAL = "#006E65"
BLUE = "#265686"
MUTED = "#486779"
ORANGE = "#AD491C"
LIGHT = "#E3F3F0"
SAND = "#FFF1DF"
FMT = {
    "f": "0.00000",
    "g": "0.0000",
    "p": "0.00%",
    "i": "0",
    "m": "0.000",
    "x": "0.000000",
    "t": "General",
    "v": "0.00",
}


def fmt(value):
    if isinstance(value, np.generic):
        value = value.item()
    return None if pd.isna(value) else value


def translated(a, stage=False):
    d = a.copy()
    m = {
        "method": STAGE if stage else POINT,
        "design": SCHEME,
        "target": TARGET,
        "role": ROLE,
        "variant": VARIANT,
    }
    for c, opts in m.items():
        if c in d:
            d[c] = d[c].replace(opts)
    return d


class Book:
    def __init__(self, path):
        self.w = xlsxwriter.Workbook(
            path, {"strings_to_urls": False, "strings_to_formulas": False}
        )
        self.w.set_properties(
            {"title": "爆破块度 X50｜方案二与论文方法", "author": "X50 实验项目"}
        )
        self.f = {}
        self.title = self.style(
            bg_color=NAVY, font_color="white", bold=True, font_size=15, indent=1
        )
        self.note = self.style(
            bg_color="#EEF4F8", font_color=MUTED, indent=1, text_wrap=True
        )
        self.head = self.style(
            bg_color=BLUE, font_color="white", bold=True, align="center", text_wrap=True
        )
        self.sec = self.style(bg_color=TEAL, font_color="white", bold=True, indent=1)
        self.link = self.style(
            bg_color=LIGHT, font_color=TEAL, align="center", underline=1, bold=True
        )
        self.alert = self.style(
            bg_color=SAND, font_color="#854018", indent=1, text_wrap=True
        )
        self.top = self.w.add_worksheet("实验总览")

    def style(self, **kw):
        return self.w.add_format(
            dict(
                {
                    "font_name": "Microsoft YaHei",
                    "font_size": 10,
                    "font_color": NAVY,
                    "valign": "vcenter",
                },
                **kw,
            )
        )

    def cell(self, k, j=0):
        if (k, j) not in self.f:
            self.f[k, j] = self.style(
                bg_color=["#FFFFFF", "#F1F6FA", LIGHT, SAND][j],
                font_color=[NAVY, NAVY, TEAL, ORANGE][j],
                bold=j >= 2,
                num_format=FMT[k],
                align="left" if k == "t" else "right",
                indent=1,
            )
        return self.f[k, j]

    def page(self, s, c, w, title, note, tab):
        s.hide_gridlines(2)
        s.set_landscape()
        s.set_paper(9)
        s.fit_to_pages(1, 0)
        s.set_margins(0.28, 0.28, 0.46, 0.45)
        s.set_footer("&L X50   /   方案二  ·  POA-XGBoost&R &P  /  &N")
        s.set_tab_color(tab)
        s.set_zoom(90)
        for j, v in enumerate(w):
            s.set_column(j, j, v)
        s.merge_range(0, 0, 0, c - 1, title, self.title)
        s.set_row(0, 36)
        s.merge_range(1, 0, 1, c - 1, note, self.note)
        s.set_row(1, 32)
        s.set_default_row(20)
        s.repeat_rows(0, 2)
        s.freeze_panes(3, 2)
        return s

    def table(
        self, name, title, note, d, cols, color=BLUE, formulas=None, highlight=None
    ):
        s = self.page(
            self.w.add_worksheet(name),
            len(cols),
            [v[2] for v in cols],
            title,
            note,
            color,
        )
        s.write_row(2, 0, [v[1] for v in cols], self.head)
        s.set_row(2, 33)
        s.autofilter(2, 0, 2 + len(d), len(cols) - 1)
        for row, rec in enumerate(
            d[[v[0] for v in cols]].itertuples(index=False, name=None), 3
        ):
            for j, (v, (_, _, _, kind)) in enumerate(zip(rec, cols)):
                v = fmt(v)
                paint = highlight(row - 3, j, v) if highlight else None
                style = self.cell(kind, (row - 3) % 2 if paint is None else paint)
                if formulas and j in formulas:
                    s.write_formula(
                        row, j, "=" + formulas[j].replace("@", str(row + 1)), style, v
                    )
                else:
                    s.write(row, j, v, style)
        return s

    def overview(self):
        s = self.page(
            self.top,
            9,
            [24, 19, 16, 12, 16, 16, 15, 15, 16],
            "X50    /    降离散典型值的两阶段预测",
            "110 条实测合并为 98 组。固定划分为 78 组训练、20 组留出。三次分组五折的 294 个折外预测来自同一批 98 组工况。",
            TEAL,
        )
        s.fit_to_pages(1, 1)
        s.freeze_panes(4, 2)

        def band(row, t, style=None, ht=24):
            s.set_row(row, ht)
            s.merge_range(row, 0, row, 8, t, style or self.sec)

        band(2, "01    点预测    /    评价目标均为对应批次独立处理的典型值")
        s.write_row(
            3,
            0,
            [
                "模型",
                "划分",
                "样本角色",
                "条目数",
                "RMSE (m)",
                "MAE (m)",
                "R²",
                "偏差 (m)",
                "±20% 内",
            ],
            self.head,
        )
        first = 4
        for k in ["poa", "mixed"]:
            for des, role, lo, hi in [
                ("fixed", "train", 4, 81),
                ("fixed", "test", 82, 101),
                ("cv", "test", 102, 395),
                ("five20", "test", 0, 0),
                ("balanced", "test", 0, 0),
            ]:
                a = point(k, des, role)
                tint = 2 if des == "cv" else first % 2
                row = [
                    POINT[k],
                    SCHEME[des],
                    "训练"
                    if role == "train"
                    else "留出测试"
                    if des == "fixed"
                    else "外层验证",
                    a.N,
                    a.rmse,
                    a.mae,
                    a.r2,
                    a.bias,
                    a.within20,
                ]
                formulas = {}
                if lo:

                    def rng(col, lo=lo, hi=hi):
                        return f"'典型值复算'!{col}{lo}:{col}{hi}"

                    err, ae, se = ("L", "M", "N") if k == "poa" else ("O", "P", "Q")
                    formulas = {
                        3: f"COUNT({rng('E')})",
                        4: f"SQRT(AVERAGE({rng(se)}))",
                        5: f"AVERAGE({rng(ae)})",
                        6: f"1-SUM({rng(se)})/DEVSQ({rng('E')})",
                        7: f"AVERAGE({rng(err)})",
                        8: f"AVERAGE({rng('R' if k == 'poa' else 'S')})",
                    }
                for j, (v, kind) in enumerate(zip(row, "tttiffgfp")):
                    if j in formulas:
                        s.write_formula(
                            first, j, "=" + formulas[j], self.cell(kind, tint), fmt(v)
                        )
                    else:
                        s.write(first, j, fmt(v), self.cell(kind, tint))
                first += 1
        band(
            14,
            "固定留出集此前已查看，且没有均值超过 0.70 m 的工况。混合标签为 70% 典型值和 30% 实测均值，属于扩展模型。",
            self.alert,
            29,
        )
        band(
            15,
            "02    区间与超限概率    /    主模型，三次分组五折，名义覆盖 80%，阈值 0.20 m",
        )
        s.write_row(
            16,
            0,
            [
                "校准目标",
                "评分目标",
                "条目数",
                "覆盖率",
                "平均宽度 (m)",
                "WIS (m)",
                "CRPS (m)",
                "Brier",
                "基准 Brier",
            ],
            self.head,
        )
        for i, (k, label) in enumerate(
            [("rq", "typical"), ("rq", "events"), ("actual", "events")], 17
        ):
            a = interval(k, label)
            row = [
                TARGET["typical" if k == "rq" else "events"],
                TARGET[label],
                a.N,
                a.picp80,
                a.mpiw80,
                a.wis,
                a.crps,
                a.brier,
                a.base,
            ]
            for j, (v, kind) in enumerate(zip(row, "ttipfffff")):
                f = self.cell(kind, 3 if i == 18 else 2)
                if j in (3, 4) and i != 18:
                    ref = "典型值复算" if i == 17 else "单次实测复算"
                    low, high = (102, 395) if i == 17 else (4, 333)
                    col = (
                        ("K" if i == 17 else "H")
                        if j == 3
                        else ("T" if i == 17 else "I")
                    )
                    s.write_formula(
                        i, j, f"=AVERAGE('{ref}'!{col}{low}:{col}{high})", f, fmt(v)
                    )
                else:
                    s.write(i, j, fmt(v), f)
        band(
            20,
            "橙色行把典型值区间直接用于实测，展示目标错配的后果。实际单次波动请读最后一行的单次实测区间。",
            self.alert,
            26,
        )
        band(21, "03    工作表导航    /    点击名称跳转")
        for i, row in enumerate(
            [
                ["典型值复算", "单次实测复算", "点预测对照"],
                ["工况处理", "输入记录", "区间覆盖"],
                ["POA轨迹", "TPE轨迹", "单调检查"],
                ["分组重采样", "分层重划分", "结果说明"],
            ],
            22,
        ):
            s.set_row(i, 25)
            for j, key in enumerate(row):
                s.merge_range(i, j * 3, i, j * 3 + 2, "", self.link)
                s.write_url(i, j * 3, f"internal:'{key}'!A1", self.link, key)
        band(
            26,
            "复算页保留逐行误差和覆盖公式。主模型全量重训后未使用 Pf，单调非增允许曲线为常数。外推至未见 E 前需另做本地验证。",
            self.note,
            31,
        )
        s.print_area("A1:I27")
        s.activate()

    def verification(self):
        a = pd.read_csv(PRED / "point_all.csv.gz")
        b = pd.concat(
            [a[(a.task == "fixed") & (a.role == role)] for role in ["train", "test"]]
            + [a[(a.suite == "cv") & (a.role == "test")]],
            ignore_index=True,
        )
        f = pd.concat(
            [rd("interval_fixed"), pd.read_csv(PRED / "interval_cv.csv.gz")],
            ignore_index=True,
        )
        q = f[(f.method == "rq") & (f.target == "typical")]
        b = b.merge(
            q[["task", "group", "role", "q100", "q900", "hit80", "width80"]],
            on=["task", "group", "role"],
            validate="one_to_one",
        )
        assert (
            len(b) == 392
            and (b.role.iloc[:78] == "train").all()
            and (b.task.iloc[78:98] == "fixed").all()
        )
        b["split"] = np.repeat(["固定训练", "固定测试", "分组验证"], [78, 20, 294])
        for k in ["poa", "mixed"]:
            r = b[k] - b.typical
            b[k + "_err"] = r
            b[k + "_ae"] = abs(r)
            b[k + "_se"] = r**2
            b[k + "_ok"] = (abs(r) <= 0.2 * b.typical).astype(int)
        cols = [
            ("split", "集合", 15, "t"),
            ("members", "样本编号", 24, "t"),
            ("task", "折号", 14, "t"),
            ("y", "实测均值", 13, "f"),
            ("typical", "典型值", 13, "f"),
            ("poa", "主模型", 13, "f"),
            ("mixed", "混合模型", 13, "f"),
            ("v2", "上轮融合", 13, "f"),
            ("q100", "下界 80%", 13, "f"),
            ("q900", "上界 80%", 13, "f"),
            ("hit80", "是否覆盖", 12, "i"),
        ]
        for name, label in [("poa", "主"), ("mixed", "混合")]:
            cols.extend(
                [
                    (name + "_err", label + "误差", 14, "f"),
                    (name + "_ae", label + "绝对误差", 15, "f"),
                    (name + "_se", label + "误差平方", 15, "x"),
                ]
            )
        cols.extend(
            [
                ("poa_ok", "主 ±20%", 12, "i"),
                ("mixed_ok", "混合 ±20%", 14, "i"),
                ("width80", "区间宽度", 14, "f"),
            ]
        )
        self.table(
            "典型值复算",
            "工况级复算    /    固定训练、固定测试与三次分组五折",
            "典型值只由对应集合内部计算。F、G 分别是论文方法与混合标签模型。区间为主模型的典型值区间。误差取预测减参考值，命中计 1。单位 m，误差平方为 m²。",
            b,
            cols,
            TEAL,
            {
                10: "--AND(E@>=I@,E@<=J@)",
                11: "F@-E@",
                12: "ABS(L@)",
                13: "L@^2",
                14: "G@-E@",
                15: "ABS(O@)",
                16: "O@^2",
                17: "--(M@<=0.2*E@)",
                18: "--(P@<=0.2*E@)",
                19: "J@-I@",
            },
            lambda i, j, v: 3 if j == 10 and v == 0 else 2 if j in [4, 5] else None,
        )
        h = f[(f.suite == "cv") & (f.method == "actual") & (f.target == "events")]
        assert len(h) == 330
        self.table(
            "单次实测复算",
            "单次实测区间    /    110 条原记录，每条验证 3 次",
            "各工况的所有原始记录同折。点预测针对典型值，区间和概率按实际单次残差另行校准。θ = 0.20 m，两端点闭合。",
            h,
            [
                ("sample_id", "原始编号", 14, "t"),
                ("task", "折号", 14, "t"),
                ("group", "工况号", 12, "i"),
                ("ref", "实测 (m)", 13, "f"),
                ("mu", "点预测 (m)", 14, "f"),
                ("q100", "80% 下界", 14, "f"),
                ("q900", "80% 上界", 14, "f"),
                ("hit80", "是否覆盖", 12, "i"),
                ("width80", "宽度 (m)", 14, "f"),
                ("prob", "超限概率", 14, "p"),
                ("event", "是否超限", 14, "i"),
                ("brier", "Brier", 14, "f"),
                ("wis", "WIS", 14, "f"),
                ("crps", "CRPS", 14, "f"),
            ],
            TEAL,
            {7: "--AND(D@>=F@,D@<=G@)", 8: "G@-F@", 10: "--(D@>0.2)", 11: "(J@-K@)^2"},
            lambda i, j, v: 3 if j == 7 and v == 0 else None,
        )
        c = q[q.role == "test"]
        self.table(
            "分位数明细",
            "典型值区间    /    20 组留出与 294 条折外预测",
            "全部 19 个分位点已施加收缩、重新排序、尺度校正并截取非负值。Q10 和 Q90 构成 80% 区间。",
            c,
            [
                ("members", "样本编号", 24, "t"),
                ("task", "折号", 14, "t"),
                ("ref", "典型值", 13, "f"),
                ("mu", "点预测", 13, "f"),
            ]
            + [(key, "Q%g" % (int(key[1:]) / 10), 12, "f") for key in QCOLS]
            + [("prob", "超限概率", 14, "p"), ("wis", "WIS", 13, "f")],
            TEAL,
        )

    def inputs(self):
        cols = [
            ("s_b", "S/B", 10, "v"),
            ("h_b", "H/B", 10, "v"),
            ("b_d", "B/D", 10, "v"),
            ("t_b", "T/B", 10, "v"),
            ("pf", "Pf", 10, "v"),
            ("x_b", "Xb", 10, "v"),
            ("e_gpa", "E", 10, "v"),
        ]
        fields = [
            ("group", "工况号", 10, "i"),
            ("members", "成员编号", 25, "t"),
            ("n", "次数", 9, "i"),
            ("cluster", "簇号", 9, "i"),
            ("split", "固定划分", 12, "t"),
        ]
        a = pd.read_csv(OUT / "conditions.csv").replace(
            {"split": {"dev": "训练", "test": "测试"}}
        )
        self.table(
            "工况处理",
            "98 组工况    /    基于七项完全一致输入的合并与改动",
            "固定划分的两批标签分别生成。全量典型值只用于最终 98 组重训。橙色标记绝对改动超过 0.10 m 的位置。S/B、H/B、B/D、T/B、T/D 无量纲，Pf 为 kg/m³，E 为 GPa，Xb、X50 为 m。",
            a,
            fields
            + [
                ("observations", "原始实测", 31, "t"),
                ("y", "原始均值", 14, "f"),
                ("fixed_typical", "固定典型值", 14, "f"),
                ("fixed_delta_m", "固定改动", 14, "f"),
                ("full_typical", "全量典型值", 14, "f"),
                ("full_delta_m", "全量改动", 14, "f"),
                ("fixed_batch_E", "批内同 E 数", 14, "i"),
            ]
            + cols
            + [("t_d", "T/D", 14, "g"), ("near_component", "相近工况组", 15, "i")],
            BLUE,
            {8: "H@-G@", 10: "J@-G@", 19: "O@*P@"},
            lambda i, j, v: 3 if j in (8, 10) and abs(v) > 0.1 else None,
        )
        a = pd.read_csv(OUT / "observations.csv").replace(
            {"split": {"dev": "训练", "test": "测试"}}
        )
        self.table(
            "输入记录",
            "110 条原始输入    /    保留每次实测与工况映射",
            "编号不参与预测。重复参数所在的所有记录始终分在同一集合。",
            a,
            [("sample_id", "样本编号", 15, "t")]
            + fields
            + [("x50_m", "单次实测 (m)", 15, "f"), ("y", "组均值 (m)", 14, "f")]
            + cols,
        )
        a = pd.read_csv(PRED / "augmented_fixed_rq.csv")
        self.table(
            "训练增强",
            "固定训练集的分位数模型    /    78 组原样与 156 条副本",
            "副本号 0 为原样，1 和 2 的前五个机理输入各自扰动 ±2%，E 不变。三条权重合计 1。残差重新计算。",
            a,
            [
                ("group", "工况号", 12, "i"),
                ("copy", "副本号", 12, "i"),
                ("weight", "权重", 13, "f"),
            ]
            + [
                (key, lab, 13, "f")
                for key, lab in zip(
                    [
                        "s_b",
                        "h_b",
                        "t_d",
                        "pf",
                        "x_b",
                        "e_gpa",
                        "target",
                        "mu",
                        "residual",
                        "std_scale",
                        "z",
                    ],
                    [
                        "S/B",
                        "H/B",
                        "T/D",
                        "Pf",
                        "Xb",
                        "E",
                        "典型值",
                        "点预测",
                        "残差",
                        "尺度",
                        "标准化残差",
                    ],
                )
            ],
            BLUE,
            {11: "J@-K@", 13: "L@/M@"},
        )

    def comparisons(self):
        a = rd("point_metrics")
        k = [
            ("method", "方法", 25, "t"),
            ("design", "划分", 21, "t"),
            ("role", "角色", 16, "t"),
            ("target", "计分目标", 17, "t"),
        ]
        met = [
            ("N", "条目数", 11, "i"),
            ("rmse", "RMSE (m)", 15, "f"),
            ("mae", "MAE (m)", 15, "f"),
            ("r2", "R²", 11, "g"),
            ("mse", "MSE (m²)", 15, "x"),
            ("bias", "偏差 (m)", 14, "f"),
            ("within20", "±20% 内", 13, "p"),
            ("worst", "最大绝对误差", 18, "f"),
        ]
        self.table(
            "点预测对照",
            "全部点预测评分    /    固定留出、折外与训练结果",
            "固定划分中“测试或验证”为留出测试，交叉验证为外层验证。N 为计分条目数，重复验证不会增加独立样本。偏差为预测减参考值。",
            translated(a),
            k + met,
            highlight=lambda i, j, v: (
                2
                if a.method.iloc[i] == "poa"
                and a.target.iloc[i] == "typical"
                and a.role.iloc[i] == "test"
                else None
            ),
        )
        tab = rd("point_folds")
        self.table(
            "逐折成绩",
            "点预测验证折    /    主模型与混合标签模型",
            "工况级评分。某些留出批内部目标方差很小或为 0，R² 可出现极大负数或留空。主表采用合并逐条预测后计分。",
            translated(
                tab[(tab.method.isin(["poa", "mixed"])) & (tab.target == "typical")]
            ),
            k[:2] + [("task", "任务", 19, "t"), ("held", "留出组", 12, "t")] + met,
        )
        tab = rd("point_repeats")
        self.table(
            "各轮成绩",
            "外层每轮得分    /    按该轮所有验证工况合并计算",
            "前 3 次分组五折属于 20 次五折的前 3 轮，两组汇总有重叠。重复编号从 0 开始。",
            translated(tab),
            k + [("repeat", "轮次", 11, "i")] + met,
        )
        b = rd("interval_metrics")
        key = k + [("variant", "配置", 18, "t"), ("N", "条目数", 11, "i")]
        qmet = [
            (c + str(l), lab + str(l) + "%", 15, t)
            for l in [80, 85, 90, 95]
            for c, lab, t in [("picp", "PICP ", "p"), ("mpiw", "宽度 ", "f")]
        ]
        qmet += [
            ("wis", "WIS (m)", 14, "f"),
            ("crps", "CRPS (m)", 14, "f"),
            ("brier", "Brier", 13, "f"),
            ("base", "基准 Brier", 14, "f"),
            ("actual_freq", "实际超限率", 15, "p"),
            ("pred_prob", "预测超限率", 15, "p"),
        ]
        self.table(
            "区间覆盖",
            "区间质量与消融    /    覆盖、宽度、概率及综合评分",
            "宽度以 m 计。WIS、CRPS 和 Brier 均越低越好。按模型、计分目标与划分筛选。消融保留完整模型其余参数。",
            translated(b, True),
            key + qmet,
            TEAL,
            highlight=lambda i, j, v: (
                2
                if b.design.iloc[i] == "cv"
                and b.method.iloc[i] == "rq"
                and b.target.iloc[i] == "typical"
                and b.variant.iloc[i] == "complete"
                else None
            ),
        )
        a = rd("reliability")
        self.table(
            "概率分档",
            "设计限值 0.20 m    /    预测与实际超限频率",
            "预测概率按 0.2 分档，左闭右开，最后一档含 1。空档无频率。实际超限定义为严格大于阈值。",
            translated(a, True),
            key
            + [
                ("lower", "分档下界", 13, "p"),
                ("upper", "分档上界", 13, "p"),
                ("predicted", "平均预测概率", 17, "p"),
                ("observed", "实际频率", 14, "p"),
            ],
            TEAL,
        )
        a = rd("interval_by_size").replace(
            {"band": {"small": "≤ 0.20", "middle": "(0.20, 0.45]", "large": "> 0.45"}}
        )
        self.table(
            "块度分区",
            "按点预测值分区    /    评价误差和覆盖",
            "按点预测分段，避免把实测分段当作提前可知条件。N 为折外或样本内计分次数。",
            translated(a, True),
            key
            + [("band", "预测范围 (m)", 17, "t"), ("rmse", "RMSE (m)", 16, "f")]
            + qmet,
            TEAL,
        )
        t = pd.concat(
            [
                pd.read_csv(OUT / (pre + "ice_summary.csv")).assign(stage=name)
                for pre, name in [("", "固定训练"), ("full_", "全量重训")]
            ]
        )
        self.table(
            "单调检查",
            "单调先验检查    /    其余输入固定，单独改变一项输入",
            "98 个工况分别扫描。反向变化按有序网格上的最大累计反转统计。完全平坦的响应也符合单调约束，但不能反映该变量的作用。",
            translated(t),
            [
                ("stage", "模型版本", 16, "t"),
                k[0],
                ("input", "变量", 11, "t"),
                ("points", "网格数", 12, "i"),
                ("N", "曲线数", 12, "i"),
                ("reversed", "反向曲线", 13, "i"),
                ("over5mm", "反向 >5 mm", 15, "i"),
                ("max_reversal", "最大反向 (m)", 17, "f"),
                ("flat", "平坦曲线", 14, "i"),
                ("median_range", "跨度中位数 (m)", 18, "f"),
            ],
            TEAL,
            highlight=lambda i, j, v: 3 if j == 8 and v == 98 else None,
        )

    def details(self, partial):
        a = pd.read_csv(where("fixed", "poa") / "trace.csv")
        a.phase = a.phase.replace(
            {
                "warm": "经验",
                "random": "随机",
                "global": "全局",
                "local": "局部",
                "rescue": "随机补入",
            }
        )
        self.table(
            "POA轨迹",
            "原版鹈鹕优化    /    固定训练集的 240 个不同配置",
            "目标值为三轮完整折外 RMSE 的算术平均。每轮 RMSE 以 m 计。提议次数包含重复项。标记行是内层赢家。",
            a,
            [
                ("step", "评价序号", 12, "i"),
                ("code", "配置编号", 12, "i"),
                ("phase", "阶段", 14, "t"),
                ("calls", "提议次数", 14, "i"),
                ("objective", "目标值", 15, "x"),
                ("best", "迄今最优", 15, "x"),
            ]
            + [(f"r{j}", f"第 {j} 轮", 14, "x") for j in (1, 2, 3)]
            + [
                (k, lab, 14, t)
                for k, lab, t in [
                    ("max_depth", "深度", "i"),
                    ("learning_rate", "学习率", "g"),
                    ("min_child_weight", "最小权重", "i"),
                    ("reg_lambda", "L2", "i"),
                    ("reg_alpha", "L1", "g"),
                    ("gamma", "γ", "g"),
                    ("n_estimators", "树数", "i"),
                ]
            ],
            "#8062A3",
            {4: "AVERAGE(G@:I@)", 5: "MIN($E$4:E@)"},
            lambda i, j, v: 2 if i == a.objective.idxmin() else None,
        )
        par = [
            ("max_depth", "深度", 10, "i"),
            ("iterations", "轮数", 11, "i"),
            ("learning_rate", "学习率", 13, "g"),
            ("minimum", "最少数据量", 14, "i"),
            ("lambda_l2", "L2", 10, "i"),
            ("beta", "β", 10, "v"),
            ("jitter", "扰动", 11, "p"),
            ("omega", "ω", 10, "v"),
            ("kappa", "κ", 10, "v"),
        ]
        a = pd.read_csv(ROOT / "rq/fixed/trials.csv")
        self.table(
            "TPE轨迹",
            "残差分位数寻优    /    32 个不同配置与八档尺度修正",
            "前 10 个配置为初始采样。末 8 列是各 κ 取值的内层 WIS。每个配置选 WIS 最小的 κ。",
            a,
            [
                ("trial", "序号", 9, "i"),
                ("proposal", "提议序号", 12, "i"),
                ("WIS", "WIS (m)", 14, "x"),
                ("running_wis", "迄今最优", 14, "x"),
            ]
            + par
            + [(v, "κ = " + v[4:], 14, "x") for v in a.columns if v.startswith("wis_")],
            "#8062A3",
            {2: "MIN(N@:U@)", 3: "MIN($C$4:C@)"},
            lambda i, j, v: 2 if i == a.WIS.idxmin() else None,
        )
        a = rd("interval_parameters")
        self.table(
            "区间最优参数",
            "各训练子集的 TPE 结果    /    各外折独立选择",
            "任务 fixed 为 78 组训练，full 为全量重训。cv、balanced 分别为五折、均衡三折，near 为相近工况分组，source、elastic 为来源留出。minimum 为增强前下限。",
            translated(a, True),
            [
                ("task", "任务", 17, "t"),
                ("method", "方法", 25, "t"),
                ("inner_wis", "内层 WIS", 14, "x"),
                ("winner", "最优轮次", 13, "i"),
                ("train_N", "原条目", 11, "i"),
                ("augmented", "增强后", 11, "i"),
            ]
            + par,
            "#8062A3",
        )
        a = rd("point_parameters")
        self.table(
            "点预测最优参数",
            "点预测参数记录    /    包含改进算法与对照",
            "目标值是三次五折 RMSE 均值。响应筛选从原来 240 个候选中按训练集响应另选解，未重新扩大搜索。参数可在编辑栏完整查看。",
            translated(a),
            [
                ("task", "任务", 17, "t"),
                ("method", "方法", 25, "t"),
                ("train_N", "训练数", 11, "i"),
                ("step", "选中序号", 12, "i"),
                ("objective", "目标 (m)", 14, "x"),
                ("constraints", "约束", 25, "t"),
                ("params", "参数", 105, "t"),
            ],
            "#8062A3",
        )
        a = rd("bootstrap")
        for k in ["first", "second"]:
            a.loc[a.scope == "point", k] = a.loc[a.scope == "point", k].replace(POINT)
            a.loc[a.scope == "interval", k] = a.loc[a.scope == "interval", k].replace(
                {**STAGE, **VARIANT}
            )
        a = a.replace(
            {
                "cluster": {"source": "编号前缀", "group": "工况", "e_gpa": "E 水平"},
                "scope": {"point": "点预测", "interval": "区间预测"},
            }
        )
        self.table(
            "分组重采样",
            "三次分组五折    /    配对差值的重采样范围",
            "差值按第一项减第二项计算。每次抽取整组并保留全部重复预测，共 50,000 次。这里仅反映现有预测对样本构成的敏感性。",
            translated(a),
            [
                ("scope", "类别", 14, "t"),
                ("target", "目标", 16, "t"),
                ("first", "第一项", 26, "t"),
                ("second", "第二项", 26, "t"),
                ("cluster", "抽样单位", 14, "t"),
                ("groups", "组数", 10, "i"),
                ("metric", "指标", 14, "t"),
                ("observed", "实际差值", 15, "x"),
                ("low", "2.5% 分位", 15, "x"),
                ("median", "中位数", 15, "x"),
                ("high", "97.5% 分位", 15, "x"),
                ("n_valid", "有效次数", 13, "i"),
            ],
            "#8062A3",
        )
        a = pd.read_csv(OUT / "stability/seeds.csv").replace(
            {
                "task": {"fixed": "固定训练", "full": "全量训练"},
                "kind": POINT,
                "method": {"Diverse": "改进 POA"},
            }
        )
        self.table(
            "搜索种子",
            "内层最优与搜索随机性    /    四个网格，各 8192 个参数组合",
            "固定同一划分，40 个种子重复搜索。全量训练没有测试分数。外部测试成绩没有用于选择种子。",
            a,
            [
                ("task", "集合", 14, "t"),
                ("kind", "标签模型", 22, "t"),
                ("method", "算法", 14, "t"),
                ("seed", "种子", 12, "i"),
                ("code", "配置号", 12, "i"),
                ("objective", "目标 (m)", 15, "x"),
                ("grid_objective", "网格最优 (m)", 17, "x"),
                ("regret_mm", "相差 (mm)", 15, "g"),
                ("pf_flat", "训练 Pf 平坦数", 16, "i"),
                ("rmse", "测试 RMSE", 15, "f"),
                ("mae", "测试 MAE", 15, "f"),
                ("r2", "测试 R²", 14, "g"),
            ],
            "#8062A3",
        )
        path = OUT / "resplit/scores.csv"
        cols = [
            ("seed", "划分种子", 13, "i"),
            ("method", "模型", 24, "t"),
            ("target", "目标", 16, "t"),
            ("high", "高值数", 12, "i"),
            ("small_batches", "同 E 不足三组", 17, "i"),
            ("rmse", "RMSE (m)", 15, "f"),
            ("mae", "MAE (m)", 15, "f"),
            ("r2", "R²", 14, "g"),
            ("within20", "±20% 内", 14, "p"),
        ]
        a = (
            pd.DataFrame(columns=[v[0] for v in cols])
            if partial
            else pd.read_csv(path).replace({"target": {"y": "means"}})
        )
        self.table(
            "分层重划分",
            "重新抽样    /    9 簇名额固定，每次从头寻优",
            "42 为已查看的固定划分，91000 至 91199 为 200 次重新分层。高值数为组均值超过 0.70 m 的测试工况数。未从重划分中选择最佳测试集。",
            translated(a),
            cols,
            "#8062A3",
            highlight=lambda i, j, v: 2 if a.seed.iloc[i] == 42 else None,
        )
        defs = [
            (
                "典型值",
                "先按相同输入合并。每个数据子集内部，按相同 E 构建三工况组合，截尾和平滑求平均。同一工况的参考值可能随批次改变。",
            ),
            (
                "原始实测",
                "110 条实测保留。均值目标按 98 个工况等权，单次目标按 110 条记录等权。两者均用于检查平滑后遗漏的波动。",
            ),
            (
                "固定划分",
                "仅输入参与 Ward 聚类，按原有 9 簇配额留出 20 个工况。该历史划分被查看过，不能当成新的独立外部验证。",
            ),
            (
                "三次分组五折",
                "同一输入的所有记录共进退。15 个外层训练集分别重新执行 POA 和 TPE。合并 294 条典型值与 330 条实测计分。",
            ),
            (
                "相近工况五折",
                "14 对工况的七项输入逐一对比，较大值与较小值之比均不超过 1.05。相连工况归成 84 组。五次五折验证与每次的内层调参均按组拆分。",
            ),
            (
                "训练与内层",
                "训练是已参与拟合的样本。内层使用固定 78 组作 3 次五折的选参预测，和训练拟合、外层预测分别报告。",
            ),
            (
                "区间含义",
                "typical 面向批内平滑典型值。event 在同一点预测下用单次残差另行校准。各分位点按千分位编码，q025 表示 2.5%。",
            ),
            (
                "响应检查",
                "固定主模型有 15 条 Pf 响应平坦，全量主模型 98 条均平坦。额外筛选用训练区间内两项跨度至少 1 mm 作为诊断条件。",
            ),
            (
                "跨来源",
                "原表只有 10 个编号前缀和 9 个 E 水平，缺少矿山标识。两种整体留出均为代理检验，不能等同于按真实矿山验证。",
            ),
            (
                "复算范围",
                "总览中固定训练、固定测试、三次分组五折的点预测指标及对应区间覆盖与宽度使用公式。其余汇总由 Python 计算并与明细核对。",
            ),
            (
                "数据字典",
                "原始列、输入单位、各方法完整参数、折划分、模型与代码均在项目 poa_typical 目录，可从实验报告及 README 进入。",
            ),
        ]
        s = self.page(
            self.w.add_worksheet("结果说明"),
            2,
            [24, 112],
            "评分依据与读表提示",
            "主模型为论文原版 POA 配合单调 XGBoost。其余方法单列。",
            NAVY,
        )
        s.freeze_panes(2, 1)
        content = self.style(text_wrap=True, indent=1, bg_color="#F1F6FA")
        for row, (label, desc) in enumerate(defs, 2):
            s.set_row(row, 40)
            s.write(row, 0, label, self.cell("t", 2))
            s.write(row, 1, desc, content)
        s.fit_to_pages(1, 1)

    def build(self, partial):
        self.verification()
        self.inputs()
        self.comparisons()
        self.details(partial)
        self.overview()
        self.w.close()


def check(path, other=None):
    a = load_workbook(path, read_only=True, data_only=False)
    b = load_workbook(path, read_only=True, data_only=True)
    c = load_workbook(other, read_only=True, data_only=True) if other else b
    assert a.sheetnames == b.sheetnames == c.sheetnames
    gap = 0.0
    count = 0
    for x, y, z in zip(a, b, c):
        if x.title not in [
            "实验总览",
            "典型值复算",
            "单次实测复算",
            "工况处理",
            "训练增强",
            "POA轨迹",
            "TPE轨迹",
        ]:
            continue
        for xx, yy, zz in zip(x, y, z):
            for one, cached, actual in zip(xx, yy, zz):
                assert actual.data_type != "e", (x.title, actual.coordinate)
                if one.data_type == "f":
                    diff = abs(cached.value - actual.value)
                    assert diff < 1e-9, (
                        x.title,
                        one.coordinate,
                        one.value,
                        cached.value,
                        actual.value,
                    )
                    gap = max(gap, diff)
                    count += 1
    assert count > 6000
    print(
        "Verified sheets",
        len(a.sheetnames),
        "formulas",
        count,
        "largest absolute gap",
        gap,
    )
    for book in [a, b, c]:
        book.close()


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--check", type=Path)
    pa.add_argument("--partial", action="store_true")
    args = pa.parse_args()
    path = (
        PATH
        if not args.partial
        else PATH.parent.parent.parent / ".cache/v3-preview.xlsx"
    )
    if not args.check:
        Book(path).build(args.partial)
    check(path, args.check)
