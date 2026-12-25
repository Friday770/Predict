"""Chinese audit tables. Store formula caches and check external recalculation."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import xlsxwriter
from openpyxl import load_workbook

from poa_typical.base import data, write

from .base import OUT
from .display import BOOK, METHODS, METRIC, OBJECTS, ROLE, SCOPES, point, read
from .review import views

INK = "#15364A"
TEAL = "#00786B"
BLUE = "#2D628F"
PALE = "#E6F5F1"
LIGHT = "#F1F6F8"
TEXT = "#254355"
MUTED = "#536B7C"
AMBER = "#9D421C"
WARN = "#FFF0E1"
START = 4
NUM = {
    "n": "0",
    "x": "0.00000",
    "r": "0.0000",
    "p": "0.00%",
    "d": "+0.00000;-0.00000;0.00000",
    "e": "0.00E+00",
    "s": "General",
}
INDEX = [
    ("固定训练", "fixed", "train", "typical"),
    ("固定测试", "fixed", "test", "typical"),
    ("三次五折", "cv3", "test", "typical"),
    ("原20次五折", "cv20", "test", "typical"),
    ("新增20次五折", "fresh20", "test", "typical"),
    ("均衡三折", "balanced", "test", "typical"),
    ("近似工况分组", "near", "test", "typical"),
    ("来源留出", "source", "test", "typical"),
    ("整组留E", "elastic", "test", "typical"),
    ("原均值固定", "fixed", "test", "mean"),
    ("原均值20次", "cv20", "test", "mean"),
    ("实测固定训练", "fixed", "train", "event"),
    ("实测固定测试", "fixed", "test", "event"),
    ("实测三次五折", "cv3", "test", "event"),
    ("实测原20次", "cv20", "test", "event"),
    ("实测新增20次", "fresh20", "test", "event"),
    ("轻度固定训练", "fixed", "train", "light"),
    ("轻度固定测试", "fixed", "test", "light"),
    ("轻度三次五折", "cv3", "test", "light"),
    ("轻度原20次", "cv20", "test", "light"),
    ("轻度新增20次", "fresh20", "test", "light"),
]


class Book:
    def __init__(self, path):
        self.w = xlsxwriter.Workbook(
            str(path),
            {
                "constant_memory": True,
                "strings_to_urls": False,
                "strings_to_formulas": False,
            },
        )
        self.w.set_properties(
            {"title": "X50 批内典型值研究 · 复核表", "author": "X50 实验项目"}
        )
        self.formats = {}
        self.title = self.f(size=15, bg=INK, color="#FFFFFF", bold=True)
        self.note = self.f(size=10, bg=LIGHT, color=MUTED)
        self.back = self.f(size=10, bg=TEAL, color="#FFFFFF", bold=True, align="center")
        self.header = self.f(
            size=10, bg=BLUE, color="#FFFFFF", bold=True, align="center", text_wrap=True
        )
        self.warn = self.w.add_format(
            {"bg_color": WARN, "font_color": AMBER, "bold": True}
        )
        self.active = self.w.add_format(
            {"bg_color": PALE, "font_color": TEAL, "bold": True}
        )
        self.url = self.f(bg=PALE, color=TEAL, bold=True, underline=True)
        self.index = self.sheet(
            "指标复核",
            "X50    /    批内典型值与原始实测核算",
            "前 16 行为批量版 batch，后 5 行为单行版 lightmat。点击首列进入明细，G 至 J 列可复算。误差单位 m。",
            [
                "验证明细",
                "评价对象",
                "条目数",
                "RMSE (m)",
                "MAE (m)",
                "R²",
                "相对误差≤20%",
                "绝对误差≤5cm",
                "最大绝对误差",
            ],
            [22, 15, 11, 14, 14, 12, 16, 16, 16],
            0,
            1,
        )
        self.index.activate()
        self.refs = []

    def f(self, size=10, color=TEXT, bg="#FFFFFF", bold=False, align="left", **kw):
        return self.w.add_format(
            {
                "font_name": "Microsoft YaHei",
                "font_size": size,
                "font_color": color,
                "bg_color": bg,
                "bold": bold,
                "valign": "vcenter",
                "align": align,
                "indent": 1 if align == "left" else 0,
                **kw,
            }
        )

    def style(self, kind, r, accent=False):
        k = (kind, r % 2, accent)
        if k not in self.formats:
            self.formats[k] = self.f(
                bg=(PALE if r % 2 == 0 else "#DBF0EB")
                if accent
                else (LIGHT if r % 2 else "#FFFFFF"),
                color=TEAL if accent else TEXT,
                align="left" if kind == "s" else "center",
                num_format=NUM[kind],
                bold=accent,
            )
        return self.formats[k]

    def sheet(self, key, title, note, head, widths, n=0, freeze=2):
        assert len(head) == len(widths)
        a = self.w.add_worksheet(key)
        a.hide_gridlines(2)
        a.set_default_row(18)
        a.set_tab_color(
            TEAL
            if key in ("指标复核", "固定测试", "工况处理", "模型比较", "原20次五折")
            else BLUE
        )
        a.set_zoom(88)
        a.set_landscape()
        a.set_paper(9)
        a.set_margins(0.27, 0.27, 0.4, 0.42)
        a.fit_to_pages(1, 0)
        a.repeat_rows(0, 3)
        a.set_footer("&LX50    /    第四轮研究&R&P  /  &N")
        for col, w in enumerate(widths):
            a.set_column(col, col, w)
        end = len(head) - 1
        a.set_row(0, 32)
        a.merge_range(0, 0, 0, end, title, self.title)
        a.set_row(1, 25)
        if key == "指标复核":
            a.merge_range(1, 0, 1, end, note, self.note)
        else:
            a.write_url(1, 0, "internal:'指标复核'!A1", self.back, "返回首页")
            a.merge_range(1, 1, 1, end, note, self.note)
        a.set_row(2, 5)
        a.set_row(3, 29)
        a.write_row(3, 0, head, self.header)
        a.freeze_panes(START, freeze)
        if n:
            a.autofilter(3, 0, START + n - 1, end)
        return a

    def table(self, key, title, note, frame, spec, accent=(), freeze=2):
        fields, head, widths, kinds = zip(*spec, strict=True)
        tab = self.sheet(key, title, note, head, widths, len(frame), freeze)
        for i, row in enumerate(
            frame[list(fields)].itertuples(index=False, name=None), START
        ):
            for j, (k, kind, value) in enumerate(zip(fields, kinds, row, strict=True)):
                style = self.style(kind, i, k in accent)
                if pd.isna(value):
                    tab.write_blank(i, j, None, style)
                else:
                    tab.write(i, j, value, style)
        return tab

    def summary(self):
        s = self.index
        for i, (sheet, scope, role, obj) in enumerate(INDEX, START):
            metric = point(scope, "lightmat" if obj == "light" else "batch", obj, role)
            n = int(metric.N)

            def ran(c, key=sheet, count=n):
                return f"'{key}'!{c}5:{c}{count + 4}"

            s.write_url(i, 0, f"internal:'{sheet}'!A1", self.url, sheet)
            s.write(i, 1, OBJECTS[obj], self.style("s", i))
            formulas = [
                ("=COUNT(" + ran("E") + ")", n, "n"),
                (f"=SQRT(SUMSQ({ran('G')})/C{i + 1})", metric.rmse, "x"),
                (f"=AVERAGE({ran('H')})", metric.mae, "x"),
                (f"=1-SUMSQ({ran('G')})/DEVSQ({ran('E')})", metric.r2, "r"),
                (f"=AVERAGE({ran('I')})", metric.within20, "p"),
                (f"=AVERAGE({ran('J')})", metric.within_5cm, "p"),
                (f"=MAX({ran('H')})", metric.worst, "x"),
            ]
            for j, (expr, v, kind) in enumerate(formulas, 2):
                s.write_formula(i, j, expr, self.style(kind, i, 3 <= j <= 5), float(v))
        title_row = START + len(INDEX) + 1
        s.set_row(title_row, 24)
        s.merge_range(
            title_row,
            0,
            title_row,
            8,
            "阅读提示    /    各表均提供首页链接",
            self.header,
        )
        notes = [
            (
                "轻度对照",
                "轻度处理值 u 距原均值最多 0.03/√n m，和方案二的典型值 a 分开计分。",
            ),
            (
                "轻度权重",
                "按内层折外估计学习四种组合的非负权重。全量模型权重不用于历史测试。",
            ),
            ("模型比较", "典型值、原均值与单次实测分别统计。训练表现属于样本内拟合。"),
            (
                "工况处理",
                "七项输入相同合成一组。a 是全量典型值，h 以 a 为限幅基准，u 以原工况均值为限幅基准。",
            ),
            (
                "110条观测",
                "所有原始读数保留。原始记录、工况分组和派生标签可按编号追溯。",
            ),
            (
                "重复工况",
                "8 组重复工况有 7 组实测不同。等权取均值，所有同组记录在外层和内层不跨折。",
            ),
            (
                "固定标签",
                "78 组训练目标与 20 组评分值分别生成，测试工况没有 h 和 u 训练标签。",
            ),
            (
                "区间评价",
                "典型值和单次实测有各自的区间模型。不要将典型值区间的覆盖率当作单次实测的覆盖率。",
            ),
            (
                "固定区间",
                "固定测试 20 组的点预测、80% 区间、超过 0.20 m 的估计概率与匹配标识。",
            ),
            (
                "重复验证",
                "重复结果合并计分。三次五折属于原 20 次中的前三次，新种子仍在相同 98 组上取样。",
            ),
            (
                "重划分",
                "原固定测试有 20 个工况，已多次使用。这里给出 200 次同配额重划分，勿挑最好的一次。",
            ),
            (
                "配对复核",
                "按 E 整组配对重采样，差值顺序为前者减后者。只表示对样本组成的敏感性。",
            ),
            (
                "误差来源",
                "按工况统计原 20 次五折的误差和典型值范围，保留全部高误差样本。",
            ),
            (
                "方向检验",
                "其他工况固定时检查 Pf 非增和 Xb 非减，平坦也算单调。该检查不表示因果关系。",
            ),
            (
                "POA参数",
                "每次在外层训练集中用三次五折择优。目标列为三次折外 RMSE 的均值。",
            ),
            ("TPE参数", "每个点模型分别训练典型值和单次实测区间，择优指标为内层 WIS。"),
            (
                "同批敏感性",
                "固定同一批可用同 E 工况至少三组的评分行，枚举不同数量的同伴。",
            ),
            (
                "组内诊断",
                "仅为描述，对各 E 的真实值和预测值分别去中心。相对训练均值的改进直接使用外折预测。",
            ),
        ]
        for i, (sheet, text) in enumerate(notes, title_row + 1):
            s.set_row(i, 23)
            s.write_url(i, 0, f"internal:'{sheet}'!A1", self.url, sheet)
            s.merge_range(i, 1, i, 8, text, self.style("s", i))
        s.set_print_scale(85)

    def predictions(self):
        f = read("review/predictions.csv.gz")
        raw = data()[0][["group", "sample_id", "x50_m"]]
        blocks = {(scope, role): part for scope, role, part in views(f)}
        extra = {
            (scope, role): a
            for scope, role, a in views(read("lightmat/predictions.csv.gz"))
        }
        for key, scope, role, obj in INDEX:
            light = obj == "light"
            method = "lightmat" if light else "batch"
            cols = (
                [
                    "pre_capmat",
                    "v2_material_raw",
                    "lightorder",
                    "lightblend",
                    "capmat",
                    "batch",
                ]
                if light
                else ["poa", "mixed", "v2", "flex", "guarded", "capmat"]
            )
            b = (extra if light else blocks)[scope, role]
            if obj == "event":
                b = b.merge(raw, on="group", validate="many_to_many")
            ref = {
                "typical": "typical",
                "event": "x50_m",
                "mean": "y",
                "light": "light",
            }[obj]
            case = "sample_id" if obj == "event" else "members"
            s = self.sheet(
                key,
                "逐行核算    /    " + key + "    ·    " + OBJECTS[obj],
                "E 列为本折轻度参考 u，F 列为单行版 lightmat。G 至 J 列为可复算公式。对照模型的原训练目标见报告。"
                if light
                else "模型列为同一个批量版点预测。G 至 J 列是可编辑公式，误差方向为预测减参考。各对照列单位均为 m。",
                [
                    "拆分编号",
                    "工况号",
                    "原记录",
                    "实测组均值",
                    "评分参考",
                    "轻度单行" if light else "批量预测",
                    "误差 (m)",
                    "绝对误差",
                    "±20% 内",
                    "±5 cm 内",
                    *[METHODS[k] for k in cols],
                ],
                [18, 10, 26, 14, 14, 14, 14, 14, 11, 11] + [17] * len(cols),
                len(b),
                3,
            )
            values = b[["task", "group", case, "y", ref, method, *cols]]
            for i, row in enumerate(values.itertuples(index=False, name=None), START):
                for j, k in enumerate(["s", "n", "s", "x", "x", "x"]):
                    s.write(i, j, row[j], self.style(k, i, j == 5))
                delta = row[5] - row[4]
                r = i + 1
                for j, (expr, cache, num) in enumerate(
                    [
                        (f"=F{r}-E{r}", delta, "d"),
                        (f"=ABS(G{r})", abs(delta), "x"),
                        (
                            f"=IF(H{r}<=0.2*E{r},1,0)",
                            int(abs(delta) <= 0.2 * row[4]),
                            "n",
                        ),
                        (f"=IF(H{r}<=0.05,1,0)", int(abs(delta) <= 0.05), "n"),
                    ],
                    6,
                ):
                    s.write_formula(i, j, expr, self.style(num, i), cache)
                for j, v in enumerate(row[6:], 10):
                    s.write(i, j, v, self.style("x", i))
            s.conditional_format(
                START,
                7,
                START + len(b) - 1,
                7,
                {"type": "cell", "criteria": ">", "value": 0.1, "format": self.warn},
            )

    def observations(self):
        inputs = [
            (k, h, 10, "r")
            for k, h in zip(
                ["s_b", "h_b", "b_d", "t_b", "pf", "x_b", "e_gpa"],
                ["S/B", "H/B", "B/D", "T/B", "Pf", "Xb", "E (GPa)"],
                strict=True,
            )
        ]
        d = read("limited/full_train_98.csv")
        d = d.assign(dh=d.mild - d.typical, dy=d.mild - d.y, limit=0.03 / np.sqrt(d.n))
        labels = [
            ("y", "实测均值 y", 14, "x"),
            ("typical", "典型值 a", 14, "x"),
            ("mild", "主树目标 h", 14, "x"),
            ("aux_mixed", "局部混合", 14, "x"),
            ("u", "严限幅 u", 14, "x"),
        ]
        group = [
            ("members", "原记录编号", 30, "s"),
            ("group", "工况号", 10, "n"),
            ("n", "次数 n", 10, "n"),
        ]
        self.table(
            "工况处理",
            "全量拟合    /    98 个工况",
            "这里的标签只能用于全量拟合。复核测试或交叉验证时须重新按训练子集生成。",
            d,
            group
            + labels
            + [
                ("dh", "h − a", 12, "d"),
                ("dy", "h − y", 12, "d"),
                ("shift_from_mean_m", "u − y", 12, "d"),
                ("limit", "3 cm / √n (m)", 15, "x"),
                ("observations", "全部实测 (m)", 28, "s"),
            ]
            + inputs,
            ("u", "mild"),
        )
        raw = read("limited/full_observations_110.csv")
        self.table(
            "110条观测",
            "原始 110 条观测与全量训练标签",
            "原始实测为 x50_m。全量拟合的标签与 78 组划分及各折单独生成的标签不同。",
            raw,
            [
                ("sample_id", "编号", 14, "s"),
                ("group", "工况号", 10, "n"),
                ("x50_m", "原始实测 (m)", 15, "x"),
            ]
            + inputs
            + [("n", "次数 n", 10, "n")]
            + labels,
            ("x50_m",),
        )
        b = read("adjusted/duplicates.csv")
        self.table(
            "重复工况",
            "七项输入相同的重复记录",
            "一组占一个节点。每组原始极差与均值均保留。",
            b.assign(span=b.maximum - b.minimum),
            group
            + [
                ("observations", "原始实测 (m)", 28, "s"),
                ("y", "均值 (m)", 14, "x"),
                ("span", "极差 (m)", 14, "x"),
                ("split", "历史分区", 13, "s"),
            ]
            + inputs,
            ("span",),
        )
        fixed = read("review/fixed.csv").merge(
            read("limited/outer.csv.gz").query("task == 'fixed'")[["group", "u"]],
            on="group",
            validate="one_to_one",
        )
        fixed = fixed.assign(
            role_cn=fixed.role.map({"train": "训练", "test": "测试"}),
            mild=fixed.training_mild,
            du=fixed.u - fixed.y,
        )
        self.table(
            "固定标签",
            "固定拆分    /    78 组训练与 20 组测试",
            "测试行的训练标签为空。实测均值与批内评分典型值保留。",
            fixed,
            group
            + [("role_cn", "用途", 10, "s"), ("batch_E", "同批同 E 数", 13, "n")]
            + labels
            + [
                ("extra_m", "h − a", 12, "d"),
                ("du", "u − y", 12, "d"),
                ("batch", "点预测", 14, "x"),
            ],
            ("typical", "batch"),
        )

    def statistics(self):
        keys = [("s", "评价设计", 19, "s"), ("m", "方法", 23, "s")]
        gains = [
            ("N", "条目数", 11, "n"),
            ("rmse", "RMSE (m)", 15, "x"),
            ("mae", "MAE (m)", 15, "x"),
            ("r2", "R²", 13, "r"),
        ]
        desc = [("what", "评价对象", 21, "s")]

        def decorate(tab):
            tab = tab.copy()
            if "role" in tab:
                tab["use"] = tab.role.map(ROLE)
            if "target" in tab:
                tab["what"] = tab.target.map(OBJECTS)
            if "method" in tab:
                tab["m"] = tab.method.map(METHODS).fillna(tab.method)
            if "scope" in tab:
                tab["s"] = tab.scope.map(SCOPES)
            return tab

        alt = decorate(read("lightmat/metrics.csv"))
        self.table(
            "轻度对照",
            "训练与评分参考的敏感性    /    各评分对象独立计分",
            "轻度处理值 u、方案二典型值 a、未平滑均值和单次实测各自统计。筛选评价对象与验证设计后再比较方法。",
            alt,
            keys
            + [("method", "方法代码", 23, "s"), ("use", "用途", 11, "s")]
            + desc
            + gains
            + [
                ("bias", "偏差 (m)", 13, "d"),
                ("within20", "±20% 比例", 13, "p"),
                ("within_5cm", "±5 cm 比例", 14, "p"),
                ("worst", "最大误差 (m)", 16, "x"),
            ],
            ("rmse", "r2"),
        )
        weights = decorate(read("moderate/weights.csv"))
        weights["what"] = weights.goal.map(OBJECTS)
        self.table(
            "轻度权重",
            "非负组合    /    外层训练集内的权重与误差",
            "前四个分量符合对当前行的方向约束。灵活组合另允许最后两个分量。内层 RMSE 只用于选择权重，外层指标见轻度对照。",
            weights,
            [
                ("task", "拆分编号", 18, "s"),
                keys[1],
                ("method", "方法代码", 16, "s"),
                *desc,
                ("n", "训练工况", 12, "n"),
                ("rmse_inner", "内层 RMSE", 15, "x"),
                ("tree", "单调树", 12, "p"),
                ("geo", "几何局部", 12, "p"),
                ("power", "幂律", 12, "p"),
                ("pooled", "先验岭回归", 15, "p"),
                ("material", "材料", 12, "p"),
                ("flex", "局部", 12, "p"),
                ("penalty", "惩罚系数", 14, "e"),
                ("kkt_max", "最优性误差", 15, "e"),
            ],
            ("rmse_inner",),
        )
        full = decorate(read("review/metrics.csv"))
        rows = full[full.method.isin(METHODS) & (full.scope != "ward")]
        self.table(
            "模型比较",
            "同一评分对象下的方法比较",
            "同一行内三项指标共用相同记录。不同目标及不同外层设计不作单一排名。",
            rows,
            keys
            + [("method", "方法代码", 26, "s"), ("use", "用途", 10, "s")]
            + desc
            + gains
            + [
                ("bias", "偏差 (m)", 13, "d"),
                ("within20", "±20% 比例", 14, "p"),
                ("within_5cm", "±5cm 比例", 14, "p"),
                ("worst", "最大误差 (m)", 15, "x"),
            ],
            ("r2", "rmse"),
        )
        f = decorate(read("interval_summary.csv"))
        spec = keys + [("use", "用途", 10, "s")] + desc + [("N", "条目数", 10, "n")]
        for level in [80, 85, 90, 95]:
            spec.extend(
                [
                    (f"picp{level}", f"{level}% 覆盖率", 14, "p"),
                    (f"mpiw{level}", f"{level}% 宽度 (m)", 15, "x"),
                ]
            )
        self.table(
            "区间评价",
            "预测区间与概率评价",
            "WIS 和 CRPS 均以 m 计。Brier 按 X50 严格大于 0.20 m 评价，三者均越小越好。",
            f,
            spec
            + [
                ("wis", "WIS", 13, "x"),
                ("crps", "CRPS", 13, "x"),
                ("brier", "Brier", 13, "x"),
            ],
            ("picp80", "mpiw80"),
        )
        f = read("replay/fixed/batch/conditions.csv").query("subset == 'new'")
        p = [
            ("members", "测试记录", 20, "s"),
            ("mean_m", "实测均值", 13, "x"),
            ("typical_m", "评分典型值", 14, "x"),
            ("x50_typical_m", "点预测", 13, "x"),
        ]
        for first, tag in (("typical", "典型"), ("event", "实测")):
            for key, desc0 in [
                ("lo80_m", "80% 下界"),
                ("hi80_m", "80% 上界"),
                ("lo95_m", "95% 下界"),
                ("hi95_m", "95% 上界"),
                ("p_gt", "超限概率"),
            ]:
                p.append(
                    (f"{first}_{key}", tag + desc0, 16, "p" if key == "p_gt" else "x")
                )
        self.table(
            "固定区间",
            "固定测试    /    批量版的区间与概率",
            "点预测针对典型值。两套分布独立拟合，超限概率的阈值均为 0.20 m。",
            f,
            p
            + [
                ("batch_e", "同批同 E 数", 13, "n"),
                ("check", "输入提示", 20, "s"),
                ("match", "是否已见", 15, "s"),
            ],
            ("x50_typical_m", "typical_m"),
        )
        one = decorate(read("review/per_repeat.csv"))
        one = one[
            one.method.isin(
                [
                    "poa",
                    "mixed",
                    "v2",
                    "mild",
                    "mono",
                    "flex",
                    "batch",
                    "guarded",
                    "capmat",
                    "capped",
                    "caplocal",
                    "kriging",
                    "kriging_half",
                    "equal",
                    "stack",
                    "joint_v2_material_raw",
                ]
            )
        ]
        one["rep"] = one["repeat"] + 1
        self.table(
            "重复验证",
            "重复验证    /    每次合并本轮全部外折",
            "原 20 次包含论文规模的前三次。每一轮都用同一批 98 个工况。",
            one[one.scope.isin(["cv", "fresh", "near", "balanced"])],
            keys
            + [("rep", "第几次", 10, "n")]
            + desc
            + gains
            + [("within20", "±20% 比例", 14, "p")],
            ("rmse", "r2"),
        )
        self.table(
            "重划分",
            "200 次 Ward 同配额划分    /    逐次外测结果",
            "每个种子选择 20 个测试工况。组内平滑的参考值按本次划分重新计算。",
            one[one.scope.eq("ward") & one.target.eq("typical")],
            [
                ("repeat", "划分种子", 15, "n"),
                keys[1],
                *gains,
                ("within20", "±20% 比例", 14, "p"),
                ("worst", "最大误差 (m)", 16, "x"),
            ],
            ("rmse", "r2"),
        )
        a = decorate(read("review/paired.csv"))
        a = a[(a.unit == "e_gpa") & (a.target == "typical")].copy()
        supplement = decorate(read("lightmat/paired.csv"))
        a = pd.concat(
            [
                a,
                supplement[
                    (supplement.unit == "e_gpa") & (supplement.target == "light")
                ],
            ],
            ignore_index=True,
        )
        a["contrast"] = a.control.map(METHODS).fillna(a.control)
        a["meas"] = a.metric.map(METRIC)
        self.table(
            "配对复核",
            "按 E 整组配对重采样    /    经验范围",
            "差值为左侧模型减对照，RMSE 和 MAE 降低为好，R² 升高为好。未重新拟合，不能解释为独立显著性检验。",
            a,
            keys
            + [
                *desc,
                ("contrast", "对照方法", 24, "s"),
                ("meas", "指标", 13, "s"),
                ("clusters", "E 组数", 10, "n"),
                ("draws", "有效次数", 12, "n"),
                ("delta", "实际差值", 14, "d"),
                ("p025", "2.5% 分位", 14, "d"),
                ("p975", "97.5% 分位", 14, "d"),
                ("better", "改善占比", 13, "p"),
            ],
            ("delta",),
        )
        a = read("review/influence.csv").query("scope == 'cv20'")
        self.table(
            "误差来源",
            "原 20 次五折    /    每个工况的估计范围和误差",
            "按平方误差贡献排序。每个工况有 20 个折外预测，不对响应或预测均值再次计分。",
            a,
            [
                ("members", "原记录编号", 26, "s"),
                ("rank", "排名", 10, "n"),
                ("n", "折外次数", 11, "n"),
                ("fraction_sse", "误差贡献", 13, "p"),
                ("y", "实测均值", 13, "x"),
                ("mean_target", "典型均值", 13, "x"),
                ("min_target", "典型最小", 13, "x"),
                ("max_target", "典型最大", 13, "x"),
                ("mean_batch", "预测均值", 13, "x"),
                ("min_batch", "预测最小", 13, "x"),
                ("max_batch", "预测最大", 13, "x"),
                ("rmse", "RMSE (m)", 14, "x"),
                ("worst_abs_m", "最大误差 (m)", 16, "x"),
                ("bias", "偏差 (m)", 13, "d"),
            ],
            ("fraction_sse", "rmse"),
        )
        more = read("moderate/ice.csv").rename(
            columns={"max_violation": "max_violation_m"}
        )
        more["over_5mm"] = 0
        a = decorate(pd.concat([read("ice.csv"), more], ignore_index=True))
        self.table(
            "方向检验",
            "单变量响应检查    /    固定其余输入",
            "方向反转超过 10⁻⁷ m 即计入反向，范围小于 10⁻⁷ m 计为平坦。fixed 与 full 使用不同的模型。",
            a,
            [
                ("stage", "训练版", 14, "s"),
                keys[1],
                ("field", "输入", 12, "s"),
                ("N", "工况数", 10, "n"),
                ("knots", "取值点数", 11, "n"),
                ("reversed", "反向条数", 13, "n"),
                ("over_5mm", "反向 >5 mm", 14, "n"),
                ("flat", "平坦条数", 12, "n"),
                ("max_violation_m", "最大反向 (m)", 16, "x"),
                ("median_change_m", "中位响应幅度 (m)", 19, "x"),
            ],
            ("reversed",),
        )
        for key, tag in (("point", "bounded"), ("interval", "bounded_interval")):
            a = read(f"verified/{key}.csv")
            if (OUT / f"verified/{tag}.csv").exists():
                a = pd.concat([a, read(f"verified/{tag}.csv")], ignore_index=True)
            if key == "point":
                a = pd.concat([a, read("verified/lightmat.csv")], ignore_index=True)
                a["poa_target"] = np.where(
                    a.method == "lightmat", "轻度处理值", "典型值"
                )
            a = decorate(a)
            begin = [
                ("task", "划分编号", 20, "s"),
                keys[1],
                ("train", "训练条目", 12, "n"),
            ]
            if key == "point":
                self.table(
                    "POA参数",
                    "鹈鹕寻优    /    每次搜索的获胜参数",
                    "每个任务评价 240 组不同超参数。候选提议数包括重复提议。完整过程见 trace.csv。",
                    a,
                    begin
                    + [
                        ("poa_target", "内层目标", 14, "s"),
                        ("budget", "不同组合数", 13, "n"),
                        ("step", "最优步数", 11, "n"),
                        ("objective", "目标 RMSE", 14, "x"),
                        ("max_depth", "深度", 10, "n"),
                        ("learning_rate", "学习率", 12, "r"),
                        ("min_child_weight", "最小子权重", 14, "n"),
                        ("reg_lambda", "L2", 10, "x"),
                        ("reg_alpha", "L1", 10, "x"),
                        ("gamma", "gamma", 11, "x"),
                        ("n_estimators", "树数", 10, "n"),
                        ("proposals", "总提议", 12, "n"),
                        ("rescues", "补入数", 12, "n"),
                        ("max_refit_error", "重拟合最大差", 18, "e"),
                    ],
                    ("objective",),
                )
            else:
                self.table(
                    "TPE参数",
                    "分位数模型寻优    /    每次搜索的获胜参数",
                    "每个任务评价 32 组不同超参数，19 个分位点。宽度修正 κ 从 8 个预设候选中择优。",
                    a,
                    begin
                    + desc
                    + [
                        ("augmented", "增强后条数", 14, "n"),
                        ("winner", "最优试次", 11, "n"),
                        ("WIS", "目标 WIS", 14, "x"),
                        ("max_depth", "深度", 10, "n"),
                        ("iterations", "树数", 10, "n"),
                        ("learning_rate", "学习率", 12, "r"),
                        ("minimum", "叶节点下限", 14, "n"),
                        ("lambda_l2", "L2", 10, "n"),
                        ("beta", "β", 10, "r"),
                        ("jitter", "扰动", 11, "p"),
                        ("omega", "ω", 10, "r"),
                        ("kappa", "κ", 10, "r"),
                        ("max_refit_error", "重拟合最大差", 18, "e"),
                    ],
                    ("WIS",),
                )
        a = decorate(read("review/peers/scores.csv"))
        a["size"] = a.cohort.map({0: "全部可用", 1: "单独", 2: "两工况", 3: "三工况"})
        self.table(
            "同批敏感性",
            "同一测试工况    /    改变同伴组成",
            "同批同 E 至少三组才纳入。枚举所有子组，每个工况总权重相等。原均值保持不变，派生典型值随批次改变。",
            a,
            keys
            + desc
            + [
                ("size", "同 E 输入", 15, "s"),
                ("focal", "工况条目", 12, "n"),
                ("cases", "组合条目", 12, "n"),
                *gains[1:],
            ],
            ("rmse",),
        )
        a = decorate(read("review/peers/within_e.csv"))
        self.table(
            "组内诊断",
            "不同 E 的总体差异与组内预测",
            "组内 R² 从预测和真值分别减去本 E 均值后计算，只作事后描述。相对训练均值改进为 1 减去两模型平方误差和之比。",
            a,
            keys
            + desc
            + [
                ("N", "条目数", 12, "n"),
                ("r2", "总体 R²", 13, "r"),
                ("between_e_fraction", "组间变异占比", 16, "p"),
                ("within_e_centered_r2", "去中心组内 R²", 18, "r"),
                ("skill_vs_training_e_mean", "相对训练均值改进", 22, "p"),
                ("rmse", "RMSE (m)", 15, "x"),
            ],
            ("r2", "within_e_centered_r2"),
        )

    def finish(self):
        self.summary()
        self.observations()
        self.predictions()
        self.statistics()
        self.w.close()


def check(path, save=False):
    w = load_workbook(path, read_only=True, data_only=True)
    n = len(w.sheetnames)
    assert n == 40 and w.sheetnames[0] == "指标复核", w.sheetnames
    idx = w.worksheets[0]
    diffs = []
    count = 0
    for row, (sheet, scope, role, obj) in zip(
        idx.iter_rows(min_row=5, max_row=4 + len(INDEX), values_only=True),
        INDEX,
        strict=True,
    ):
        o = point(scope, "lightmat" if obj == "light" else "batch", obj, role)
        ref = [o.N, o.rmse, o.mae, o.r2, o.within20, o.within_5cm, o.worst]
        delta = np.abs(np.array(row[2:9], float) - ref)
        assert delta.max() < 1.0e-11, (sheet, row, ref)
        diffs.append(delta.max())
        rows = np.array(
            list(
                w[sheet].iter_rows(min_row=5, min_col=5, max_col=10, values_only=True)
            ),
            float,
        )
        assert len(rows) == o.N
        err = rows[:, 1] - rows[:, 0]
        reconstructed = np.column_stack(
            [err, abs(err), abs(err) <= 0.2 * rows[:, 0], abs(err) <= 0.05]
        )
        delta = np.abs(reconstructed - rows[:, 2:])
        assert delta.max() < 1.0e-11, (sheet, delta.max())
        diffs.append(delta.max())
        count += len(ref) + 4 * len(rows)
    w.close()
    result = {
        "sheets": n,
        "formulas_checked": count,
        "max_abs_error": float(max(diffs)),
    }
    if save:
        write(OUT / "verified" / "excel_external.json", result)
    print(result)
    return result


def run(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    stage = path.with_suffix(".pending.xlsx")
    b = Book(stage)
    b.finish()
    check(stage)
    stage.replace(path)
    print(path)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--path", type=Path, default=BOOK)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    if opts.check:
        check(opts.path)
    else:
        run(opts.path)
