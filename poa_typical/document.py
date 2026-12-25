"""One canonical, data-driven report in Markdown and editable Word."""

import argparse

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from .base import DIR, OUT, config
from .display import FIG, POINT, SCHEME, VARIANT, interval, point, rd
from .point import where

NAVY = "15334A"
TEAL = "00796C"
BLUE = "265686"
MUTED = "4D6576"
ORANGE = "A94C22"
NAME = "X50典型值两阶段实验报告"


def f(v, n=5):
    return f"{v:.{n}f}"


def pc(v):
    return f"{v * 100:.2f}%"


def trip(r):
    return [f(r.rmse), f(r.mae), f(r.r2, 4)]


def qline(r):
    return [pc(r.picp80), f(r.mpiw80), f(r.wis), f(r.crps), f(r.brier)]


def runtext(p, s, sz=10, color=NAVY, bold=False):
    t = p.add_run(str(s))
    t.font.size = Pt(sz)
    t.bold = bold
    t.font.color.rgb = RGBColor.from_string(color)
    t.font.name = "Liberation Sans"
    t._element.rPr.rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
    return t


def rect(p, before=0, after=0, line=15):
    fmt = p.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = Pt(line)
    fmt.widow_control = False
    return p


def fill(node, color):
    s = OxmlElement("w:shd")
    s.set(qn("w:fill"), color)
    node.append(s)


class Report:
    def __init__(self):
        self.parts = [
            "# 爆破块度 X50 典型值的两阶段预测\n",
            "[复核表](results/X50论文方法实验复核.xlsx) · [可编辑 Word](results/"
            + NAME
            + ".docx) · [PDF](results/"
            + NAME
            + ".pdf) · [复现实验](README.md) · [实验方案](方案.md) · [扩展说明](扩展说明.md)\n",
        ]
        self.doc = Document()
        self.doc.core_properties.author = "X50 实验项目"
        self.doc.core_properties.title = "爆破块度 X50 典型值的两阶段预测"
        sec = self.doc.sections[0]
        sec.page_width = Cm(21)
        sec.page_height = Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(1.9)
        sec.top_margin = Cm(1.95)
        sec.bottom_margin = Cm(1.8)
        sec.header_distance = Cm(0.8)
        sec.footer_distance = Cm(0.8)
        for style in ("Normal", "Heading 1", "Heading 2"):
            s = self.doc.styles[style]
            s.font.name = "Liberation Sans"
            s.font.size = Pt(10.5)
            s._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
        a = rect(sec.header.paragraphs[0])
        a.paragraph_format.tab_stops.add_tab_stop(Cm(17.15), WD_TAB_ALIGNMENT.RIGHT)
        runtext(a, "X50    /    爆破块度研究", 9, TEAL, True)
        runtext(a, "\t方案二   ·   典型值与区间预测", 8.5, MUTED)
        a = rect(sec.footer.paragraphs[0])
        a.paragraph_format.tab_stops.add_tab_stop(Cm(17.15), WD_TAB_ALIGNMENT.RIGHT)
        runtext(
            a,
            "POA-XGBoost    /    RQ-LightGBM                                      110 条实测   ·   98 个工况",
            8.2,
            MUTED,
        )
        runtext(a, "\t", 8.5)
        for tag in ("PAGE", "NUMPAGES"):
            fld = OxmlElement("w:fldSimple")
            fld.set(qn("w:instr"), tag)
            a._p.append(fld)
            if tag == "PAGE":
                runtext(a, "  /  ", 8.5, MUTED)
        self.count = 0

    def page(self, title):
        self.count += 1
        p = rect(self.doc.add_paragraph(style="Heading 1"), 0, 9, 30)
        if self.count > 1:
            p.paragraph_format.page_break_before = True
        runtext(p, f"{self.count:02d}    ", 15, TEAL, True)
        runtext(p, title, 19, NAVY, True)
        self.parts.append(f"## {self.count:02d}　{title}\n")

    def h(self, text):
        p = rect(self.doc.add_paragraph(style="Heading 2"), 8, 4, 19)
        runtext(p, text, 12, TEAL, True)
        self.parts.append("### " + text + "\n")

    def p(self, text):
        runtext(rect(self.doc.add_paragraph(), 3, 4, 16.6), text, 10.3, NAVY)
        self.parts.append(text + "\n")

    def note(self, text, warn=False):
        p = rect(self.doc.add_paragraph(), 6, 6, 18)
        p.paragraph_format.left_indent = Cm(0.12)
        p.paragraph_format.right_indent = Cm(0.12)
        fill(p._p.get_or_add_pPr(), "FFF1E4" if warn else "E2F3F0")
        runtext(p, text, 10, ORANGE if warn else TEAL, True)
        self.parts.append("> " + text + "\n")

    def small(self, text):
        runtext(rect(self.doc.add_paragraph(), 3, 5, 13.4), text, 8.9, MUTED)
        self.parts.append(text + "\n")

    def fig(self, key, caption, width=16.8):
        path = FIG / (key + ".png")
        a = self.doc.add_paragraph()
        a.alignment = WD_ALIGN_PARAGRAPH.CENTER
        a.paragraph_format.space_before = Pt(4)
        a.paragraph_format.space_after = Pt(2)
        a.paragraph_format.line_spacing = 1.0
        a.add_run().add_picture(str(path), width=Cm(width))
        p = rect(self.doc.add_paragraph(), 1, 4, 13.5)
        runtext(p, caption, 8.8, MUTED)
        self.parts.append(f"![{caption}](results/figures/{path.name})\n\n{caption}\n")

    def table(self, head, rows, widths, accent=(), font=9.3, line=16, left=(0,)):
        assert len(head) == len(widths) and all(len(r) == len(head) for r in rows)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(head))
        t.autofit = False
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        arr = np.array(widths) * 17.15 / sum(widths)
        for j, a in enumerate(arr):
            t.columns[j].width = Cm(a)
        for i, row in enumerate([head, *rows]):
            cells = t.rows[i].cells
            r = t.rows[i]
            trpr = r._tr.get_or_add_trPr()
            trpr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                trpr.append(OxmlElement("w:tblHeader"))
            hot = (i - 1) in accent
            for j, (cell, s) in enumerate(zip(cells, row)):
                cell.width = Cm(arr[j])
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                fill(
                    cell._tc.get_or_add_tcPr(),
                    NAVY
                    if i == 0
                    else "DDF1ED"
                    if hot
                    else "F0F5F8"
                    if i % 2
                    else "FAFCFD",
                )
                p = rect(cell.paragraphs[0], 1.1, 1.1, line)
                p.alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT if j in left else WD_ALIGN_PARAGRAPH.CENTER
                )
                runtext(
                    p,
                    s,
                    font if i else font - 0.1,
                    "FFFFFF" if not i else TEAL if hot else NAVY,
                    not i or hot,
                )

        def line_md(items):
            return "| " + " | ".join(str(s).replace("|", " / ") for s in items) + " |"

        self.parts.extend(
            [
                line_md(head),
                line_md(["---" if j in left else "---:" for j in range(len(head))]),
            ]
        )
        self.parts.extend(line_md(r) for r in rows)
        self.parts.append("")

    def save(self):
        self.parts.append(
            "[逐条改动](results/observations.csv) · [固定预测](results/review/point_fixed.csv) · [区间评价](results/review/interval_metrics.csv) · [完整搜索](results/point/poa/fixed/trace.csv) · [预测工具](predict.py)\n"
        )
        (DIR / "实验报告.md").write_text("\n".join(self.parts), encoding="utf-8")
        self.doc.save(OUT / (NAME + ".docx"))


def first(r):
    r.page("爆破块度 X50 典型值的两阶段预测")
    r.note(
        "采用论文原版 POA 与单调 XGBoost 预测方案二的典型值。主模型在固定测试集上 R² 为 0.9518，20 次分组五折为 0.8882。固定测试集已查看过，建议优先报告重复验证。"
    )
    r.p(
        "本次改变的是预测目标。将输入完全一致的观测先取均值，再在每个数据子集内部单独平滑。点预测针对这种批内典型值。原始结果全部保留，用于检验同一预测对实际观测的误差。"
    )
    r.h("固定划分与分组验证")
    rows = []
    for k, desc in [("poa", "论文方法"), ("mixed", "混合标签")]:
        for design, role, label in [
            ("fixed", "train", "固定训练"),
            ("fixed", "test", "固定测试"),
            ("cv", "test", "3 次分组五折"),
            ("five20", "test", "20 次分组五折"),
        ]:
            a = point(k, design, role)
            rows.append([desc, label, int(a.N), *trip(a)])
    r.table(
        ["模型", "评价集合", "条目数", "RMSE (m)", "MAE (m)", "R²"],
        rows,
        [3.1, 4.0, 2.1, 3, 2.9, 2],
        (1, 3, 5),
        left=(0, 1),
    )
    r.small(
        "三次五折用于对齐论文的验证规模，20 次五折包含前 3 次。各次预测合并计分，独立工况始终是 98 组。"
    )
    r.fig(
        "01-point",
        "图 1　两种训练标签的固定划分结果。横纵坐标等比例，参考值是各集合内部计算的典型值。",
    )
    r.h("如何理解 0.9720")
    r.p(
        "混合模型用 70% 典型值和 30% 原始工况均值训练同一个 XGBoost 模型。该比例来自上轮方案二，标签混合是本轮扩展。它在固定测试表现更好，在重复验证中未超过主模型。"
    )
    r.note(
        "改按 20 组未平滑的实测均值计分，主模型和混合模型的测试 R² 分别为 0.8662 和 0.9002。论文原始目标和本次典型值的分数不宜直接比较。",
        True,
    )

    a = point("poa", "cv", target="events")
    r.p(
        f"同一主模型在三次五折中直接对照 330 条单次实测，RMSE 为 {f(a.rmse)} m、MAE 为 {f(a.mae)} m、R² 为 {f(a.r2, 4)}。这些预测来自 110 条历史实测的重复验证。"
    )
    r.page("从 110 条实测到 98 个工况")
    r.h("保留观测，单独记录派生标签")
    r.p(
        "七项原始输入全部一致才合并。90 个工况只有一次观测，8 个重复工况含 20 次观测，其中 7 组有不同输出，最大极差 0.16 m。保留成员编号、次数、每次原值与工况均值。没有把高误差记录当作错值剔除。"
    )
    r.p(
        "方案二按相同 E 枚举三个不同工况的组合。先将每项组均值截在组合中位数 ±0.10 m 内。用其余六项原始输入的尺度化距离定义邻接权重，再求解 (I + 9L)u = y，其中 L 为组合内图拉普拉斯矩阵。每个工况对所有含自身的组合结果取平均。只有两组时用二元组合，单组保持原值。"
    )
    r.small(
        "六项距离尺度按 S/B、H/B、B/D、T/B、Pf、Xb 的顺序取 0.20、1.50、8.0、0.60、0.20、0.30。组合大小 m，权重为 1 / [m × √(1 + 距离平方)]。0.10 m 约束组合内截尾，最终的标签改动可超过该值。"
    )
    r.fig(
        "02-adjustment",
        "图 2　全量重训使用的标签。橙色标识改动超过 0.10 m 的四组。右图括号为同一 E 的工况数。",
    )
    a = pd.read_csv(OUT / "dispersion.csv")
    rows = []
    for k, s in [
        ("fixed_train", "固定训练"),
        ("fixed_test", "固定测试"),
        ("full", "全量重训"),
    ]:
        b = a[a.scope == k].set_index("label")
        t = b.loc["typical"]
        o = b.loc["means"]
        rows.append(
            [
                s,
                int(t.N),
                f(o.within_E_sd),
                f(t.within_E_sd),
                pc(1 - t.within_E_sd / o.within_E_sd),
                f(t.mean_shift),
                f(t.max_shift),
            ]
        )
    r.table(
        ["范围", "工况", "原组内 SD", "新组内 SD", "降幅", "平均改动", "最大改动"],
        rows,
        [3, 1.6, 2.7, 2.7, 2.3, 2.5, 2.5],
        (2,),
    )
    r.small(
        "SD 为同一 E 内的合并标准差。改动为绝对值，单位均为 m。全量工况的总体样本标准差从 0.19180 降至 0.16881 m。"
    )
    r.h("划分与信息隔离")
    r.p(
        "将 T/B 与 B/D 相乘得到 T/D。六输入的最大方差膨胀因子由 4.23 降到 1.79。主模型仅在聚类前对输入做 Z-score 标准化。Ward 聚类取 2 簇时有 91 组同属一簇，3 至 10 簇中 9 簇的轮廓系数最高，为 0.4125。"
    )
    r.note(
        "每个内外层都先划分，再分别重算标签。验证标签只用于对应评分。不同批次的同一工况可以有不同典型值。全量处理表不能作为交叉验证前的统一标签表。",
        True,
    )

    r.page("原版鹈鹕优化与两阶段选参")
    r.h("先验约束 XGBoost")
    r.p(
        "点模型使用 S/B、H/B、T/D、Pf、Xb、E。按此顺序设置约束 (0, 0, 0, −1, +1, 0)。采用平方误差损失与直方图分裂，保持其他输入不变时，Pf 增大预测不增，Xb 增大预测不减。编号、来源、簇号和目标统计量不输入模型。"
    )
    r.p(
        "按论文式 (7) 至 (9) 在单位立方体编码，等宽离散化。6 个经验点和 6 个随机点构成初始种群。每轮先随机选猎物作全局探索，再按已评价预算线性缩小局部搜索半径，只接受适应度下降的移动。重复提议调用缓存，连续 200 次重复后随机补点，评价 240 个不同组合。"
    )
    r.h("原文表 2 的离散空间与本轮选中的参数")
    rows = []
    for name, label in [
        ("max_depth", "最大树深"),
        ("learning_rate", "学习率"),
        ("min_child_weight", "最小子节点权重"),
        ("reg_lambda", "L2 正则"),
        ("reg_alpha", "L1 正则"),
        ("gamma", "最小损失下降 γ"),
        ("n_estimators", "树数"),
    ]:
        from .pelican import SPACE

        rows.append(
            [label, " / ".join(f"{v:g}" for v in SPACE[name])]
            + [
                f"{config(where(t, k) / 'best.json')['params'][name]:g}"
                for t, k in [("fixed", "poa"), ("fixed", "mixed"), ("full", "poa")]
            ]
        )
    r.table(
        ["参数", "候选取值", "主模型 78", "混合 78", "主模型 98"],
        rows,
        [4.3, 6.2, 2.5, 2, 2.4],
        left=(0, 1),
        font=9.1,
        line=15,
    )
    r.fig(
        "03-search",
        "图 3　固定训练集内层寻优。灰点为已评价配置，折线为当前最低分，竖线为初始采样终点。",
    )
    r.p(
        "每一配置分别计算三轮完整五折的折外 RMSE，三值算术平均用于选参。固定划分主模型第 225 个配置取得 0.078740 m。把 234 个内层预测合并后计算的 RMSE 为 0.079310 m，平方根与平均的运算顺序不同。"
    )
    r.note(
        "在每个外层训练集单独运行 POA 和 TPE。内层训练折重新拟合已选参数的点模型、生成残差和扰动副本。固定留出与外层验证标签均不参加该次调参。"
    )

    r.page("六个模型对照与特征消融")
    r.p(
        "表中前七行采用论文表 3 的方法。除默认 XGBoost 外，这七行均用原版 POA 搜索 240 个不同配置。原文未列对照模型的完整搜索空间，本次候选和初始值已保存。各行用同一批典型值评分。"
    )
    rows = []
    for k in [
        "poa",
        "default",
        "rf",
        "bp",
        "svr",
        "cat",
        "lgb",
        "seven",
        "nobd",
        "free",
        "diverse",
        "paper",
        "mean_e",
        "typical_e",
        "v2",
    ]:
        rows.append([POINT[k], *trip(point(k)), *trip(point(k, "cv"))])
    r.table(
        [
            "模型或改动",
            "留出 RMSE",
            "留出 MAE",
            "留出 R²",
            "五折 RMSE",
            "五折 MAE",
            "五折 R²",
        ],
        rows,
        [4.6, 2.4, 2.25, 1.9, 2.45, 2.25, 1.9],
        (0, 14),
        font=8.6,
        line=15.5,
    )
    r.small(
        "误差单位 m。五折为三轮合并。默认 XGBoost 采用 100 棵树，无先验。去 B/D 保留 T/B。上轮融合单独列出，不属于论文六个对照。"
    )
    r.h("哪些改动更稳定")
    r.p(
        "主模型的三项指标在六个对照中都更好。按编号前缀成组重采样，主模型减默认模型的 RMSE 差约 −2.73 mm，95% 分位范围为 −6.69 至 +1.12 mm。相较 POA-CatBoost，差值范围也跨过 0，现有样本不足以证明两项优势都能稳定复现。"
    )
    r.p(
        "与七输入和剔除 B/D 相比，主模型五折 RMSE 分别降低 2.91 和 3.16 mm。约束版相对无约束版五折 RMSE 增加 0.18 mm，区间跨 0。单调约束最明确的收益是响应方向。"
    )
    a = point("poa", "cv")
    b = point("typical_e", "cv")
    r.p(
        f"只取同 E 训练典型值的均值，三次五折 R² 已达 {f(b.r2, 4)}。加入其他变量并使用论文模型后，均方误差再降低 {pc(1 - a.mse / b.mse)}。按 E 均衡三折时，该简单基准 R² 为 {f(point('typical_e', 'balanced').r2, 4)}，略高于主模型。"
    )
    r.h("区分标签处理与模型更换")
    rows = []
    for k in ["means", "poa", "mixed", "dual", "resp_mixed"]:
        rows.append(
            [
                POINT[k],
                f(point(k).r2, 4),
                f(point(k, target="means").r2, 4),
                f(point(k, "cv").r2, 4),
                f(point(k, "cv", target="means").r2, 4),
            ]
        )
    r.table(
        ["训练方案", "留出典型值 R²", "留出均值 R²", "五折典型值 R²", "五折均值 R²"],
        rows,
        [5.2, 3.1, 2.8, 3.1, 2.8],
        (1,),
        font=8.9,
    )
    r.small(
        "双模型预测加权把纯典型值模型与实测均值模型的输出按 70% 与 30% 相加。混合标签在训练前加权。两者分别评价。"
    )


def middle(r):
    r.page("单调先验与平坦响应")
    r.p(
        "固定划分中，用训练好的主模型和一组仅去掉约束、其余参数相同的模型做个体条件期望（ICE）检查。在全部 98 个输入上分别扫描 Pf 和 Xb 的观测范围，网格包含全部已见取值和 201 个等距点。"
    )
    r.fig(
        "04-ice",
        "图 4　每条曲线相对本工况最小横坐标处预测的变化。深线为逐点中位数。上排只去掉单调约束，保持其他超参数不变。",
    )
    z = pd.read_csv(OUT / "ice_summary.csv")
    rows = []
    for k, name in [
        ("poa", "主模型"),
        ("mixed", "混合标签"),
        ("free_locked", "同参数无约束"),
        ("free", "重新调参无约束"),
    ]:
        s = z[z.method == k].set_index("input")
        rows.append(
            [name]
            + [
                v
                for key in ["pf", "x_b"]
                for v in (
                    int(s.loc[key, "flat"]),
                    int(s.loc[key, "over5mm"]),
                    f(s.loc[key, "max_reversal"] * 1000, 2),
                )
            ]
        )
    r.table(
        [
            "固定训练",
            "Pf 平坦",
            "反向 >5",
            "最大反向",
            "Xb 平坦",
            "反向 >5",
            "最大反向",
        ],
        rows,
        [4.4, 1.9, 2, 2.4, 2, 2, 2.4],
        (0,),
        font=8.8,
    )
    r.small(
        "平坦和反向列给出曲线数。最大反向为沿输入增大方向、违背约束的最大累计变化，单位 mm。"
    )
    r.h("增加响应要求会损失多少精度")
    r.p(
        "从每个训练折已访问的 240 个候选中，优先保留在更多训练行上两项变化跨度都至少达到 1 mm 的解，再以原始内层目标排序。1 mm 仅是排除近乎平坦曲线的检查阈值。用混合标签实施后，固定测试 R² 从 0.9720 降至 0.9641，三次分组五折从 0.8745 降至 0.8737。"
    )
    r.note(
        "全量训练后，主模型的树没有使用 Pf，混合标签模型有 76 条 Pf 曲线平坦。附加响应筛选只用于敏感性分析。曲线出现变化无法证明真实因果作用。",
        True,
    )

    r.page("残差分位数与尺度修正")
    r.h("固定点预测后重新估计误差分布")
    r.p(
        "以训练残差 e = y − μ(x) 为第二阶段目标。典型值模型用平滑值计算残差，单次实测模型沿用同一个 μ(x)，把每条原始观测的偏差作为目标。将两种分布分别训练、调参和验证，点预测保持不变。"
    )
    r.p(
        "按式 (10) 标准化，s(x) = max[μ(x), 0.02] 的 β 次方，z = e / s(x)。增强时复制两份，对前五个机理输入独立乘以 0.98 至 1.02 的均匀扰动，E 不变。副本沿用原始目标并重新预测、重算残差。每条权重为 1/3，叶内最小样本数乘以 3。"
    )
    r.p(
        "每个分位水平单独拟合 LightGBM 分位数损失。解释变量为前五个机理输入的自然对数、E 与 μ(x)。将输出向未增强的标准化残差经验分位数收缩，按 s(x) 恢复尺度，再将 19 项升序重排。"
    )
    r.note(
        "Qτ = max{0, μ + q(0.50) + κ × (qτ − q(0.50))}。q(0.50) 表示已排序残差的中位数。尺度修正围绕它展开，分布中位数不必等于点预测。"
    )
    r.h("区间模型的搜索空间与最优参数")
    a = rd("interval_parameters")
    rows = []
    for key, lab, choices in [
        ("max_depth", "树深", "1 / 2 / 3"),
        ("iterations", "轮数", "60 / 120 / 200"),
        ("learning_rate", "学习率", "0.03 / 0.05 / 0.08"),
        ("minimum", "叶内下限", "6 / 10 / 15 / 20"),
        ("lambda_l2", "L2", "0 / 1 / 5 / 20"),
        ("beta", "β", "0 / 0.5"),
        ("jitter", "扰动幅度", "0 / ±2%"),
        ("omega", "收缩 ω", "0 / 0.25 / 0.5"),
        ("kappa", "修正 κ", "0.75 / 1 / 1.25 / 1.5 / 2 / 2.5 / 3 / 4"),
    ]:
        vals = []
        for task, k in [
            ("fixed", "rq"),
            ("full", "rq"),
            ("fixed", "actual"),
            ("full", "actual"),
        ]:
            v = a.loc[(a.task == task) & (a.method == k), key].iloc[0]
            vals.append(("±2%" if v else "0") if key == "jitter" else f"{v:g}")
        rows.append([lab, choices, *vals])
    r.table(
        ["参数", "候选值", "典型 78", "典型 98", "单次 89", "单次 110"],
        rows,
        [2.4, 6.8, 2, 2, 2, 2.1],
        (8,),
        left=(0, 1),
        font=8.6,
        line=15.3,
    )
    r.small(
        "78 和 98 为训练工况数，89 和 110 为对应的原始记录数。TPE 每次评价 32 个不同配置，前 10 个为初始采样。每个配置在 8 个 κ 中按三次五折 WIS 最小选择。"
    )
    r.h("分布构造与评价")
    r.p(
        "本次采用 1%、2.5%、5%、7.5%、10%、15%、20%、30%、40%、50% 与其余镜像分位。相邻节点之间线性插值，外侧按两端相邻分位点确定指数尾部，尾部尺度下限取 0.1 mm。负值处累计概率为 0，重复节点取右连续值。"
    )
    r.p(
        "WIS 以 0.5 倍中位数绝对误差和四档加权区间评分之和除以 4.5。区间越宽、落到区间外越远，评分越高。CRPS 对预测累积分布与实际阶跃函数之差的平方分段积分。0.20 m 处的概率误差平方为 Brier 分数。三者都以较低为优。"
    )

    r.page("区间覆盖与实测波动")
    r.p(
        "目标覆盖 80% 时取第 10 与第 90 百分位作为端点，其余水平按等尾分位数取值。PICP 表示落入闭区间的比例，MPIW 表示平均区间宽度。测试集只有 20 组，1 组即对应 5 个百分点。"
    )
    r.fig(
        "05-intervals",
        "图 5　20 个留出工况按主模型点预测从小到大排序。区间和橙色菱形都对应批内典型值，绿色叉为未改均值。",
    )
    rows = []
    for k in [80, 85, 90, 95]:
        vals = [str(k) + "%"]
        for design, role in [
            ("fixed", "test"),
            ("inner", "validation"),
            ("cv", "test"),
            ("five20", "test"),
        ]:
            a = interval(design=design, role=role)
            vals.extend([pc(a["picp" + str(k)]), f(a["mpiw" + str(k)], 4)])
        rows.append(vals)
    r.table(
        ["目标", "测试", "宽度", "内层", "宽度", "三轮", "宽度", "20 轮", "宽度"],
        rows,
        [1.45, 2.1, 1.85, 1.95, 1.85, 1.95, 1.85, 1.95, 1.85],
        (0,),
        font=8.6,
    )
    r.small(
        "四列宽度均为 m。内层是固定训练集的选参验证，三轮和 20 轮是重新寻优后的外层分组五折。"
    )
    r.h("区间能否直接用于一次爆破")
    rows = []
    for k, target, label in [
        ("rq", "typical", "典型区间对典型值"),
        ("rq", "events", "典型区间对实测"),
        ("actual", "events", "单次区间对实测"),
        ("events", "events", "全程用单次实测"),
        ("direct_events", "events", "直接分位数对实测"),
    ]:
        a = interval(k, target)
        rows.append([label, int(a.N), *qline(a)])
    r.table(
        ["三轮五折", "N", "PICP 80%", "MPIW", "WIS", "CRPS", "Brier"],
        rows,
        [4.6, 1.3, 2.4, 2.2, 2.2, 2.2, 2.2],
        (0, 2),
        font=8.9,
    )
    r.note(
        "典型值区间对 330 次折外实测仅覆盖 76.36%。固定点预测后，另用单次残差校准，覆盖提高到 83.33%，平均宽度从 0.13555 增到 0.18392 m。实测风险请使用 event 列。"
    )

    r.page("区间消融与超限概率")
    r.h("尺度修正对覆盖的影响最大")
    b = rd("bootstrap")
    rows = []
    for k, v in [
        ("rq", "complete"),
        ("rq", "no_scale"),
        ("rq", "no_augmentation"),
        ("rq", "no_shrink"),
        ("rq", "no_correction"),
        ("direct", "complete"),
    ]:
        a = interval(k, variant=v)
        name = VARIANT[v] if k == "rq" else "直接分位数"
        diff = "—"
        if v != "complete" or k == "direct":
            key = v if k == "rq" else "direct"
            s = b[
                (b.scope == "interval")
                & (b["first"] == key)
                & (b["second"] == "rq")
                & (b.cluster == "source")
                & (b.metric == "wis")
            ].iloc[0]
            diff = (
                f"{1000 * s.observed:+.2f}  [{1000 * s.low:+.2f}, {1000 * s.high:+.2f}]"
            )
        rows.append([name, pc(a.picp80), f(a.mpiw80), f(a.wis), diff])
    r.table(
        ["处理", "覆盖率", "宽度 (m)", "WIS (m)", "WIS 差值及 95% 范围 (mm)"],
        rows,
        [3.7, 2.35, 2.3, 2.4, 6.4],
        (0,),
        font=9.1,
    )
    r.small(
        "三次五折典型值。差值为该行减完整模型。保留其他参数关闭一项，直接分位数独立调参。按 10 个编号前缀整组重采样 50,000 次，范围是现有预测构成变化下的 2.5% 至 97.5% 分位。"
    )
    r.p(
        "15 个外层训练集中，κ 有 10 次取 4、5 次取 3。增强在 10 折中被选中。关闭增强后 WIS 变化很小且区间跨零，不能据此宣称增强提高了精度。关闭尺度修正使 80% 覆盖下降 50 个百分点。"
    )
    r.fig(
        "06-reliability",
        "图 6　三次分组五折。虚线表示预测和实际相等。右图数字为各概率档内预测次数，重复轮次并非独立样本。",
    )
    r.h("0.20 m 超限概率")
    r.p(
        "主模型典型值的 Brier 为 0.07533，使用每折训练超限频率的基准为 0.25605。单次实测区间对应的 Brier 为 0.08156，基准为 0.25119。典型值在 [0.2, 0.4) 概率档平均预测 29.79%，实际仅 11.24%。"
    )
    r.note(
        "中间概率档的样本很少。典型值的 [0.6, 0.8) 档仅 2 次，单次实测该档仅 5 次。总体 Brier 较低并不表示每档概率均校准良好。",
        True,
    )


def last(r, partial):
    r.page("误差集中在哪里")
    r.h("不同验证条件下的主模型")
    rows = []
    for key in ["fixed", "cv", "five20", "balanced", "near", "source", "elastic"]:
        a = point(design=key)
        b = point(design=key, target="means")
        c = interval(design=key)
        rows.append(
            [
                SCHEME[key],
                int(a.N),
                f(a.rmse),
                f(a.r2, 4),
                f(b.r2, 4),
                pc(c.picp80),
                f(c.mpiw80),
            ]
        )
    r.table(
        [
            "评价条件",
            "条目数",
            "典型 RMSE",
            "典型 R²",
            "均值 R²",
            "覆盖 80%",
            "宽度 (m)",
        ],
        rows,
        [4, 1.6, 2.5, 2, 2, 2.2, 2.1],
        (2,),
        font=8.8,
    )
    r.small(
        "RMSE 和区间针对典型值。均衡三折尽量均分相同 E 工况。最后两行将整个编号前缀或 E 水平作为未见组留出。"
    )
    r.p(
        "相近工况检验中，七项输入的较大值与较小值之比都不超过 1.05 的工况共有 14 对，固定划分中有 6 对分处训练和测试两侧。将相连工况组成 84 个分组，内外层按组拆分，外层做五次五折。"
    )
    r.p(
        "编号前缀共 10 个，E 共 9 种，其中 Rc 和 Ru 共用 45 GPa。原表没有核实的矿山字段，两种留出只能近似检查来源迁移。按 E 留出时，R² 低于 0，说明误差超过以整批参考均值作常数预测的误差。"
    )
    r.fig(
        "07-cases",
        "图 7　三次五折中典型值 MAE 最高的八组。横线连接同一组在不同折内得到的典型值范围。",
    )
    r.h("批次构成改变了参考值")
    r.p(
        "Db2 的原始值为 0.760 m，三轮验证中参考值为 0.500、0.572、0.671 m，点预测在 0.348 至 0.375 m 之间。平滑降低了极端记录的权重，也使评估目标随相邻工况变化。大偏差同时包含预测误差与批次差异。"
    )
    r.p(
        "三次五折中，同一验证批内同 E 只有 1 组、2 组和至少 3 组时，典型值 RMSE 分别为 0.06448、0.10150 和 0.04148 m。三组构成不同，不能据此断定增加样本必然带来相同幅度的改善。"
    )
    r.note(
        "优先复核 Db2、Db4、Rc6 和 Rc5 的测量记录及现场差异。没有原始证据时保留原值。新来源需收集本地观测并单独验证覆盖率。",
        True,
    )

    r.page("更换划分与更换随机种子")
    r.h("200 次固定配额重划分")
    r.p(
        "保持九簇测试名额不变，分别用 91000 至 91199 重新抽取 20 个测试工况。每次从头构造训练与验证标签，两种训练目标分别重新运行 POA。下表所有方法均以同一批典型值评分。"
    )
    if not partial:
        s = pd.read_csv(OUT / "resplit/summary.csv")
        rows = []
        for k in ["poa", "mixed", "v2"]:
            sub = s[(s.target == "typical") & (s.method == k)].set_index("metric")
            y = sub.loc["r2"]
            rows.append(
                [
                    POINT[k],
                    f(y.fixed, 4),
                    f(y.p10, 4),
                    f(y["median"], 4),
                    f(y.p90, 4),
                    f(sub.loc["rmse", "median"]),
                    f"{int(y.at_least_as_good)}/200",
                ]
            )
        r.table(
            ["模型", "固定 R²", "P10", "中位 R²", "P90", "中位 RMSE", "达到固定 R²"],
            rows,
            [4, 2, 1.8, 2.1, 1.8, 2.6, 2.7],
            (0,),
            font=8.7,
        )
        r.fig(
            "08-resplit",
            "图 8　左图各点为单次划分，横线是第 10 至 90 百分位，橙色菱形是固定划分。右图横线为组内中位误差。",
        )
        c = pd.read_csv(OUT / "resplit/scores.csv")
        h = c[(c.method == "poa") & (c.target == "typical") & (c.seed != 42)]
        a = h[h.high == 0]
        b = h[h.high > 0]
        r.p(
            f"200 次划分中有 {len(a)} 次没有原始均值超过 0.70 m 的工况，主模型的典型值 RMSE 中位数为 {f(a.rmse.median())} m。其余 {len(b)} 次为 {f(b.rmse.median())} m。划分间反复使用相同观测，这些分布描述敏感性。"
        )
    r.h("固定训练集，复核原版与改进 POA")
    b = pd.read_csv(OUT / "stability/summary.csv")
    rows = []
    for kind in ["poa", "mixed"]:
        for method, title in [("POA", "原版"), ("Diverse", "改进")]:
            a = b[(b.task == "fixed") & (b.kind == kind) & (b.method == method)].iloc[0]
            rows.append(
                [
                    ("典型值" if kind == "poa" else "混合标签") + " · " + title,
                    f"{int(a.hits)}/40",
                    f(a.regret_mm, 3),
                    f(a.r250, 4),
                    f(a.r210, 4) + " 至 " + f(a.r290, 4),
                    int(a.pf_flat_all),
                ]
            )
    r.table(
        [
            "目标与算法",
            "网格命中",
            "平均差 mm",
            "R² 中位",
            "测试 R² 的 P10 至 P90",
            "Pf 全平",
        ],
        rows,
        [4.0, 2, 2.4, 2.15, 4.75, 1.8],
        font=8.6,
    )
    r.small(
        "平均差为本次赢家与内层 8192 组合最优的 RMSE 差。Pf 全平统计 40 次中所有训练工况单耗曲线都平坦的次数。"
    )
    r.p(
        "改进版遇到重复位置时优先从前三个解中选一个改变一维，再用 Sobol 序列补点。内层命中率较高，固定测试中位 R² 未随之提高。各次保留原搜索结果，未用测试表现另选随机种子。"
    )

    r.page("20 个固定测试工况逐项复核")
    r.p(
        "按原工况编号排列，长度单位为 m。主模型的误差等于点预测减批内典型值，正值表示高估。末两列均为主模型典型值分布的分位点。En1 与 En2 输入相同，按组均值计一次。"
    )
    z = rd("point_fixed").query("role=='test'").sort_values("group")
    tab = rd("interval_fixed")
    q = tab[
        (tab.role == "test") & (tab.target == "typical") & (tab.method == "rq")
    ].set_index("group")
    rows = []
    for _, a in z.iterrows():
        b = q.loc[a.group]
        rows.append(
            [
                a.members.replace("|", " / "),
                *[f(k, 4) for k in [a.y, a.typical, a.poa, a.mixed]],
                f"{a.poa - a.typical:+.4f}",
                f(b.q100, 4),
                f(b.q900, 4),
            ]
        )
    r.table(
        [
            "编号",
            "原始均值",
            "典型值",
            "主预测",
            "混合预测",
            "主误差",
            "下界 80%",
            "上界 80%",
        ],
        rows,
        [3, 2.1, 1.95, 1.95, 2.2, 2.1, 2.2, 2.2],
        tuple(i for i, row in enumerate(rows) if row[0] in ["Db4", "Rc7"]),
        font=8.8,
        line=16,
    )
    r.h("误差最大的两种情形")
    r.p(
        "主模型对典型值的最大绝对误差出现在 Rc7，为 0.06899 m。按未改均值计，Db4 偏差最大。实测为 0.55 m，测试典型值为 0.43338 m，点预测为 0.37070 m。选择参考值会显著改变结论。"
    )
    r.p(
        "固定测试 20 组中，主模型有 19 组在典型值 ±20% 范围内，混合模型有 20 组。固定测试未平滑均值为 0.09 至 0.64 m。原论文描述的测试区间为 0.08 至 0.56 m，本项目无法据此还原原文每个样本编号。"
    )
    r.note(
        "固定测试是同一历史数据的回放。原论文报告的 0.9325 属于原文的实测均值目标与原文划分，不作为本次结果的同条件基线。",
        True,
    )

    r.page("模型选择与复现实验")
    r.h("使用哪个版本")
    r.table(
        ["需求", "模型与输出", "解释"],
        [
            ["按论文研究典型值", "poa · typical", "原版 POA 选参，默认模型"],
            ["比较加权训练", "mixed · typical", "70% 典型值与 30% 原始均值"],
            ["研究约束变量响应", "response · typical", "混合标签加训练集响应筛选"],
            ["估计单次波动", "任一模型 · event", "单次残差另行校准的区间和概率"],
            ["核对固定结果", "fixed", "仅 78 组拟合，留出 20 组"],
            ["对新输入预测", "full", "98 组全量重训，无独立留出成绩"],
        ],
        [5.3, 4.6, 7.3],
        (0,),
        font=9.2,
        left=(0, 1, 2),
    )
    r.p(
        "默认加载 98 组全量模型。主模型训练拟合的 RMSE、MAE 和 R² 分别为 0.02100 m、0.01475 m 和 0.9844。该版本不能用于复算固定 20 组测试。预测工具只读取 7 列输入和可选编号，不需要提供 X50。"
    )
    r.h("原文与本次实现的边界")
    r.p(
        "按原文第 1 至 3 节实施输入构造、分层原则、POA 离散编码和预算、单调约束、残差分位数、尺度修正与区间指标。主要改动是把工况均值切换为方案二典型值，同时保留未平滑训练及单次实测对照。"
    )
    r.p(
        "原文未给出测试编号、初始六组参数、对照模型搜索空间、全部分位水平或指数尾部尺度。本次沿用项目种子 42 和六个经验点。POA 种子 20260，内层五折 8040 至 8042，外层五折 612071 至 612090，按 E 均衡三折 240901 至 240920，相近工况五折 43921 至 43925，TPE 种子 48160。"
    )
    r.small(
        "直接分位数模型以五个机理输入的对数和 E 为特征，不输入点预测。树参数搜索 32 个不同配置，κ 固定为 1，无增强和收缩。个别离散候选重复时重新提议。按原始记录的对照按完整输入分组拆分，同组记录不会跨折。"
    )
    r.h("交付内容与运行环境")
    r.p(
        "复核表保留固定划分、训练与折外预测、单次实测校准、19 个分位点、完整超参数与逐折结果。实验目录同时保存搜索轨迹、标签变动、八幅图、运行脚本和校验程序。通过 README 可执行离线预测、复核或重新训练。"
    )
    bp = config(OUT / "point/bp/config.json")
    boot = config(OUT / "review/bootstrap.json")
    rate = (
        pd.read_csv(OUT / "inference.csv")
        .query("stage=='full' and method=='poa'")
        .median_ms.item()
    )

    def device(meta, key):
        return (
            "CPU"
            if meta["device"] == "cpu"
            else str(meta[key]) + " 号 " + meta["name"].removeprefix("NVIDIA GeForce ")
        )

    r.p(
        f"树模型单线程拟合，CPU 多进程并行。POA-BPNN 的候选网络由 {device(bp, 'visible')} 训练，以 CPU 回放核对。最终配对重采样使用 {device(boot, 'gpu')}。主模型加载后完成 98 行点预测和两套区间的中位耗时为 {rate:.2f} ms。"
    )
    r.p(
        "上轮融合模型在 20 次五折的典型值 R² 为 0.9070，高于本轮主模型的 0.8882。本轮保留论文结构、方向约束和两类区间，便于核对各步骤的作用。"
    )
    r.note(
        "推荐引用三次分组五折的典型值与单次实测结果，并把 20 次五折和原固定划分作为稳定性补充。跨来源表现较弱，实测条件变更后应重新检验。"
    )


def build(partial):
    r = Report()
    first(r)
    middle(r)
    last(r, partial)
    if partial:
        r.doc.save(DIR.parent / ".cache" / "report-draft.docx")
    else:
        r.save()
    print("sections", r.count)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--partial", action="store_true")
    build(pa.parse_args().partial)
