"""Two editable manuscript pages. Use the same result frames as the full report."""

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from poa_typical import document as layout

from .common import HERE, OUT
from .display import (
    AUX,
    DIST,
    MODELS,
    POINTS,
    STANDALONE,
    f,
    interval,
    pc,
    point,
    qtrip,
    read,
    trip,
)
from .document import paired_text, pairing, row, wins

NAME = "X50论文对比表"
LABEL = {
    "batch": "批量融合模型",
    "poa": "POA-XGBoost",
    "no_local": "去局部回归",
    "no_tree": "同 E 有支持时去树",
    "no_batch": "去批内变换",
    "project_poa": "POA-XGBoost 加批内变换",
    "equal": "五模型等权",
    "joint_v2_material_raw": "原均值材料回归",
    "stack": "内层非负组合",
}
DISTRIBUTION = {
    "direct": "直接分位数 LightGBM",
    "direct_cal": "直接法加尺度校准",
    "rq": "POA-XGBoost 残差法",
    "batch": "批量融合残差法",
}
AUXILIARY = {
    "batch": "完整模型",
    "no_scale": "无残差标准化（β = 0）",
    "no_augmentation": "无数据增强",
    "no_shrink": "无分位数收缩（ω = 0）",
    "no_correction": "无尺度修正（κ = 1）",
}


def line(parent, box, edges):
    container = OxmlElement("w:" + box)
    for direction, value in edges.items():
        border = OxmlElement("w:" + direction)
        for name, text in (
            ("val", "single"),
            ("sz", str(value)),
            ("color", "20252B"),
            ("space", "0"),
        ):
            border.set(qn("w:" + name), text)
        container.append(border)
    parent.append(container)


class Manuscript(layout.Report):
    def __init__(self):
        super().__init__()
        section = self.doc.sections[0]
        section.header.paragraphs[0].clear()
        a = section.footer.paragraphs[0]
        a.runs[0].text = "爆破块度 X50 典型值与区间预测"
        section.top_margin = Cm(1.65)
        self.doc.core_properties.title = "爆破块度 X50 典型值与区间预测对比表"
        self.parts = [
            "# 爆破块度 X50 典型值与区间预测对比表\n",
            f"[Word 三线表](results/{NAME}.docx) · [PDF](results/{NAME}.pdf) · [详细实验](对比实验报告.md)\n",
        ]

    def heading(self, text):
        p = layout.rect(self.doc.add_paragraph(), 0, 6, 24)
        p.paragraph_format.page_break_before = self.count > 0
        self.count += 1
        layout.runtext(p, text, 14.5, "151C21", True)
        self.parts.append(f"## {text}\n")

    def par(self, text, small=False):
        p = layout.rect(self.doc.add_paragraph(), 3, 4, 14 if small else 16.5)
        if not small:
            p.paragraph_format.first_line_indent = Cm(0.73)
        layout.runtext(p, text, 9 if small else 10.3, "40474C" if small else "1A2126")
        self.parts.append(text + "\n")

    def tab(self, caption, head, rows, widths):
        p = layout.rect(self.doc.add_paragraph(), 6, 4, 17)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        layout.runtext(p, caption, 10.5, "151C21", True)
        self.parts.append(f"### {caption}\n")
        self.table(head, rows, widths, font=9.1, line=14.75)
        t = self.doc.tables[-1]
        line(t._tbl.tblPr, "tblBorders", {"top": 10, "bottom": 10})
        for i, x in enumerate(t.rows):
            for j, cell in enumerate(x.cells):
                pr = cell._tc.get_or_add_tcPr()
                for item in pr.findall(qn("w:shd")):
                    pr.remove(item)
                if i == 0:
                    line(pr, "tcBorders", {"bottom": 5})
                for run in cell.paragraphs[0].runs:
                    run.font.color.rgb = RGBColor.from_string("151C21")
                    run.font.name = "Liberation Serif"
                    run.font.size = Pt(9.1 if i else 9.0)

    def save(self):
        self.doc.save(OUT / (NAME + ".docx"))
        (HERE / "论文对比表.md").write_text("\n".join(self.parts), encoding="utf8")


def point_page(d):
    d.heading("3.1　爆破块度典型值预测精度对比")
    d.par(
        "按七项输入完全一致合并 110 条实测，共得到 98 个工况。先划分工况，再在训练与验证子集内分别构造典型值。外层重复 40 次分组五折，汇总 3,920 条折外预测计算指标。每个外层训练集内用三次五折寻优。"
    )
    methods = ["batch", "poa", *POINTS[:-2], *STANDALONE]
    rows = [
        [LABEL.get(m, MODELS[m]), *trip(point(m, "fixed")), *trip(point(m))]
        for m in methods
    ]
    d.tab(
        "表 3　不同模型的 X50 典型值预测结果",
        [
            "模型",
            "测试 RMSE",
            "测试 MAE",
            "测试 R²",
            "折外 RMSE",
            "折外 MAE",
            "折外 R²",
        ],
        rows,
        [4.4, 2.4, 2.3, 1.88, 2.4, 2.3, 1.88],
    )
    d.par(
        "注　RMSE 和 MAE 单位均为 m。测试列为固定的 78 组训练、20 组留出结果。折外列为 40 次分组五折合并结果。除默认 XGBoost 外，各模型在每个训练集内用鹈鹕优化算法（POA）搜索 240 组不同配置。末三行为独立 XGBoost 重新寻优后的消融。",
        True,
    )
    b = point("batch")
    a = point("poa")
    _, lo, hi = pairing("point", "poa")
    d.par(
        f"与先验约束 POA-XGBoost 相比，批量融合模型的折外 RMSE 下降 {pc(1 - b.rmse / a.rmse)}，MAE 下降 {pc(1 - b.mae / a.mae)}，R² 由 {f(a.r2, 4)} 提高至 {f(b.r2, 4)}。在 40 次五折中有 {wins('poa')} 次 RMSE 较低。按编号前缀成组重采样，RMSE 减少量的 95% 经验范围为 {f(lo * 1000, 2)} 至 {f(hi * 1000, 2)} mm。"
    )
    methods = [
        "batch",
        "project_poa",
        "no_local",
        "no_batch",
        "no_tree",
        "joint_v2_material_raw",
        "equal",
        "stack",
    ]
    rows = [
        [LABEL[m], *trip(point(m)), *trip(point(m, target="event"))] for m in methods
    ]
    d.tab(
        "附表 S1　批量融合模型的消融与补充对照",
        [
            "方法",
            "典型 RMSE",
            "典型 MAE",
            "典型 R²",
            "实测 RMSE",
            "实测 MAE",
            "实测 R²",
        ],
        rows,
        [5.32, 2.2, 2.2, 1.85, 2.2, 2.2, 1.85],
    )
    d.par(
        "注　批量融合模型在训练集有相同弹性模量 E 时采用 10% 的树预测和 90% 的局部回归预测，再对同批同 E 的预测作变换。测试时变换只读取输入和预测值。各项消融保持该折已选参数。实测列按每条原始观测计权。",
        True,
    )
    m = point("joint_v2_material_raw")
    d.par(
        f"去掉局部回归后，典型值 RMSE 升至 {f(point('no_local').rmse)} m。原均值材料回归的 RMSE 为 {f(m.rmse)} m，比批量融合模型低 {f(1000 * (b.rmse - m.rmse), 2)} mm，配对差值范围包含零。批量融合模型对单次实测的 R² 为 {f(point('batch', target='event').r2, 4)}。重复划分仍使用相同历史工况，跨来源泛化需要另行验证。"
    )


def interval_page(d):
    d.heading("3.2　区间预测与消融分析")
    d.par(
        "在批量融合点预测的基础上，利用残差分位数回归（RQ-LightGBM）估计 19 个条件分位点。每个训练集用 TPE 搜索 32 组不同配置，以内层加权区间得分（WIS）选择模型及尺度系数。以下结果以典型值为目标。"
    )
    b = interval("batch")
    test = interval("batch", "fixed")
    inner = row(read("interval_inner"), method="batch", target="typical")
    rows = []
    for n in (80, 85, 90, 95):
        p = f"picp{n}"
        w = f"mpiw{n}"
        rows.append(
            [
                str(n) + "%",
                pc(b[p]),
                f(b[w]),
                pc(inner[p]),
                f(inner[w]),
                pc(test[p]),
                f(test[w]),
            ]
        )
    d.tab(
        "表 4　批量融合残差法在四个标称水平下的区间表现",
        [
            "标称水平",
            "折外 PICP",
            "折外 MPIW",
            "内层 PICP",
            "内层 MPIW",
            "测试 PICP",
            "测试 MPIW",
        ],
        rows,
        [2.1, 2.4, 2.65, 2.4, 2.65, 2.4, 2.65],
    )
    d.par(
        "注　PICP 为预测区间覆盖率，MPIW 为平均区间宽度（m）。折外为 40 次分组五折，内层为固定训练集三次五折，测试为固定留出的 20 个工况。内层数据参与选参。",
        True,
    )
    rows = []
    for m in DIST:
        a = interval(m)
        v = row(read("interval_inner"), method=m, target="typical")
        rows.append([DISTRIBUTION[m], *qtrip(a), f(a.crps), pc(v.picp80), f(v.wis)])
    d.tab(
        "表 5　标称覆盖率为 80% 时的区间方法对比",
        [
            "方法",
            "折外 PICP",
            "折外 MPIW",
            "折外 WIS",
            "折外 CRPS",
            "内层 PICP",
            "内层 WIS",
        ],
        rows,
        [4.55, 2.25, 2.38, 2.08, 2.28, 2.2, 2.03],
    )
    d.par(
        "注　直接分位数法固定 κ = 1，附加校准法在相同候选中重选配置及 κ。WIS 同时评价四档区间及中位数，连续分级概率得分（CRPS）评价整个分布。MPIW、WIS 和 CRPS 单位均为 m。",
        True,
    )
    a = interval("rq")
    d.par(
        f"与 POA-XGBoost 残差法相比，批量融合残差法的折外 WIS 下降 {pc(1 - b.wis / a.wis)}，80% 区间平均宽度减少 {f(1000 * (a.mpiw80 - b.mpiw80), 2)} mm，覆盖率由 {pc(a.picp80)} 变为 {pc(b.picp80)}。两者的覆盖率均高于标称水平。"
    )
    rows = []
    for m in AUX:
        z = interval(m)
        rows.append(
            [
                AUXILIARY[m],
                *qtrip(z),
                "—" if m == "batch" else paired_text(pairing("interval", m, "wis"), 3),
            ]
        )
    d.tab(
        "表 6　批量融合残差法的区间消融结果（标称覆盖率 80%）",
        ["方案", "PICP", "MPIW", "WIS", "WIS 差值及 95% 范围 (mm)"],
        rows,
        [5.1, 2.15, 2.25, 2.25, 5.7],
    )
    d.par(
        "注　按折沿用完整模型的获选参数，仅关闭指定环节。差值为消融方案减完整模型。基于 10 个编号前缀进行 50,000 次配对成组重采样。前缀仅为来源代理。",
        True,
    )
    s = interval("batch", target="event")
    d.par(
        f"取消尺度修正后覆盖率降至 {pc(interval('no_correction').picp80)}。关闭数据增强后 WIS 略低，差值的经验范围包含零。以单次实测单独拟合残差时，80% 区间覆盖率为 {pc(s.picp80)}，MPIW 为 {f(s.mpiw80)} m，WIS 为 {f(s.wis)} m。"
    )


if __name__ == "__main__":
    doc = Manuscript()
    point_page(doc)
    interval_page(doc)
    doc.save()
