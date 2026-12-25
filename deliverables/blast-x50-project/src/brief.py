"""Build an editable six-page Chinese experiment brief from the verified tables."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from common import RES

NAVY = "112E43"
TEAL = "086D68"
INK = "314A5A"
GRAY = "4B6373"
ORANGE = "A34B1B"
FILE = RES / "X50实验简报.docx"
S = RES / "summary"
X = RES / "exploratory"


def runfont(r, pt=10.8, color=INK, bold=False):
    r.font.name = "DejaVu Sans"
    r.font.size = Pt(pt)
    r.font.bold = bold
    r.font.color.rgb = RGBColor.from_string(color)
    r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
    return r


def line(p, space=16, before=0, after=0):
    f = p.paragraph_format
    f.line_spacing = Pt(space)
    f.space_before = Pt(before)
    f.space_after = Pt(after)
    return p


def label(p, text, size, color, bold=False):
    return runfont(p.add_run(text), size, color, bold)


def text(doc, txt, color=INK, pt=10.6, after=5):
    p = line(doc.add_paragraph(), 17, after=after)
    label(p, txt, pt, color)
    return p


def heading(doc, txt):
    p = line(doc.add_paragraph(), 21, before=7, after=4)
    label(p, txt, 13, TEAL, True)


def chapter(doc, number, name, txt):
    p = line(doc.add_paragraph(), 32, after=6)
    if number != 1:
        p.paragraph_format.page_break_before = True
    label(p, f"{number:02d}   ", 16, TEAL, True)
    label(p, name, 20, NAVY, True)
    text(doc, txt, INK, 11, 9)


def table(doc, head, rows, widths):
    tab = doc.add_table(rows=0, cols=len(widths))
    tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    tab.autofit = False
    assert abs(sum(widths) - 17) < 1e-6
    for i, w in enumerate(widths):
        tab.columns[i].width = Cm(w)
    for j, items in enumerate([head, *rows]):
        row = tab.add_row()
        row.height = Pt(22)
        pr = row._tr.get_or_add_trPr()
        pr.append(OxmlElement("w:cantSplit"))
        if j == 0:
            pr.append(OxmlElement("w:tblHeader"))
        for i, (value, w) in enumerate(zip(items, widths)):
            c = row.cells[i]
            c.width = Cm(w)
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            fill = OxmlElement("w:shd")
            fill.set(qn("w:fill"), NAVY if not j else ("E9F3F2" if j % 2 else "F4F7F8"))
            c._tc.get_or_add_tcPr().append(fill)
            p = line(c.paragraphs[0], 15)
            p.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            )
            label(p, str(value), 9.4, "FFFFFF" if not j else INK, j == 0)


def plot(doc, name):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    f = p.paragraph_format
    f.space_before = Pt(5)
    f.space_after = Pt(4)
    f.line_spacing = 1
    pic = p.add_run().add_picture(
        str(RES / "figures" / (name + ".png")), width=Cm(17.2)
    )
    pic._inline.docPr.set(
        "descr",
        {
            "material": "正则校准模型的折外预测及三种本地补录策略",
            "validation": "留出和折外预测散点图",
            "data-quality": "重复实测与大误差工况",
            "optimizers": "寻优效率",
            "stability": "划分敏感性",
            "calibration": "补入同类实测时的误差变化",
        }[name],
    )


def metrics(r):
    return [f"{r.rmse:.5f}", f"{r.mae:.5f}", f"{r.r2:.4f}"]


def create():
    doc = Document()
    doc.core_properties.title = "爆破块度 X50 确定值预测实验简报"
    doc.core_properties.author = "Predict"
    sec = doc.sections[0]
    sec.page_width = Cm(21)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.95)
    sec.bottom_margin = Cm(1.75)
    sec.left_margin = sec.right_margin = Cm(2)
    sec.header_distance = Cm(0.83)
    sec.footer_distance = Cm(0.78)
    for p in [sec.header.paragraphs[0], sec.footer.paragraphs[0]]:
        p.style = doc.styles["Normal"]
        line(p, 14)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16.95), WD_TAB_ALIGNMENT.RIGHT)
    p = sec.header.paragraphs[0]
    label(p, "X50   /   爆破块度确定值预测", 9, TEAL, True)
    label(p, "\t实验简报     ·     110 次实测   /   98 个工况", 8.5, GRAY)
    p = sec.footer.paragraphs[0]
    label(p, "Predict    /    误差单位为米，R² 无量纲", 8.5, GRAY)
    label(p, "\t", 8.5, GRAY)
    for key in ("PAGE", "NUMPAGES"):
        if key == "NUMPAGES":
            label(p, "  /  ", 9, GRAY)
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), key)
        p._p.append(field)
    ev = pd.read_csv(S / "scores.csv").set_index(["evaluation", "unit", "model"])
    chapter(
        doc,
        1,
        "爆破块度 X50 点预测结果",
        "目标是估计给定工况下 50% 通过粒径的均值。论文参数单调 XGBoost 在固定留出上误差较低，开发阶段选定的 PSO 局部回归在五次五折中的汇总误差更低。",
    )
    rows = []
    for name, unit, desc in [
        ("heldout", "condition", "固定留出 · 20 组"),
        ("nested", "condition", "五次五折 · 98 组"),
        ("nested", "event", "五次五折 · 110 条"),
    ]:
        for alg, tag in [("local", "PSO 局部回归"), ("xgb", "单调 XGBoost")]:
            r = ev.loc[name, unit, alg]
            rows.append([desc, tag, *metrics(r), f"{r.within_5cm:.1%}"])
    table(
        doc,
        ["验证方式", "模型", "RMSE", "MAE", "R²", "误差 ≤ 5 cm"],
        rows,
        [4, 3.6, 2.3, 2.3, 2, 2.8],
    )
    heading(doc, "如何理解这两组结果")
    text(
        doc,
        "先在 78 个开发工况上确定方法，再用单独保留的 20 组测试。五次五折覆盖全部 98 组，每个外层训练折独立调节局部回归参数。重复验证与开发样本有重合，只能作为内部证据。",
    )
    text(
        doc,
        "全部折外预测汇总后，局部回归的 RMSE 比单调 XGBoost 低 5.65%，MAE 低 10.56%。工况配对重采样的误差差值区间包含零，尚不足以认定某种方法稳定胜出。",
    )
    text(
        doc,
        "PSO 局部回归先根据七项输入和 T/D 计算工况相似度，再拟合带弱先验的对数岭回归。粒子群优化重复观测的权重，避免在小数据上同时估计过多参数。",
    )
    plot(doc, "validation")
    text(
        doc,
        "论文参数来自同批历史资料，固定留出不代表外部验证。后续校准方案及适用限制见第 6 页。",
        TEAL,
        10.3,
    )
    chapter(
        doc,
        2,
        "同输入异输出如何处理",
        "七项输入完全相同才合并。原始行、编号、观测值、组均值、极差和划分全部保留。没有按误差删样本，也没有用合成样本测试。",
    )
    dup = pd.read_csv(RES.parent / "data" / "duplicates.csv").sort_values(
        "spread", ascending=False
    )
    rows = [
        [
            r.members.replace("|", " · "),
            r.observations.replace("|", " / "),
            f"{r.x50_m:.4f}",
            f"{r.spread:.3f}",
        ]
        for r in dup.itertuples()
    ]
    table(
        doc,
        ["原样本编号", "实测序列（m）", "均值（m）", "极差（m）"],
        rows,
        [5.4, 6.2, 2.7, 2.7],
    )
    heading(doc, "重复波动与真正的难点")
    text(
        doc,
        "20 条观测形成 8 组重复输入，其中 7 组记录了不同的块度。即使已知每组实测均值，对原始 110 条记录做同输入同预测的经验 RMSE 下界仍为 0.01679 m。",
    )
    plot(doc, "data-quality")
    text(
        doc,
        "Db10、Db2 和 En7 占局部回归五次五折平方误差的 43.70%。应先核对测量方法、记录精度和遗漏的岩体差异，这些偏差本身不能证明数据错误。",
        TEAL,
        10.3,
    )
    chapter(
        doc,
        3,
        "寻优效率与外层精度",
        "将论文表 2 的 8,192 个参数组合在 25 个外层训练折和全部 98 个工况上逐一评价。每个组合在对应训练集内使用三轮五折。每种算法以同样的 12 个组合起步。",
    )
    grid = RES / "paper_grid"
    eff = pd.read_csv(grid / "efficiency.csv").set_index("method")
    per = pd.read_csv(grid / "metrics.csv").set_index("method")
    rows = []
    for m, title in [
        ("random", "随机搜索"),
        ("POA", "POA"),
        ("POA-diverse", "改进 POA"),
        ("PSO", "PSO"),
        ("TPE", "TPE"),
        ("grid", "全网格"),
        ("paper", "论文固定参数"),
    ]:
        acc, near = (
            [f"{eff.loc[m].exact_rate:.1%}", f"{eff.loc[m].within_half_mm:.1%}"]
            if m in eff.index
            else ["—", "—"]
        )
        rows.append([title, acc, near, *metrics(per.loc[m])])
    table(
        doc,
        ["XGBoost 参数", "内层命中", "差 ≤ 0.5 mm", "外层 RMSE", "外层 MAE", "外层 R²"],
        rows,
        [3.7, 2.4, 3, 3, 2.7, 2.2],
    )
    heading(doc, "搜索更充分，外层误差未必更小")
    text(
        doc,
        "改进 POA 遇到重复提议时优先改变优良解的一个参数，再用 Sobol 序列补点。精确命中内层最优的比例由 14.0% 升至 70.7%，但外层 RMSE 未随之降低。表中随机算法的外层分数按 12 个种子取平均。",
    )
    plot(doc, "optimizers")
    text(
        doc,
        "论文未列出 6 个经验初始组合。本实验固定 6 个起点，再加入 6 个随机起点，适用于同预算比较。",
        GRAY,
        9.8,
    )
    chapter(
        doc,
        4,
        "划分变化会改变模型排名",
        "Db10 实测 0.350 m，局部回归预测 0.682 m，单调 XGBoost 预测 0.397 m。在 20 组固定留出中，此工况占局部回归平方误差的 80.84%。",
    )
    rows = []
    for key, desc in [
        ("heldout", "固定留出"),
        ("nested", "五次五折"),
        ("loo", "留一工况"),
        ("near", "相近成组"),
        ("prefix", "按前缀留出"),
    ]:
        a = ev.loc[key, "condition", "local"]
        b = ev.loc[key, "condition", "xgb"]
        rows.append(
            [desc, f"{a.rmse:.5f}", f"{a.r2:.4f}", f"{b.rmse:.5f}", f"{b.r2:.4f}"]
        )
    table(
        doc,
        ["验证方式", "局部 RMSE", "局部 R²", "XGB RMSE", "XGB R²"],
        rows,
        [4.2, 3.5, 2.9, 3.5, 2.9],
    )
    heading(doc, "同一簇配额下再做 200 次随机划分")
    text(
        doc,
        "200 次重新训练中，局部回归有 142 次 RMSE 较小，147 次 MAE 较小。其 R² 中位数为 0.8434，10% 至 90% 分位为 0.6310 至 0.9314。测试集组成对排名影响很大。",
    )
    text(
        doc,
        "仅 5 个工况的实测 X50 超过 0.70 m。局部回归在这部分平均低估 0.162 m，单调 XGBoost 平均低估 0.206 m。固定留出未覆盖这个区间。",
        ORANGE,
        10.3,
    )
    plot(doc, "stability")
    text(
        doc,
        "原论文表 3 报告 R² 为 0.9325，测试实测范围为 0.08～0.56 m。本次固定留出为 0.09～0.64 m。两次测试样本不同，不能把分数差归因于算法。",
        TEAL,
        10.3,
    )
    chapter(
        doc,
        5,
        "新工况预测与现场校准",
        "查看固定留出后，用相同的 20 轮五折比较融合与约束方案。全体工况共生成 1,960 次折外预测。这些结果可用于提出候选方法，仍需新数据检验。",
    )
    size = (
        pd.read_csv(X / "size" / "metrics.csv")
        .query("unit == 'condition' and folds == 5")
        .set_index("model")
    )
    rows = []
    for key, desc, mono in [
        ("local", "PSO 局部回归", "无"),
        ("xgb", "论文参数 XGBoost", "有"),
        ("equal", "等权组合", "无"),
        ("monotone", "单调组合", "有"),
    ]:
        rows.append([desc, *metrics(size.loc[key]), mono])
    table(
        doc,
        ["二十次五折", "RMSE", "MAE", "R²", "单调约束"],
        rows,
        [5.4, 3, 3, 2.7, 2.9],
    )
    heading(doc, "同类数据稀缺时，应先检验外推能力")
    text(
        doc,
        "等权组合取单调 XGBoost、局部常数回归和局部线性回归的平均值。若要研究单耗或原岩块度变化的影响，优先采用施加单调约束的模型。",
    )
    text(
        doc,
        "按弹性模量 E 整组留出，局部回归和单调 XGBoost 的 R² 分别降至 0.1947 和 −0.2532。下图固定待测对象，逐步补入同 E 的真实工况，再重新训练。",
    )
    plot(doc, "calibration")
    text(
        doc,
        "同 E 仅是识别相近来源的线索。对新矿山保留独立现场样本，校准后再评价。所有模型均给出点预测，不能据此确定爆破设计或安全边界。",
        TEAL,
        10.3,
    )
    chapter(
        doc,
        6,
        "正则校准模型的效果与边界",
        "在单调 XGBoost、局部常数和局部线性回归的基础上，用弹性模量 E 与原岩块度 Xb 同时相同的历史工况校准预测。训练折内搜索重复权重与目标尺度，保留原始实测。",
    )
    rows = []
    material = (
        pd.read_csv(X / "iteration2" / "material" / "metrics.csv")
        .query("unit=='condition'")
        .set_index(["suite", "model"])
    )
    for suite, tag, method, desc in [
        ("repeat", "二十次五折", "material", "正则校准"),
        ("repeat", "二十次五折", "free_grid", "无正则校准"),
        ("repeat", "二十次五折", "continuous", "平滑校准"),
        ("fold10", "二十次十折", "material", "正则校准"),
        ("loo", "留一工况", "material", "正则校准"),
        ("near", "相近成组", "material", "正则校准"),
        ("unseen_e", "按 E 留出", "material", "正则校准"),
    ]:
        rows.append([tag, desc, *metrics(material.loc[(suite, method)])])
    table(doc, ["探索性验证", "模型", "RMSE", "MAE", "R²"], rows, [4.3, 4, 3, 3, 2.7])
    heading(doc, "高块度和新来源更需要本地观测")
    text(
        doc,
        "二十次五折中，正则校准比等权组合的 RMSE 低 2.61 mm，配对重采样的差值区间仍跨过零。大于 0.70 m 的 5 组平均低估约 0.152 m。它们没有出现在固定留出中。",
    )
    plot(doc, "material")
    text(
        doc,
        "表内全为在查看留出结果后得到的探索成绩。读数略有波动时可用平滑校准，但两种校准均无全局单调保证。遇到新来源，请用未参与校准的另一批实测检验。",
        TEAL,
        10.2,
    )
    doc.save(FILE)


if __name__ == "__main__":
    create()
    print(FILE)
    if shutil.which("libreoffice"):
        with TemporaryDirectory() as root:
            profile = Path(root).resolve().as_uri()
            subprocess.run(
                [
                    "libreoffice",
                    f"-env:UserInstallation={profile}",
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    str(RES),
                    str(FILE),
                ],
                check=True,
                timeout=120,
            )
        assert FILE.with_suffix(".pdf").is_file()
