"""Render the reviewed comparison in parallel Markdown and editable Word formats."""

import argparse

from poa_typical import document as layout

from .common import HERE, OUT
from .display import (
    ABLATIONS,
    AUX,
    BOOK,
    DIST,
    FIG,
    FORMS,
    MATCH,
    MODELS,
    NAME,
    NAMES,
    OPT,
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
from .search import METHODS

WIDE = [4.6, 2.15, 2.15, 1.9, 2.15, 2.15, 1.9]
TRIPLE = ["典型 RMSE", "MAE", "R²", "实测 RMSE", "MAE", "R²"]


class Report(layout.Report):
    def __init__(self):
        super().__init__()
        layout.FIG = FIG
        self.doc.core_properties.title = "爆破块度 X50 的模型对比与消融实验"
        self.doc.sections[0].header.paragraphs[0].runs[
            1
        ].text = "\t第四轮   ·   模型对比与消融实验"
        self.parts = [
            "# 爆破块度 X50 的模型对比与消融实验\n",
            (
                f"[PDF](results/{NAME}.pdf) · [可编辑 Word](results/{NAME}.docx) · "
                f"[Excel 复核表](results/{BOOK.name}) · [图集](results/figures/X50对比实验图集.pdf) · "
                "[实验设计](设计.md) · [补充设计](补充设计.md) · [复现说明](README.md)\n"
            ),
        ]

    def save(self, preview):
        if preview:
            self.doc.save(HERE / "logs/preview.docx")
            return
        assert self.count == 9
        self.parts.extend(
            [
                "### 数据与复核\n",
                (
                    "[点指标](results/scores/point_metrics.csv) · [点预测明细](results/scores/point_cases.csv.gz) · "
                    "[区间指标](results/scores/interval_metrics.csv) · [19 个分位点](results/scores/interval_quantiles.csv.gz) · "
                    "[优化器](results/scores/optimizer_metrics.csv) · [按工况及来源配对](results/scores/point_paired.csv) · "
                    "[区间配对](results/scores/interval_paired.csv)\n"
                ),
            ]
        )
        (HERE / "对比实验报告.md").write_text("\n".join(self.parts), encoding="utf8")
        self.doc.save(OUT / (NAME + ".docx"))


def row(df, **match):
    sub = df
    for label, value in match.items():
        sub = sub.loc[sub[label] == value]
    assert len(sub) == 1, match
    return sub.iloc[0]


def wins(name, metric="rmse", target="typical"):
    return int(
        row(
            read("wins"), scope="all40", control=name, metric=metric, target=target
        ).batch_lower
    )


def pairing(kind, name, metric="rmse", target="typical", unit="source"):
    # Show each alternative minus the released batch model in both report tables.
    a, b = ("batch", name) if kind == "point" else (name, "batch")
    v = row(
        read(kind + "_paired"),
        scope="all40",
        target=target,
        metric=metric,
        method=a,
        control=b,
        unit=unit,
    )
    if kind == "point":
        return -v.delta, -v.p975, -v.p025
    return v.delta, v.p025, v.p975


def signed(value, precision=2):
    val = round(float(1000 * value), precision)
    return f"{val:+.{precision}f}" if val else f"{0:.{precision}f}"


def paired_text(arr, n=2):
    delta, lo, hi = arr
    return f"{signed(delta, n)} [{signed(lo, n)}, {signed(hi, n)}]"


def overview(r):
    r.page("爆破块度 X50 的点预测对比")
    b, p = point("batch"), point("poa")
    r.note(
        f"40 次分组五折中，第四轮批量版相对论文方法的 RMSE 降低 {pc(1 - b.rmse / p.rmse)}，MAE 降低 {pc(1 - b.mae / p.mae)}，R² 从 {f(p.r2, 4)} 提高到 {f(b.r2, 4)}。两者在同一组典型值上评分。"
    )
    r.h("表 3 对照　同一划分下的六个基准、论文方法和第四轮")
    rows = []
    for m in POINTS:
        train = point(m, "fixed", role="train")
        test = point(m, "fixed")
        rows.append([MODELS[m], f(train.r2, 4), *trip(test), *trip(point(m))])
    r.table(
        [
            "模型",
            "训练 R²",
            "测试 RMSE",
            "测试 MAE",
            "测试 R²",
            "折外 RMSE",
            "折外 MAE",
            "折外 R²",
        ],
        rows,
        [3.65, 1.68, 2.13, 2.01, 1.68, 2.13, 2.01, 1.83],
        accent=[7],
        font=8.55,
        line=15,
    )
    r.small(
        "误差单位为 m。训练、测试分别指固定划分的 78、20 个工况。折外列合并 40 次五折。除默认模型外，每折以鹈鹕优化算法 POA 搜索 240 种配置。论文方法按本项目的典型值重训，原文的工况均值成绩不参与排序。"
    )
    r.fig(
        "01-precision",
        "图 1　各对照的 RMSE 减批量版 RMSE。横线为按 10 个编号前缀成组配对重采样 50,000 次的 95% 经验范围。前缀仅作为来源代理。",
        16.3,
    )
    r.h("第四轮在不同划分上的成绩")
    items = [
        ("固定训练", "fixed", "train"),
        ("固定测试", "fixed", "test"),
        ("首三次五折", "cv3", "test"),
        ("原 20 次五折", "cv20", "test"),
        ("新增 20 次五折", "fresh20", "test"),
        ("合并 40 次五折", "all40", "test"),
    ]
    rows = []
    for label, scope, role in items:
        a = point("batch", scope, role=role)
        rows.append([label, int(a.N), *trip(a), pc(a.within20), pc(a.within_5cm)])
    r.table(
        ["评价范围", "条目", "RMSE (m)", "MAE (m)", "R²", "±20% 内", "±5 cm 内"],
        rows,
        [3.8, 1.5, 2.5, 2.5, 2, 2.3, 2.4],
        accent=[5],
        font=8.9,
        line=14.5,
    )
    r.small(
        "首三次属于原 20 次。每次五折让 98 个工况各留出一次，3,920 条折外预测来自同一批工况。固定测试是历史回放。另有三个强对照的典型值 RMSE 略低，见第 8 页。"
    )


def inputs(r):
    r.page("同批输入带来多少变化")
    r.p(
        "批量版能读取同批工况的输入。为衡量这项信息的作用，给各基准的逐行预测施加相同的批内变换。每个基准保持逐行选出的参数，变换只读取同批输入和模型预测。"
    )
    r.h("保持模型参数，改变预测时可用的信息")
    rows = []
    for m in MATCH:
        a = point(m)
        b = point("project_" + m)
        rows.append(
            [MODELS[m], f(a.rmse), f(a.r2, 4), *trip(b), signed(b.rmse - a.rmse)]
        )
    rows.append([MODELS["batch"], "—", "—", *trip(point("batch")), "—"])
    r.table(
        [
            "模型",
            "逐行 RMSE",
            "逐行 R²",
            "同批 RMSE",
            "同批 MAE",
            "同批 R²",
            "变化 (mm)",
        ],
        rows,
        [3.7, 2.2, 1.9, 2.22, 2.15, 1.8, 2.17],
        accent=[7],
        font=8.8,
        line=15.4,
    )
    r.fig(
        "02-matched",
        "图 2　40 次五折典型值误差。变化为同批减逐行的 RMSE。表内 RMSE 与 MAE 用 m，图中误差和表中变化用 mm。",
        16.25,
    )
    best = min(MATCH, key=lambda m: point("project_" + m).rmse)
    r.note(
        f"加上同批变换后，七个基准中 {MODELS[best]} 的 RMSE 最低，为 {f(point('project_' + best).rmse)} m。第四轮还加入局部回归，并按融合后的输出寻优。"
    )
    r.h("表 3 的三项独立 XGBoost 消融")
    methods = ["poa", *STANDALONE]
    r.table(
        [
            "独立模型",
            "测试 RMSE",
            "测试 MAE",
            "测试 R²",
            "折外 RMSE",
            "折外 MAE",
            "折外 R²",
        ],
        [[MODELS[m], *trip(point(m, "fixed")), *trip(point(m))] for m in methods],
        WIDE,
        accent=[0],
        font=8.9,
        line=15.4,
    )
    r.small(
        "独立 XGBoost 在每个训练子集内重新寻优。保留七输入时使用原始变量，去 B/D 时保留 T/B。标准模型用 T/D = (T/B) × (B/D)，并对 Pf 和 Xb 分别施加非增、非减约束。"
    )
    free = point("free")
    r.p(
        f"取消先验约束后，40 次五折的 RMSE 变化 {signed(free.rmse - point('poa').rmse)} mm。精度变化和物理方向一致性需要分别判断，方向检查见第 9 页。"
    )


def components(r):
    r.page("第四轮点预测的逐项消融")
    r.p(
        "同一外层划分内保持完整模型的获选参数，每次改变一项。局部回归使用原始七输入。调整树分支的输入和约束时，局部回归保持原状。"
    )
    rows = [
        [MODELS[m], *trip(point(m)), *trip(point(m, target="event"))] for m in ABLATIONS
    ]
    r.table(["处理方式", *TRIPLE], rows, WIDE, accent=[0], font=8.9, line=15.55)
    r.small(
        "各列误差单位均为 m。典型值按 3,920 个折外工况计，单次实测按 4,400 条折外观测计。后者对照原始 110 条记录，对重复实测逐条计权。"
    )
    r.fig(
        "03-components",
        "图 3　各消融的典型值 RMSE 减完整模型。编号前缀成组重采样，点和横线分别表示差值及其 95% 经验范围。",
        16.3,
    )
    delta = [
        point(m).rmse - point("batch").rmse for m in ("no_local", "no_batch", "no_tree")
    ]
    r.note(
        f"去局部回归、去同批变换、有同 E 时去树，典型值 RMSE 分别变化 {signed(delta[0])}、{signed(delta[1])} 和 {signed(delta[2])} mm。主要收益来自局部回归与同批变换。"
    )
    r.h("融合与标签")
    r.p(
        "训练集中有相同岩体弹性模量 E 时，树预测占 10%，局部趋势占 90%。没有同 E 支持时，含“有同 E 时去树”在内的方案都保留树回退。"
    )
    r.small(
        "记工况均值为 y、评分典型值为 a、重复次数为 n。树使用 a + 0.30 × clip(y − a, ±0.10/√n)，局部回归用 0.70a + 0.30y。取消树标签限幅使树也使用后一种标签。"
    )
    r.p(
        f"按单次实测计分，去同批变换的 RMSE 为 {f(point('no_batch', target='event').rmse)} m，完整模型为 {f(point('batch', target='event').rmse)} m。同批变换的收益取决于要预测的目标。"
    )


def coverage(r):
    r.page("区间覆盖率与分位数方法对比")
    r.h("表 4　第四轮 80% 至 95% 区间")
    rows = []
    for target in ("typical", "event"):
        inner = row(read("interval_inner"), method="batch", target=target)
        test = interval("batch", "fixed", target)
        ext = interval("batch", target=target)
        for n in [80, 85, 90, 95]:
            k = f"picp{n}"
            t = f"mpiw{n}"
            rows.append(
                [
                    FORMS[target],
                    f"{n}%",
                    int(ext[f"hits{n}"]),
                    pc(ext[k]),
                    f(ext[t]),
                    pc(inner[k]),
                    pc(test[k]),
                ]
            )
    r.table(
        [
            "目标",
            "标称",
            "折外命中",
            "折外覆盖",
            "折外宽度 (m)",
            "内层覆盖",
            "固定测试",
        ],
        rows,
        [2.6, 1.7, 2.2, 2.6, 2.9, 2.5, 2.5],
        accent=[0, 4],
        font=9,
        line=14.7,
    )
    r.small(
        "折外合并 40 次五折。内层是固定训练集的三次五折选参结果，含 234 条典型值和 267 条实测。固定测试只有 20 个工况、21 条实测。覆盖率以接近标称水平为宜。"
    )
    r.fig(
        "04-coverage",
        "图 4　同一外层样本的实际覆盖率与标称值。橙色虚线为实际覆盖率等于标称水平。",
        16.4,
    )
    r.h("表 5　直接分位数与两种残差分位数")
    rows = []
    for t in ("typical", "event"):
        for m in DIST:
            a = interval(m, target=t)
            rows.append([FORMS[t], NAMES[m], *qtrip(a), f(a.crps)])
    r.table(
        ["目标", "方法", "80% 覆盖", "宽度 (m)", "WIS (m)", "CRPS (m)"],
        rows,
        [2.2, 5.0, 2.35, 2.4, 2.45, 2.45],
        accent=[3, 7],
        font=8.9,
        line=14.7,
        left=(0, 1),
    )
    r.small(
        "平均宽度为 80% 区间的 MPIW。WIS 评价中位数及四档区间，CRPS 评价完整分布，二者越低越好。典型值和单次实测分别拟合残差分布。直接法固定 κ = 1，附加校准使用同样的 32 个候选在内层重选 κ 与配置。"
    )
    a, b = interval("batch"), interval("rq")
    r.note(
        f"比论文树残差法，第四轮的典型值 WIS 降低 {pc(1 - a.wis / b.wis)}，平均宽度减少 {f(1000 * (b.mpiw80 - a.mpiw80), 2)} mm。其 80% 区间覆盖率较标称值高 {f(100 * (a.picp80 - 0.8), 2)} 个百分点。"
    )


def interval_ablation(r):
    r.page("第四轮区间预测的逐项消融")
    r.p(
        "残差分位数 LightGBM 训练 19 个分位点。每个外层训练集内用 TPE 搜索 32 组不同参数，再按训练集内层 WIS 选择配置和尺度系数。消融固定已选配置，每次只关闭一项处理。"
    )
    r.h("表 6　完整模型和四项消融，标称覆盖率为 80%")
    rows = [
        [NAMES[m], *qtrip(interval(m)), *qtrip(interval(m, target="event"))]
        for m in AUX
    ]
    r.table(
        ["处理方式", "典型覆盖", "宽度", "WIS", "实测覆盖", "宽度", "WIS"],
        rows,
        [3.65, 2.35, 2.2, 2.2, 2.3, 2.2, 2.2],
        accent=[0],
        font=9.1,
        line=16,
    )
    r.small(
        "覆盖率为落在第 10 至第 90 百分位之间的比例。区间宽度和 WIS 以 m 计。若完整模型在某折已关闭指定环节，消融与完整结果相同，仍保留该折。"
    )
    r.fig(
        "05-interval",
        "图 5　对照与完整模型在典型值上的 WIS 差值。横线为按编号前缀配对重采样的 95% 经验范围，单位为 mm。",
        16.6,
    )
    cfg = read("interval_parameters")
    cfg = cfg[(cfg.task != "fixed") & (cfg.method == "batch")]
    r.h("哪些环节改变了预测")
    rows = []
    for m, key, off in zip(
        AUX[1:], ["beta", "jitter", "omega", "kappa"], [0, 0, 0, 1], strict=True
    ):
        items = []
        for target in ("typical", "event"):
            a = cfg[cfg.target == target]
            assert len(a) == 200
            items.extend(
                [
                    int(a[key].ne(off).sum()),
                    paired_text(pairing("interval", m, "wis", target), 3),
                ]
            )
        rows.append([NAMES[m], *items])
    r.table(
        [
            "关闭的环节",
            "典型折数",
            "典型 WIS 差值及范围",
            "实测折数",
            "实测 WIS 差值及范围",
        ],
        rows,
        [3.1, 1.9, 5.35, 1.9, 5.35],
        font=8.55,
        line=16,
    )
    r.small(
        "折数表示 200 个外折中完整模型启用该环节的次数。差值用 mm，正值表示关闭后 WIS 上升。重采样固定模型与预测，保留同一工况的全部重复结果。"
    )
    b = interval("batch")
    e = interval("no_correction")
    r.note(
        f"关闭尺度修正后，典型值覆盖率从 {pc(b.picp80)} 降至 {pc(e.picp80)}。关闭增强后 WIS 略低，但差值范围跨过零，数据不足以支持增强始终有益。"
    )


def optimizers(r):
    r.page("七种超参数寻优算法的同预算对比")
    r.p(
        "在首三次五折中分别对独立 XGBoost 和批量版寻优。每个外折采用 12 个随机种子，每个种子下七种算法使用相同的 12 个初始点，各评价 240 个不同组合。所有种子均计入汇总。"
    )
    z = read("optimizer_metrics")
    z = z[(z.scope == "cv3") & (z.target == "typical") & (z.budget == 240)]
    assert len(z) == 14 and z.seeds.eq(12).all() and z.searches.eq(180).all()
    a = z[z.model == "poa"].set_index("method")
    b = z[z.model == "batch"].set_index("method")
    rows = []
    for m in METHODS:
        x = a.loc[m]
        y = b.loc[m]
        rows.append(
            [
                OPT[m],
                f(x.rmse, 6),
                f(x.r2, 4),
                f(y.rmse, 6),
                f(y.mae, 6),
                f(y.r2, 4),
                f(y.sd_rmse * 1000, 3),
            ]
        )
    r.h("不同搜索策略下的折外精度")
    r.table(
        [
            "算法",
            "独立 RMSE",
            "独立 R²",
            "批量 RMSE",
            "批量 MAE",
            "批量 R²",
            "标准差 (mm)",
        ],
        rows,
        [2.8, 2.5, 1.9, 2.5, 2.45, 2.0, 2.75],
        accent=[0],
        font=8.85,
        line=15.6,
    )
    r.small(
        "每个种子合并 294 个工况的预测后计分，再跨种子取均值。RMSE、MAE 单位为 m，末列为批量版 12 个种子的 RMSE 样本标准差。第 1 页主表使用固定种子 20260 和 40 次五折。"
    )
    r.fig(
        "06-optimization",
        "图 6　训练集内层误差距 8,192 组网格最小值的平均差距。每条曲线汇总 15 折 × 12 个种子。查询只返回被提议组合的内层分数。",
        16.5,
    )
    r.h("搜索效率与外层精度")
    best = b.gap_mm.idxmin()
    worst = b.gap_mm.idxmax()
    r.p(
        f"批量版在第 240 次评价时，{OPT[best]} 距内层最优值的平均差距最小，为 {f(b.loc[best, 'gap_mm'], 4)} mm，{OPT[worst]}为 {f(b.loc[worst, 'gap_mm'], 4)} mm。原 POA 和改进 POA 的最优命中率分别为 {pc(b.loc['POA', 'optimal_rate'])} 和 {pc(b.loc['POA-diverse', 'optimal_rate'])}。"
    )
    r.small(
        "改进 POA 在重复提议时，先改变领先个体的一个参数，仍重复时尝试 Sobol 序列。网格用于比较内层搜索效率。在外层测试前，使用各方法自行选出的参数重新拟合。"
    )
    spread = b.rmse.max() - b.rmse.min()
    r.note(
        f"批量版七种算法的平均折外 RMSE 从 {f(b.rmse.min(), 6)} 到 {f(b.rmse.max(), 6)} m，极差仅 {f(1000 * spread, 3)} mm。内层搜索效率的优势没有转化为同等幅度的折外提升。"
    )


def risk(r):
    r.page("超过 0.20 m 的概率与分段覆盖")
    r.p(
        "按论文阈值，用预测分布计算 X50 严格大于 0.20 m 的概率。Brier 为概率与实际超限指示值之间的平均平方误差，越小越好。基线对每条测试记录使用相应训练集的超限频率。"
    )
    p = read("exceedance")
    p = p[p.scope == "all40"]
    t = p[p.target == "typical"].set_index("method")
    e = p[p.target == "event"].set_index("method")
    rows = []
    for m in DIST:
        rows.append(
            [
                NAMES[m],
                pc(t.loc[m, "prob"]),
                f(t.loc[m, "brier"]),
                pc(t.loc[m, "skill"]),
                pc(e.loc[m, "prob"]),
                f(e.loc[m, "brier"]),
                pc(e.loc[m, "skill"]),
            ]
        )
    rows.append(
        ["训练集频率", "—", f(t.iloc[0].baseline), "—", "—", f(e.iloc[0].baseline), "—"]
    )
    r.table(
        ["概率模型", "典型预测", "Brier", "降幅", "实测预测", "Brier", "降幅"],
        rows,
        [4.45, 2.25, 2.15, 2.0, 2.25, 2.15, 2.0],
        accent=[3],
        font=8.8,
        line=15.7,
    )
    r.small(
        f"典型值、单次实测的折外超限频率分别为 {pc(t.iloc[0].frequency)}、{pc(e.iloc[0].frequency)}。预测列为平均预测概率。降幅相对于各目标的训练集频率基线计算。"
    )
    r.fig(
        "07-calibration",
        "图 7　按概率每 0.20 分一档。横坐标为档内平均预测概率，纵坐标为实际超限频率。每个点所含条目数见复核表。",
        16.4,
    )
    r.h("按第四轮点预测划分的 80% 区间表现")
    rows = []
    for t in ("typical", "event"):
        for level in ("≤0.20 m", "0.20–0.45 m", ">0.45 m"):
            ids = {
                "scope": "all40",
                "method": "batch",
                "target": t,
                "segment": "size_band",
                "part": level,
            }
            a = row(read("point_strata"), **ids)
            b = row(read("interval_strata"), **ids)
            rows.append([FORMS[t], level, int(a.N), f(a.rmse), *qtrip(b)])
    r.table(
        ["目标", "预测粒径", "条目", "RMSE (m)", "覆盖率", "宽度 (m)", "WIS (m)"],
        rows,
        [2.45, 3.25, 1.7, 2.4, 2.15, 2.4, 2.4],
        font=8.9,
        line=15,
    )
    r.small(
        "分段沿用论文阈值。中间档为大于 0.20 m 且不超过 0.45 m。相同工况的预测会随划分改变，可能进入不同档。分段结果只用于诊断。"
    )
    r.note(
        f"典型值总体的 80% 区间覆盖 {pc(interval('batch').picp80)}，中间档仅覆盖 {rows[1][4]}。单次实测中间档为 {rows[4][4]}。总体覆盖率不能代表各粒径段。",
        True,
    )


def alternatives(r):
    r.page("强对照与未经平滑的单次实测")
    models = [
        "batch",
        "poa",
        "guarded",
        "flex",
        "no_batch",
        "joint_v2_material_raw",
        "equal",
        "stack",
        "capmat",
    ]
    r.table(
        ["候选模型", *TRIPLE],
        [[MODELS[m], *trip(point(m)), *trip(point(m, target="event"))] for m in models],
        WIDE,
        accent=[0],
        font=8.9,
        line=15.6,
    )
    r.small(
        "误差单位为 m。各列均取合并 40 次五折的折外结果。每种模型对相同工况的点预测保持不变，分别与典型值和每次实测比较。局部材料回归使用原始工况均值，五模型等权和内层非负组合是既有融合对照。"
    )
    r.fig(
        "08-target",
        "图 8　同一折外预测对两类参考值的 R²。目标方差与计权方式不同，不能将两种 R² 的差解释成模型精度的提升。",
        16.4,
    )
    r.h("各项对照的稳定程度")
    rows = []
    for m in ("poa", "no_batch", "joint_v2_material_raw", "equal", "stack"):
        rows.append(
            [
                MODELS[m],
                f"{wins(m)}/40",
                paired_text(pairing("point", m)),
                paired_text(pairing("point", m, unit="group")),
            ]
        )
    r.table(
        ["对照", "批量版胜出", "按前缀成组的差值", "按工况成组的差值"],
        rows,
        [4.2, 2.5, 5.25, 5.25],
        accent=[0],
        font=8.8,
        line=15.3,
    )
    r.small(
        "胜出指一次完整五折中批量版的典型值 RMSE 更低。差值为对照减批量版的 RMSE，单位为 mm。中括号为成组配对重采样 95% 经验范围。40 次划分相互关联。"
    )
    r.note(
        "原均值材料回归、五模型等权和内层非负组合的典型值误差略低于批量版。与批量版的差异在按前缀成组的重采样范围内包含零，无法建立稳定名次。",
        True,
    )
    a = point("batch", target="mean")
    r.p(
        f"若先把同输入的多次实测取均值，再给 98 个工况相同权重，批量版 RMSE 为 {f(a.rmse)} m，MAE 为 {f(a.mae)} m，R² 为 {f(a.r2, 4)}。"
    )


def safeguards(r):
    r.page("适用范围与复核记录")
    r.h("数据和验证口径")
    change = row(read("reference_changes"), scope="all40")
    r.p(
        "110 条原始记录按七项输入完全相同归为 98 个工况。8 组有重复记录，7 组存在不同输出。所有实测均保留，同一工况始终同折。先划分，再在训练、验证子集各自内部计算典型值。"
    )
    r.p(
        f"同 E 工况按至多三条组合，对实测均值作截尾与图平滑，再将同一工况的多个结果平均。留出批次的典型值相对工况均值平均变动 {f(change.mean_change)} m，最大变动 {f(change.max_change)} m（{change.max_case}）。评分目标依赖批次组成。预测端只使用输入和估计值。"
    )
    r.h("相近工况、来源和弹性模量留出")
    tran = read("transfer")
    rows = []
    for scope, title in [
        ("near", "近似工况成组"),
        ("source", "按前缀留出"),
        ("elastic", "按 E 留出"),
    ]:
        a = row(tran, scope=scope, target="typical", method="poa")
        b = row(tran, scope=scope, target="typical", method="batch")
        rows.append([title, int(a.N), f(a.rmse), f(a.r2, 4), *trip(b)])
    r.table(
        [
            "典型值评价",
            "条目",
            "论文 RMSE",
            "论文 R²",
            "批量 RMSE",
            "批量 MAE",
            "批量 R²",
        ],
        rows,
        [3.55, 1.4, 2.6, 2.05, 2.5, 2.4, 2.1],
        font=8.9,
        line=16,
    )
    r.small(
        "此表复用此前留出试验。单位为 m。近似工况按各项输入相差不超过 5% 连边，按连通分量划分。编号前缀只代表可能的来源。按 E 留出时，训练集不含相同弹性模量水平。"
    )
    ice = read("ice_full")
    r.h("全量拟合的个体条件期望曲线")
    rows = []
    for m in ("poa", "free", "batch", "guarded", "mono"):
        a = row(ice, method=m, input="pf")
        b = row(ice, method=m, input="x_b")
        rows.append(
            [
                MODELS[m],
                int(a.reversed),
                f(a.max_reversal * 1000, 2),
                int(b.reversed),
                f(b.max_reversal * 1000, 2),
            ]
        )
    r.table(
        ["模型", "Pf 反向条数", "最大反向 (mm)", "Xb 反向条数", "最大反向 (mm)"],
        rows,
        [4.55, 2.7, 3.35, 2.7, 3.35],
        font=8.9,
        line=15.8,
    )
    r.small(
        "固定其他输入及批次成员，在 98 条曲线上分别改变 Pf 与 Xb。反向幅度超过 10⁻⁷ m 才计数。零反向允许完全平坦，有限网格检查不能证明任意输入下的性质。"
    )
    r.note(
        f"批量版仅对树分支施加单调约束。整组 E 留出时，典型值 R² 为 {rows_r2(tran)}。需要物理方向一致时可对照同批方向版，跨岩性应用仍需独立实测。",
        True,
    )
    r.h("计算核验")
    rf = row(read("rf_sensitivity"), scope="all40")
    checks = read("point_audit")
    new = checks[
        (checks.method == "bp")
        & (
            ~checks.task.isin(
                ["fixed", *[f"cv_0{i}_{k}" for i in range(3) for k in range(5)]]
            )
        )
    ]
    k = int(new.device.str.startswith("cuda").sum())
    r.small(
        f"固定划分与 200 个外折共核对 {len(checks):,} 条点模型搜索记录和 {len(read('interval_audit')):,} 条区间搜索记录。新增 185 折中 BPNN 有 {k} 折在 GPU 完成，{len(new) - k} 折因跨设备复算差异超过 10⁻⁷ m，按相同预算在 CPU 重跑。树模型采用 CPU 并行。"
    )
    r.small(
        f"RF 对浮点舍入敏感。固定已选超参数，用等价公式重算标签后重拟合，40 次五折 RMSE 从 {f(rf.original_rmse, 6)} 变为 {f(rf.alternative_rmse, 6)} m。个别工况变化较大，最大相差 {f(rf.max_change, 5)} m。保持原始计算顺序时复算一致。"
    )


def rows_r2(df):
    return f(row(df, scope="elastic", target="typical", method="batch").r2, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=int, nargs="+")
    keys = ap.parse_args().preview
    r = Report()
    for i, fn in enumerate(
        (
            overview,
            inputs,
            components,
            coverage,
            interval_ablation,
            optimizers,
            risk,
            alternatives,
            safeguards,
        ),
        1,
    ):
        if keys and i not in keys:
            continue
        fn(r)
    r.save(bool(keys))


if __name__ == "__main__":
    main()
