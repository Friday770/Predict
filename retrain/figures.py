"""Print-ready figures, computed from saved out-of-fold predictions."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

from retrain.base import DATA, RESULTS

OUT = RESULTS / "figures"
NAVY = "#13344C"
MUTED = "#4C6273"
TEAL = "#007968"
BLUE = "#285CA4"
RUST = "#B84E24"
REDDISH = "#AE4224"
RULE = "#D7E3E7"
PALE = "#F0F5F6"
available = set(font_manager.get_font_names())
cjk = next(
    (
        f
        for f in [
            "Droid Sans Fallback",
            "Noto Sans CJK SC",
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK JP",
        ]
        if f in available
    ),
    None,
)
if not cjk:
    raise RuntimeError("请安装中文字体，例如 fonts-droid-fallback。")
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", cjk],
        "font.size": 11,
        "pdf.fonttype": 42,
        "axes.labelsize": 11,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": NAVY,
        "axes.edgecolor": RULE,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": RULE,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "text.color": NAVY,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "figure.dpi": 100,
    }
)


def text(f, x, y, s, size=11, color=NAVY, ha="left", bold=False):
    return f.text(
        x,
        y,
        s,
        ha=ha,
        va="center",
        fontsize=size,
        color=color,
        family="DejaVu Sans" if bold and s.isascii() else ["DejaVu Sans", cjk],
        weight="bold" if bold and s.isascii() else "normal",
    )


def rule(f, x, y, end, color=RULE, lw=0.85):
    f.add_artist(
        Line2D([x, end], [y, y], transform=f.transFigure, color=color, linewidth=lw)
    )


def bg(f, x, y, w, h, color):
    f.add_artist(
        Rectangle((x, y), w, h, transform=f.transFigure, color=color, lw=0, zorder=-5)
    )


def page(j, title, note):
    f = plt.figure(figsize=(12.0, 8.485), facecolor="white")
    text(f, 0.058, 0.945, "爆破块度  /  X50 确定值预测", 11, TEAL)
    text(f, 0.945, 0.945, f"第二轮重训      {j:02}  /  06", 10, MUTED, "right")
    text(f, 0.057, 0.877, title, 23)
    text(f, 0.058, 0.817, note, 11.3, MUTED)
    rule(f, 0.058, 0.776, 0.945)
    rule(f, 0.058, 0.078, 0.945)
    text(
        f,
        0.058,
        0.043,
        "110 条原始实测    /    98 个不同工况    /    9 个弹性模量水平",
        9.5,
        MUTED,
    )
    text(
        f,
        0.945,
        0.043,
        "同批历史数据的内部检验    ·    X50 单位为米",
        9.5,
        MUTED,
        "right",
    )
    return f


def subtitle(f, x, y, label, color=NAVY):
    text(f, x, y, label, 13, color)


def metrics(a):
    return f"RMSE  {a.rmse:.5f} m      MAE  {a.mae:.5f} m      R²  {a.r2:.4f}"


def row(card, suite, model, reference="observed"):
    q = card[
        (card.suite == suite) & (card.model == model) & (card.reference == reference)
    ]
    assert len(q) == 1
    return q.iloc[0]


def table(f, x1, x2, y, head, rows, loc, lead=0.047, tint=(), size=10.4):
    sep = x2 - x1
    bg(f, x1, y - lead * 0.5, sep, lead, PALE)
    for j, record in enumerate([head, *rows]):
        yy = y - lead * j
        if j > 0:
            rule(f, x1, yy - lead * 0.5, x2)
        color = MUTED if j == 0 else (TEAL if j in tint else NAVY)
        for z, px in zip(record, loc):
            text(
                f,
                x1 + abs(px) * sep,
                yy,
                z,
                size if j else size - 0.2,
                color,
                ha="left" if px >= 0 else "right",
                bold=j in tint and z.replace(".", "").isdigit(),
            )


def scatter(a, truth, pred, limit, color, xlabel):
    a.set_xlim(0, limit)
    a.set_ylim(0, limit)
    a.set_aspect("equal", adjustable="box")
    a.set_xlabel(xlabel)
    a.set_ylabel("折外预测 X50（m）")
    ticks = 0.2
    a.xaxis.set_major_locator(MultipleLocator(ticks))
    a.yaxis.set_major_locator(MultipleLocator(ticks))
    a.plot([0, limit], [0, limit], ls=(0, (5, 3)), color=MUTED, lw=1.2)
    a.scatter(
        truth, pred, alpha=0.23, s=13, c=color, edgecolors="none", rasterized=False
    )


def first(card):
    a = pd.read_csv(RESULTS / "review" / "common_predictions.csv.gz")
    z = a[a.suite == "five"]
    b = pd.read_csv(RESULTS / "consensus" / "swarm_predictions.csv.gz")
    t = b[b.suite == "random"]
    f = page(
        1,
        "工况均值与平滑典型值的预测精度",
        "同一工况的重复实测先取均值。下图各覆盖全部 98 组，虚线为预测与参考相等，每组有 20 个折外预测。",
    )
    subtitle(f, 0.058, 0.728, "工况实测均值    /    20 次五折", BLUE)
    subtitle(f, 0.529, 0.728, "平滑典型值    /    20 次按 E 均衡三折", TEAL)
    text(f, 0.058, 0.675, metrics(row(card, "five", "point")), 10.6)
    text(f, 0.529, 0.675, metrics(row(card, "random", "consensus", "consensus")), 10.6)
    ax = f.add_axes([0.070, 0.244, 0.374, 0.387])
    scatter(ax, z.observed, z.point, 1, BLUE, "未改动的工况均值（m）")
    for group, dx, dy in [("En7", 4, -40), ("Db2", 26, -22), ("Rc5", -36, 38)]:
        part = z[z.members == group]
        xx, yy = part.observed.iloc[0], part.point.mean()
        ax.scatter(
            part.observed, part.point, s=11, color=RUST, alpha=0.25, edgecolors="none"
        )
        ax.annotate(
            group,
            (xx, yy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            color=RUST,
            arrowprops={"arrowstyle": "-", "lw": 0.85, "color": RUST},
        )
    ax = f.add_axes([0.542, 0.244, 0.374, 0.387])
    scatter(ax, t.consensus, t.fixed, 1, TEAL, "在测试批内独立计算的典型值（m）")
    text(f, 0.058, 0.129, "point    预测新工况的实测均值，保留大块度样本。", 10.8, BLUE)
    text(f, 0.529, 0.129, "consensus    同一预测对原均值的 R² 为 0.8244。", 10.8, TEAL)
    return f


def second(card):
    a = pd.read_csv(DATA / "conditions_98.csv").sort_values("observed_m")
    d = pd.read_csv(RESULTS / "review" / "adjustment_summary.csv")
    f = page(
        2,
        "平滑减小了离散度，也压低了高值",
        "七项输入全部保留。每个标记对应一个工况，横轴是原始实测均值。三工况组合平均共使用 3,525 个组合，未增加实测数。",
    )
    subtitle(f, 0.058, 0.727, "处理前后逐组比较")
    ax = f.add_axes([0.098, 0.257, 0.344, 0.4])
    ax.plot([0, 1], [0, 1], lw=1.2, ls="--", color=MUTED)
    ax.scatter(
        a.observed_m,
        a.bounded_m,
        color=BLUE,
        s=22,
        alpha=0.63,
        edgecolors="none",
        label="限幅版",
    )
    ax.scatter(
        a.observed_m,
        a.consensus_m,
        color=TEAL,
        s=23,
        alpha=0.8,
        marker="^",
        edgecolors="none",
        label="组合平均版",
    )
    ax.legend(loc="upper left", fontsize=10, handletextpad=0.3)
    ax.set(
        xlabel="原始工况均值（m）",
        ylabel="处理后标签（m）",
        xlim=(0, 1.0),
        ylim=(0, 1.0),
    )
    for name, dx, dy in [("Db2", 20, -20), ("Rc5", -45, -10), ("En7", -18, -29)]:
        r = a[a.members == name].iloc[0]
        ax.annotate(
            name,
            (r.observed_m, r.consensus_m),
            xytext=(dx, dy),
            textcoords="offset points",
            color=RUST,
            fontsize=9.5,
            arrowprops={"arrowstyle": "-", "color": RUST, "lw": 0.8},
        )
    subtitle(f, 0.508, 0.727, "同一 E 内的合并标准差")
    names = ["原始均值", "温和调整", "限幅调整", "组合平均", "固定分批"]
    lines = [
        (
            label,
            f"{r.mean_abs_change:.5f}",
            f"{r.within_e_sd:.5f}",
            f"{r.sd_reduction:.1%}" if j else "—",
        )
        for j, (label, r) in enumerate(zip(names, d.itertuples()))
    ]
    table(
        f,
        0.508,
        0.945,
        0.642,
        ["处理方式", "平均改动（m）", "标准差（m）", "降幅"],
        lines,
        [0.02, -0.493, -0.785, -0.98],
        0.049,
        (4,),
        10.0,
    )
    text(f, 0.508, 0.317, "组合平均版有 4 组的绝对改动超过 0.10 m。", 11, RUST)
    text(f, 0.508, 0.263, "其中 Db2 从 0.760 m 变为 0.446 m，", 11)
    text(f, 0.508, 0.222, "Rc5 从 0.960 m 变为 0.680 m。", 11)
    text(
        f,
        0.058,
        0.127,
        "限幅版每组最多改动 0.10 m ÷ √n。组合平均版的 0.10 m 用于截取中位数附近的值，不约束总改动。",
        10.8,
        MUTED,
    )
    return f


def contrast(card):
    f = page(
        3,
        "固定算法后，调整训练标签能改善多少",
        "每行使用相同模型结构和划分，只改变训练标签。point 混入 75% 温和版预测，consensus 混入 70% 组合平均版预测。",
    )
    tab = pd.read_csv(RESULTS / "contrast" / "paired.csv")
    rows = []
    fits = []
    for name, target, suite, ref, model in [
        ("point", "实测均值", "five", "observed", "point"),
        ("consensus", "平滑典型值", "random", "consensus", "consensus"),
        ("consensus", "实测均值", "random", "observed", "consensus"),
    ]:
        part = tab[
            (tab.suite == suite)
            & (tab.reference == ref)
            & (tab.new == model)
            & (tab.old != "mean_e")
        ].set_index("metric")
        m = part.loc["rmse"]
        r = part.loc["r2"]
        np.testing.assert_allclose(m.new_score, row(card, suite, model, ref).rmse)
        rows.append(
            (
                name,
                target,
                f"{m.old_score:.5f}",
                f"{m.new_score:.5f}",
                f"{r.old_score:.4f}",
                f"{r.new_score:.4f}",
            )
        )
        fits.append(m)
    subtitle(f, 0.058, 0.725, "同一计分目标下的前后对照")
    table(
        f,
        0.058,
        0.945,
        0.653,
        ["模型", "计分目标", "原 RMSE（m）", "调整后 RMSE（m）", "原 R²", "调整后 R²"],
        rows,
        [0.014, 0.196, -0.48, -0.70, -0.835, -0.985],
        0.048,
        (2,),
        10.5,
    )
    subtitle(f, 0.058, 0.422, "调整前后的 RMSE 差值（mm）")
    text(
        f,
        0.945,
        0.422,
        "负值表示误差降低，横线为工况重采样的 2.5% 至 97.5% 分位范围。",
        10.2,
        MUTED,
        "right",
    )
    ax = f.add_axes([0.316, 0.228, 0.477, 0.15])
    ax.set_xlim(-10, 10)
    ax.set_ylim(2.5, -0.5)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_yticks(
        [0, 1, 2],
        [
            "point   /   实测均值",
            "consensus   /   平滑典型值",
            "consensus   /   实测均值",
        ],
    )
    ax.grid(False, axis="y")
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    for j, (m, color) in enumerate(zip(fits, [BLUE, TEAL, RUST])):
        ax.hlines(j, m.p025 * 1000, m.p975 * 1000, color=color, lw=2.3)
        ax.scatter(m.delta * 1000, j, s=40, c=color, zorder=3)
        text(
            f, 0.919, 0.353 - j * 0.05, f"{m.delta * 1000:+.2f} mm", 11, color, "right"
        )
    text(
        f,
        0.058,
        0.147,
        "调整后，典型值预测误差降低。对未改实测均值，point 的误差几乎不变，consensus 的误差反而增大。",
        11.1,
    )
    text(
        f,
        0.058,
        0.105,
        "point 采用 20 次五折，consensus 采用 20 次按 E 均衡三折。重采样固定折外预测，每次抽取 98 个工况，重复 10,000 次。",
        9.8,
        MUTED,
    )
    return f


def third(card):
    f = page(
        4,
        "固定 20 组上的高分能否重复",
        "同一批已查看过的留出工况只用于回放。测试中没有实测均值超过 0.70 m 的工况。下方所有分数均以原工况均值计算。",
    )
    a = pd.read_csv(RESULTS / "review" / "comparison_20.csv")
    r = pd.read_csv(RESULTS / "ablation" / "scores_200.csv")
    vals = r[r.model == "xgb_mix"].r2
    m = row(card, "replay", "xgb_mix")
    subtitle(f, 0.058, 0.726, "固定回放    /    十个树模型等权")
    subtitle(f, 0.529, 0.726, "相同簇名额下 200 次重划分")
    text(f, 0.058, 0.676, metrics(m), 10.6)
    text(
        f,
        0.529,
        0.676,
        f"R² 中位数 {vals.median():.4f}，仅 {int((vals >= m.r2).sum())} 次达到回放分数。",
        11,
    )
    ax = f.add_axes([0.104, 0.378, 0.34, 0.247])
    ax.plot([0, 0.7], [0, 0.7], ls="--", color=MUTED, lw=1)
    ax.scatter(
        a.observed,
        a.observed_xgb,
        s=28,
        facecolors="none",
        edgecolors=MUTED,
        label="原单调树",
    )
    ax.scatter(
        a.observed,
        a.xgb_mix,
        s=26,
        c=TEAL,
        marker="D",
        edgecolors="none",
        label="改后十模型组合",
    )
    ax.set(
        xlim=(0, 0.7), ylim=(0, 0.7), xlabel="原始工况均值（m）", ylabel="留出预测（m）"
    )
    ax.legend(fontsize=9.5, loc="upper left", handletextpad=0.4, borderaxespad=0.25)
    ax = f.add_axes([0.576, 0.378, 0.346, 0.247])
    low = min(0.45, np.floor(vals.min() * 10) / 10)
    ax.hist(vals, bins=np.linspace(low, 1, 23), color=BLUE, rwidth=0.91)
    ax.axvline(m.r2, color=RUST, ls="--", lw=1.6)
    ax.set(xlabel="每次划分的 R²", ylabel="次数", xlim=(low, 1.01))
    ax.text(
        0.05,
        0.9,
        f"固定回放 {m.r2:.4f}",
        transform=ax.transAxes,
        ha="left",
        color=RUST,
        fontsize=10,
    )
    lines = []
    for name, label in [
        ("old_xgb", "原单调 XGBoost"),
        ("original_views", "五种形式，未改标签"),
        ("xgb_mix", "五种形式，两版处理标签"),
    ]:
        a = row(card, "replay", name)
        b = row(card, "five", name)
        lines.append(
            (label, f"{a.rmse:.5f}", f"{a.mae:.5f}", f"{a.r2:.4f}", f"{b.r2:.4f}")
        )
    table(
        f,
        0.058,
        0.945,
        0.251,
        ["同一测试目标", "回放 RMSE（m）", "回放 MAE（m）", "回放 R²", "20 次五折 R²"],
        lines,
        [0.014, -0.467, -0.65, -0.806, -0.985],
        0.043,
        (3,),
    )
    return f


def fourth(card):
    f = page(
        5,
        "哪些工况最容易出现大误差",
        "默认组合 point 使用原始和温和调整的训练标签。下图按 20 次五折中的平方误差贡献排序，每个工况均在训练折外预测。",
    )
    s = pd.read_csv(RESULTS / "review" / "by_condition.csv")
    d = s[(s.suite == "five") & (s.model == "point")].nlargest(8, "sse_fraction")
    subtitle(f, 0.058, 0.727, "误差贡献最大的八组")
    ax = f.add_axes([0.123, 0.272, 0.355, 0.393])
    ticks = np.arange(len(d))
    ax.hlines(
        ticks,
        d.min_prediction,
        d.max_prediction,
        color=TEAL,
        lw=3,
        alpha=0.6,
        label="20 次预测范围",
    )
    ax.scatter(
        d.avg_prediction, ticks, c=TEAL, s=32, zorder=4, marker="o", label="平均预测"
    )
    ax.scatter(d.observed, ticks, c=RUST, s=34, zorder=4, marker="D", label="实测均值")
    ax.set_yticks(ticks, d.members)
    ax.grid(False, axis="y")
    ax.invert_yaxis()
    ax.set(xlabel="工况 X50（m）", xlim=(0, 1.02))
    ax.legend(
        ncol=3,
        bbox_to_anchor=(-0.12, -0.207),
        loc="upper left",
        fontsize=9.4,
        columnspacing=0.85,
        handlelength=1.4,
        handletextpad=0.4,
    )
    subtitle(f, 0.54, 0.727, "同一模型在不同使用条件下的表现")
    data = []
    for key, label, ref in [
        ("five", "全部工况", "observed"),
        ("five", "按单次实测计", "event"),
        ("near", "相近输入成组", "observed"),
        ("prefix", "编号前缀留出", "observed"),
        ("unseen_e", "未见 E", "observed"),
    ]:
        m = row(card, key, "point", ref)
        data.append((label, f"{m.rmse:.5f}", f"{m.mae:.5f}", f"{m.r2:.4f}"))
    table(
        f,
        0.54,
        0.945,
        0.648,
        ["范围", "RMSE（m）", "MAE（m）", "R²"],
        data,
        [0.014, -0.55, -0.806, -0.98],
        0.05,
        (1,),
        10.15,
    )
    text(
        f,
        0.54,
        0.326,
        f"Db2、En7、Rc5 贡献总平方误差的 {d.sse_fraction.iloc[:3].sum():.1%}。",
        11.2,
        RUST,
    )
    text(f, 0.54, 0.266, "超过 0.70 m 的 5 组平均低估 0.154 m。", 11.1)
    text(f, 0.54, 0.214, "遇到新的弹性模量，应先收集同类实测再复核。", 11.1)
    text(
        f,
        0.058,
        0.116,
        "误差按全部折外预测计算。左图的平均值仅用于展示工况表现，未用于替代逐次预测计分。",
        10.6,
        MUTED,
    )
    return f


def fifth(card):
    f = page(
        6,
        "三工况组合平均对分批方式的敏感性",
        "每次都将训练、测试完全分开，再各自对相同 E 下的三工况组合取平均。每个小点为一整轮折外 R²，菱形为 20 轮合并得分。",
    )
    a = pd.read_csv(RESULTS / "consensus" / "swarm_rounds.csv")
    a = a[a.model == "fixed"]
    ax = f.add_axes([0.205, 0.436, 0.706, 0.27])
    kinds = ["random", "spread", "range", "five", "ten"]
    labels = [
        "按 E 均衡三折",
        "按输入均衡三折",
        "按范围留出三折",
        "普通五折",
        "普通十折",
    ]
    for idx, key in enumerate(kinds):
        for offset, ref, tint in [(-0.12, "observed", BLUE), (0.12, "consensus", TEAL)]:
            obs = a[(a.suite == key) & (a.reference == ref)]
            pos = idx + offset
            val = row(card, key, "consensus", ref).r2
            dz = np.linspace(-0.08, 0.08, len(obs))
            ax.scatter(obs.r2, pos + dz, c=tint, s=16, alpha=0.36, edgecolors="none")
            ax.scatter([val], [pos], marker="D", s=43, c=tint, zorder=3)
    ax.set_yticks(range(len(kinds)), labels)
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    ax.set(xlim=(0.705, 0.99), ylim=(4.5, -0.5), xlabel="决定系数 R²")
    ax.legend(
        handles=[
            Line2D(
                [], [], color=BLUE, marker="D", linestyle="", label="相同预测对原始均值"
            ),
            Line2D(
                [],
                [],
                color=TEAL,
                marker="D",
                linestyle="",
                label="相同预测对组合平均典型值",
            ),
        ],
        loc="lower right",
        bbox_to_anchor=(1, 1.013),
        borderaxespad=0,
        ncol=2,
        fontsize=10,
        handletextpad=0.3,
    )
    text(
        f,
        0.058,
        0.323,
        "测试批越小，能用于构造参考值的同类工况越少。只有 1 个时，参考值等于该工况的未改均值。",
        11,
        MUTED,
    )
    subtitle(f, 0.058, 0.253, "模型用法")
    text(f, 0.058, 0.194, "point", 11.4, BLUE, bold=True)
    text(
        f,
        0.184,
        0.194,
        "预测工况实测均值。若输入读数略有波动，可同时查看 continuous 的结果。",
        11.1,
    )
    text(f, 0.058, 0.133, "consensus", 11.4, TEAL, bold=True)
    text(
        f,
        0.184,
        0.133,
        "预测经过平滑的典型值。不能将该指标作为单次爆破精度或大块风险保证。",
        11.1,
    )
    return f


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    card = pd.read_csv(RESULTS / "scorecard.csv")
    pdf = RESULTS / "X50重训简报.pdf"
    with PdfPages(
        pdf,
        metadata={
            "Title": "爆破块度 X50 重训实验",
            "Author": "X50 研究项目",
            "Subject": "实测均值与平滑典型值",
        },
    ) as book:
        for j, render in enumerate([first, second, contrast, third, fourth, fifth], 1):
            f = render(card)
            f.canvas.draw()
            renderer = f.canvas.get_renderer()
            for txt in f.texts:
                box = txt.get_window_extent(renderer)
                assert (
                    box.x0 > 0
                    and box.y0 > 0
                    and box.x1 < f.bbox.width
                    and box.y1 < f.bbox.height
                ), txt.get_text()
            book.savefig(f)
            f.savefig(OUT / f"panel_{j}.png", dpi=180)
            plt.close(f)
    print(pdf)


if __name__ == "__main__":
    main()
