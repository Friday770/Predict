"""Publication-size figures. The PDF contains the same vector plots as the PNGs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from common import DATA, RES

OUT = RES / "figures"
BASE = RES / "evaluation"
DARK = "#102c42"
GREY = "#4e6574"
GRID = "#dfe6e9"
BLUE = "#087f78"
RUST = "#c45522"
INK = "#244b8b"
LOCAL = "PSO 局部回归"
XGB = "单调 XGBoost"
# Prefer embedded TrueType outlines for Chinese text in PDF readers.
available = set(font_manager.get_font_names())
cjk = next(
    (
        f
        for f in (
            "Microsoft YaHei",
            "Droid Sans Fallback",
            "SimHei",
            "Noto Sans CJK SC",
            "Noto Sans CJK JP",
        )
        if f in available
    ),
    None,
)
if cjk is None:
    raise RuntimeError("请安装中文字体，如 fonts-droid-fallback 或 fonts-noto-cjk。")
WEIGHT = "normal" if cjk == "Droid Sans Fallback" else "bold"
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "font.size": 10.5,
        "font.family": ["DejaVu Sans", cjk],
        "pdf.fonttype": 42,
        "text.color": DARK,
        "axes.labelcolor": GREY,
        "axes.titleweight": WEIGHT,
        "axes.labelsize": 10,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.edgecolor": GRID,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.65,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def page(number, title, sub):
    fig = plt.figure(figsize=(13, 7.8), facecolor="white")
    fig.text(0.058, 0.923, title, fontsize=21, fontweight=WEIGHT)
    fig.text(0.06, 0.87, sub, color=GREY, fontsize=11)
    fig.text(
        0.947,
        0.931,
        f"X50    /    0{number}",
        ha="right",
        color=BLUE,
        fontweight=WEIGHT,
    )
    fig.add_artist(Line2D([0.06, 0.946], [0.838, 0.838], color=GRID, lw=1))
    return fig


def labelax(a, title):
    a.set_title(title, loc="left", fontsize=12, pad=13, color=DARK)
    a.tick_params(length=0, pad=6)


def save(fig, stem):
    fig.savefig(OUT / (stem + ".png"), dpi=180)
    return fig


def validation():
    f = page(
        1,
        "固定留出与重复验证的模型表现",
        "每个工况先取实测均值。左图为预先留出的 20 组，右图为全部 98 个工况的五轮折外预测。",
    )
    a, b = [
        f.add_axes(box)
        for box in [[0.085, 0.228, 0.34, 0.54], [0.55, 0.228, 0.34, 0.54]]
    ]
    hold = pd.read_csv(BASE / "heldout" / "predictions.csv")
    z = pd.read_csv(BASE / "nested" / "predictions.csv")
    for ax, points, title, upper in [
        (a, hold, "固定留出  ·  78 组训练，20 组测试", 0.76),
        (b, z, "五次五折  ·  490 次折外预测", 1.0),
    ]:
        labelax(ax, title)
        ax.set(
            xlim=(0, upper),
            ylim=(0, upper),
            xlabel="实测 X50（米）",
            ylabel="预测 X50（米）",
        )
        ax.set_aspect("equal", adjustable="box")
        ax.plot([0, upper], [0, upper], color=GREY, ls="--", lw=1.1, zorder=1)
        ax.text(
            upper * 0.73,
            upper * 0.84,
            "预测 = 实测",
            rotation=45,
            color=GREY,
            ha="center",
            fontsize=8.5,
        )
        for field, c, marker, name in [
            ("paper_m", RUST, "^", XGB),
            ("predicted_m", BLUE, "o", LOCAL),
        ]:
            ax.scatter(
                points.x50_m,
                points[field],
                marker=marker,
                s=36 if ax == a else 14,
                alpha=0.85 if ax == a else 0.37,
                facecolor=c if marker == "o" else "none",
                edgecolor=c,
                lw=0.9,
                label=name,
            )
    row = hold.iloc[hold.absolute_error_m.argmax()]
    a.annotate(
        "Db10",
        xy=(row.x50_m, row.predicted_m),
        xytext=(0.115, 0.65),
        color=BLUE,
        weight=WEIGHT,
        arrowprops={"arrowstyle": "-", "color": BLUE, "lw": 1.1},
        va="center",
    )
    for id_, pos in [
        ("Db2", (0.79, 0.24)),
        ("En7", (0.61, 0.12)),
        ("Db10", (0.09, 0.83)),
    ]:
        df = z[z.members == id_]
        b.annotate(
            id_,
            xy=(df.x50_m.mean(), df.predicted_m.mean()),
            xytext=pos,
            fontsize=9,
            color=DARK,
            weight=WEIGHT,
            arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.8},
        )
    f.legend(
        [
            Line2D([], [], color=BLUE, marker="o", linestyle="None"),
            Line2D(
                [], [], color=RUST, marker="^", linestyle="None", markerfacecolor="none"
            ),
        ],
        [LOCAL, XGB],
        loc="center right",
        bbox_to_anchor=(0.955, 0.877),
        ncol=2,
        fontsize=10,
    )
    for left, source in [(0.095, hold), (0.559, z)]:
        for i, (field, c, name) in enumerate(
            [("predicted_m", BLUE, LOCAL), ("paper_m", RUST, XGB)]
        ):
            er = (source[field] - source.x50_m).to_numpy()
            rr = 1.0 - np.mean(er**2) / np.var(source.x50_m)
            f.text(
                left,
                0.128 - i * 0.04,
                f"{name}    R² {rr:.4f}    RMSE {np.sqrt(np.mean(er**2)):.4f} m    MAE {np.mean(abs(er)):.4f} m",
                fontsize=9.5,
                color=c,
            )
    f.text(
        0.06,
        0.029,
        "每轮中每个工况只被验证一次。右图的重复预测属于同一批样本，不能当作 490 个独立样本。",
        color=GREY,
        fontsize=9,
    )
    return save(f, "validation")


def data_quality():
    f = page(
        2,
        "重复输入与误差来源",
        "原始 110 条记录对应 98 个工况。8 个重复工况保留全部实测值，建模目标取各组算术平均值。",
    )
    a = f.add_axes([0.143, 0.23, 0.305, 0.515])
    b = f.add_axes([0.58, 0.23, 0.33, 0.515])
    lab = pd.read_csv(DATA / "duplicates.csv").sort_values("spread", ascending=True)
    idx = np.arange(len(lab))
    labelax(a, "重复输入的实测范围与组均值")
    a.grid(False, axis="y")
    a.hlines(idx, lab.lower, lab.upper, color=GREY, lw=1.8)
    for i, r in enumerate(lab.itertuples()):
        xs = np.fromstring(r.observations, sep="|")
        a.scatter(
            xs,
            np.full_like(xs, i),
            s=35,
            facecolor="white",
            edgecolor=GREY,
            lw=1.25,
            zorder=2,
        )
        a.scatter([r.x50_m], [i], s=40, color=BLUE, marker="D", zorder=3)
        a.text(
            0.525, i, f"{r.spread:.3f}", ha="right", va="center", fontsize=9, color=GREY
        )
    a.set(
        xlim=(0.1, 0.54),
        ylim=(-0.65, len(lab) - 0.35),
        yticks=idx,
        yticklabels=[
            s.replace("|", " · ")
            if s.count("|") == 1
            else "Sm " + " · ".join(v[2:] for v in s.split("|"))
            for s in lab.members
        ],
        xlabel="实测 X50（米）",
    )
    a.text(0.525, 7.7, "极差", ha="right", color=GREY, fontsize=9)
    labelax(b, "局部回归误差最大的 8 个工况")
    z = pd.read_csv(RES / "summary" / "conditions_by_error.csv").iloc[:8].iloc[::-1]
    b.grid(False, axis="y")
    b.hlines(
        idx,
        np.minimum(z.oof_mae, z.paper_oof_mae),
        np.maximum(z.oof_mae, z.paper_oof_mae),
        color="#a5b6bf",
        lw=1.3,
    )
    b.scatter(
        z.paper_oof_mae,
        idx,
        marker="^",
        facecolor="white",
        edgecolor=RUST,
        lw=1.5,
        s=53,
        label=XGB,
        zorder=3,
    )
    b.scatter(z.oof_mae, idx, s=40, color=BLUE, label=LOCAL, zorder=2)
    b.set(
        xlim=(0, 0.4),
        ylim=(-0.65, len(lab) - 0.35),
        yticks=idx,
        yticklabels=z.members,
        xlabel="五轮折外平均绝对误差（米）",
    )
    a.legend(
        [
            Line2D(
                [],
                [],
                marker="o",
                color=GREY,
                markerfacecolor="white",
                linestyle="None",
            ),
            Line2D([], [], marker="D", color=BLUE, linestyle="None"),
        ],
        ["单次实测", "组均值"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        fontsize=10,
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=10)
    f.text(
        0.06,
        0.046,
        "En1 与 En2 实测相同，符号重叠。Db10 与 Db2 的预测误差方向相反，二者均已保留。",
        color=GREY,
        fontsize=9,
    )
    return save(f, "data-quality")


def stability():
    f = page(
        4,
        "小测试集会改变模型排名",
        "另做 200 次相同配额的分层划分，每次重新训练。两种方法在同一批测试工况上比较，未挑选最高分。",
    )
    a = f.add_axes([0.09, 0.2, 0.385, 0.53])
    b = f.add_axes([0.602, 0.2, 0.32, 0.53])
    t = pd.read_csv(BASE / "resampling" / "folds.csv")
    labelax(a, "每个点代表一次 78 / 20 划分")
    lim = max(t.rmse.max(), t.paper_rmse.max()) + 0.01
    a.plot([0, lim], [0, lim], color=GREY, lw=1.0, ls="--")
    ix = t.rmse < t.paper_rmse
    for part, col in [(ix, BLUE), (~ix, RUST)]:
        a.scatter(
            t.paper_rmse[part], t.rmse[part], c=col, s=25, alpha=0.62, edgecolors="none"
        )
    a.set(
        xlim=(0, lim),
        ylim=(0, lim),
        xlabel="单调 XGBoost 的 RMSE（米）",
        ylabel="PSO 局部回归的 RMSE（米）",
    )
    a.text(
        0.026,
        0.89,
        f"XGBoost 误差更小  ·  {(~ix).sum()} 次",
        color=RUST,
        transform=a.transAxes,
    )
    a.text(
        0.97,
        0.07,
        f"局部回归误差更小  ·  {ix.sum()} 次",
        color=BLUE,
        ha="right",
        transform=a.transAxes,
    )
    labelax(b, "不同验证方式的 RMSE（米）")
    s = pd.read_csv(RES / "summary" / "scores.csv")
    s = s[s.unit == "condition"]
    names = ["prefix", "near", "loo", "nested", "heldout"]
    b.grid(False, axis="y")
    b.set_xlim(0, 0.18)
    xx = np.arange(5)
    for j, (name, col) in enumerate([("local", BLUE), ("xgb", RUST)]):
        vals = s[s.model == name].set_index("evaluation").loc[names].rmse.to_numpy()
        b.barh(
            xx + (0.16 if j == 0 else -0.16),
            vals,
            height=0.26,
            color=col,
            label=LOCAL if j == 0 else XGB,
        )
        for i, val in enumerate(vals):
            b.text(
                val + 0.002,
                i + (0.16 if not j else -0.16),
                f"{val:.3f}",
                va="center",
                color=col,
                fontsize=9,
            )
    b.set(
        yticks=xx,
        yticklabels=["前缀留出", "相近成组", "留一工况", "五次五折", "固定留出"],
        xticks=[0, 0.05, 0.1, 0.15],
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=9)
    f.text(
        0.06,
        0.045,
        "相近成组按 7 项输入各自最大相对差不超过 5% 的关系取连通分量。编号前缀尚未核实为矿山编号。",
        fontsize=9,
        color=GREY,
    )
    return save(f, "stability")


def optimizer():
    base = RES / "paper_grid"
    s = pd.read_csv(base / "searches.csv")
    exact = pd.read_csv(base / "grid_best.csv").set_index("task").inner_rmse
    s = s[s.task != 25]
    f = page(
        3,
        "同一预算下的 XGBoost 寻优对照",
        "每个外层训练折先计算 8,192 个组合的内层成绩，再让各算法按次查询。每种方法在每折运行 12 个随机种子。",
    )
    a = f.add_axes([0.094, 0.23, 0.365, 0.5])
    b = f.add_axes([0.603, 0.23, 0.318, 0.5])
    labelax(a, "距内层最优 RMSE 的平均差值")
    methods = ["random", "PSO", "POA", "POA-diverse", "TPE"]
    labels = ["随机搜索", "PSO", "POA", "多样性改进 POA", "TPE"]
    x = np.array([12, 30, 60, 120, 180, 240])
    for m, label, col, mark in zip(
        methods, labels, [GREY, RUST, INK, BLUE, "#7f4993"], ["x", "^", "s", "o", "D"]
    ):
        g = s[s.method == m]
        vals = [(g["at_" + str(i)] - g.task.map(exact)).mean() * 1000 for i in x]
        a.plot(x, vals, c=col, lw=1.9, marker=mark, ms=5, label=label)
    a.set(
        xticks=x,
        ylim=(0, None),
        xlabel="累计查询的不同超参数组合数",
        ylabel="RMSE 差值（毫米）",
    )
    a.legend(fontsize=9, loc="upper right")
    labelax(b, "距最优值不超过 0.5 毫米的比例")
    h = pd.read_csv(base / "efficiency.csv").set_index("method").loc[methods]
    b.grid(False, axis="y")
    b.barh(
        labels, h.within_half_mm, color=[GREY, RUST, INK, BLUE, "#7f4993"], height=0.54
    )
    for i, v in enumerate(h.within_half_mm):
        b.text(v + 0.014, i, f"{v:.1%}", va="center", fontsize=10)
    b.set_xlim(0, 1.17)
    b.set_xticks(np.arange(0.0, 1.01, 0.25))
    b.xaxis.set_major_formatter(PercentFormatter(1.0))
    b.set_xlabel("300 次运行中的比例")
    f.text(
        0.06,
        0.066,
        "该图比较参数搜索效率。内层最优值来自各训练折，不等于外层泛化精度。不同种子对应同一批观测，不能视为独立数据。",
        fontsize=9,
        color=GREY,
    )
    return save(f, "optimizers")


def calibration():
    folder = RES / "exploratory" / "calibration"
    df = pd.read_csv(folder / "metrics.csv").query("study == 'matched'")
    by_e = pd.read_csv(folder / "by_e.csv").query("model == 'equal'")
    f = page(
        5,
        "同一弹性模量下，补充实测后的预测误差",
        "配对比较覆盖 96 个工况。每次固定待测工况，只改变纳入训练的同一弹性模量工况数。以下为探索性分析。",
    )
    a = f.add_axes([0.09, 0.235, 0.37, 0.51])
    b = f.add_axes([0.6, 0.235, 0.322, 0.51])
    labelax(a, "不同校准样本量下的整体 RMSE")
    for kind, name, color, mark, style in [
        ("local", LOCAL, BLUE, "o", "--"),
        ("xgb", XGB, RUST, "^", ":"),
        ("equal", "等权组合", INK, "s", "-"),
    ]:
        vals = df[df.model == kind].sort_values("k")
        a.plot(
            vals.k,
            vals.rmse,
            lw=2.1,
            color=color,
            marker=mark,
            label=name,
            ls=style,
            mfc=color if kind == "equal" else "white",
        )
    a.set(
        xlim=(-0.22, 5.5),
        ylim=(0, 0.24),
        xticks=[0, 1, 2, 3, 5],
        xlabel="新增同一弹性模量的工况数",
        ylabel="RMSE（米）",
    )
    a.legend(loc="upper right", fontsize=9.5)
    a.annotate(
        "0.0878 m",
        (5, 0.08776),
        xytext=(4.0, 0.043),
        arrowprops={"arrowstyle": "-", "color": INK},
        color=INK,
    )
    labelax(b, "等权组合在各弹性模量下的 RMSE")
    pivot = by_e.pivot(index="e_gpa", columns="k", values="rmse").sort_index(
        ascending=False
    )
    i = np.arange(len(pivot))
    b.grid(False, axis="y")
    b.hlines(
        i, pivot[[0, 5]].min(axis=1), pivot[[0, 5]].max(axis=1), color="#a2b4c0", lw=2
    )
    b.scatter(
        pivot[0],
        i,
        s=45,
        facecolor="white",
        edgecolor=GREY,
        lw=1.3,
        label="无同类工况",
        zorder=3,
    )
    b.scatter(pivot[5], i, s=38, color=INK, marker="s", label="补充 5 组", zorder=4)
    b.set(
        yticks=i,
        yticklabels=[f"{e:g}" for e in pivot.index],
        xlim=(0, 0.4),
        ylim=(-0.5, len(i) - 0.5),
        xticks=np.arange(0, 0.41, 0.10),
        xlabel="RMSE（米）",
        ylabel="弹性模量（GPa）",
    )
    b.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.165), fontsize=9.5)
    f.text(
        0.06,
        0.077,
        "8 个弹性模量水平中有 6 个误差下降，15 和 60 GPa 两个水平的误差上升。13.25 GPa 只有两个工况，未纳入本图。",
        fontsize=9.4,
        color=GREY,
    )
    f.text(
        0.06,
        0.034,
        "每个工况先汇总各次预测误差，再对所有工况等权计分。本结果不能代表任意新矿山的校准效果。",
        fontsize=9.4,
        color=GREY,
    )
    return save(f, "calibration")


def material():
    folder = RES / "exploratory" / "iteration2"
    c = pd.read_csv(folder / "material" / "conditions.csv")
    scores = (
        pd.read_csv(folder / "material" / "metrics.csv")
        .query("unit=='condition' and suite=='repeat' and model=='material'")
        .iloc[0]
    )
    support = pd.read_csv(folder / "support" / "metrics.csv").query("model=='material'")
    f = page(
        6,
        "材料参数校准和本地实测的作用",
        "探索性比较。左图按工况汇总二十轮折外预测，右图模拟在陌生弹性模量下补入少量已知工况。",
    )
    a = f.add_axes([0.088, 0.216, 0.349, 0.535])
    b = f.add_axes([0.553, 0.216, 0.384, 0.535])
    labelax(a, "98 个工况   /   实测与预测")
    a.plot([0, 1], [0, 1], lw=1.2, ls="--", color=GREY)
    a.vlines(
        c.x50_m,
        c.prediction_min,
        c.prediction_max,
        color="#89a7b6",
        linewidth=1.2,
        alpha=0.85,
        zorder=2,
    )
    a.scatter(c.x50_m, c.prediction_mean, color=BLUE, s=19, alpha=0.83, zorder=3)
    a.set(xlim=(0, 1), ylim=(0, 1), xlabel="实测均值（米）", ylabel="折外预测（米）")
    for name, (xpos, ypos) in [
        ("Db2", (0.83, 0.37)),
        ("En7", (0.69, 0.25)),
        ("Rc5", (0.796, 0.925)),
        ("Db10", (0.15, 0.63)),
    ]:
        r = c[c.members == name].iloc[0]
        xy = (r.x50_m, r.prediction_mean)
        a.scatter(*xy, marker="D", s=24, color=RUST, zorder=4)
        a.annotate(
            name,
            xy,
            xytext=(xpos, ypos),
            color=RUST,
            fontsize=10,
            arrowprops={"arrowstyle": "-", "color": RUST, "lw": 0.85},
        )
    a.text(0.04, 0.92, f"RMSE   {scores.rmse:.5f} m", transform=a.transAxes, color=DARK)
    a.text(
        0.04, 0.845, f"MAE     {scores.mae:.5f} m", transform=a.transAxes, color=DARK
    )
    a.text(0.04, 0.77, f"R²         {scores.r2:.4f}", transform=a.transAxes, color=DARK)
    labelax(b, "96 个工况   /   不同补录策略的 RMSE")
    for key, name, color, marker, style in [
        ("random", "随机轮换", GREY, "o", "--"),
        ("cover", "优先覆盖", INK, "^", ":"),
        ("nearest", "优先相似", BLUE, "s", "-"),
    ]:
        z = support[support.policy == key].sort_values("k")
        b.plot(
            z.k,
            z.rmse,
            label=name,
            color=color,
            marker=marker,
            linestyle=style,
            markersize=6,
            linewidth=2.0,
            mfc=color if key == "nearest" else "white",
        )
    b.set(
        xlim=(-0.23, 5.32),
        ylim=(0.04, 0.202),
        xticks=[0, 1, 2, 3, 5],
        yticks=[0.04, 0.08, 0.12, 0.16, 0.20],
        xlabel="补入同 E 的工况数",
        ylabel="RMSE（米）",
    )
    b.legend(loc="upper right", fontsize=10)
    r = support[(support.policy == "nearest") & (support.k == 5)].iloc[0]
    b.annotate(
        f"{r.rmse:.5f} m",
        (5, r.rmse),
        xytext=(3.33, 0.052),
        color=BLUE,
        fontsize=10,
        arrowprops={"arrowstyle": "-", "color": BLUE},
    )
    f.text(
        0.06,
        0.078,
        "左图的点与竖线分别为各工况的预测均值与全距。三个指标由全部 1,960 次折外预测计算。橙色标记为平方误差占比最高的四组。",
        fontsize=9.4,
        color=GREY,
    )
    f.text(
        0.06,
        0.035,
        "右图只用输入选择历史工况，每个待测工况的名单可不同。排除仅 2 组的 E 水平，其余 96 组等权。结果不能代表任意新矿山的精度。",
        fontsize=9.4,
        color=GREY,
    )
    return save(f, "material")


def main():
    OUT.mkdir(exist_ok=True)
    items = [validation(), data_quality()]
    if (RES / "paper_grid" / "metrics.csv").exists():
        items.append(optimizer())
    items.append(stability())
    if (RES / "exploratory" / "calibration" / "metrics.csv").exists():
        items.append(calibration())
    if (RES / "exploratory" / "iteration2" / "support" / "metrics.csv").exists():
        items.append(material())
    with PdfPages(OUT / "figures.pdf") as pdf:
        for f in items:
            pdf.savefig(f)
            plt.close(f)


if __name__ == "__main__":
    main()
