"""Static scientific figures for the project. The PDF versions preserve vector lines and text."""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .display import FIG, OUT, interval, point, rd, rel
from .interval import ROOT
from .point import where

INK = "#15334a"
MUTED = "#506b7e"
TEAL = "#00796c"
BLUE = "#2a5e9d"
ORANGE = "#bb511e"
GRID = "#dbe4eb"
LILAC = "#80578c"
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Droid Sans Fallback"],
        "axes.unicode_minus": True,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "normal",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.solid_capstyle": "round",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def chart(n=2, h=3.3, width=8.3):
    f, a = plt.subplots(1, n, figsize=(width, h), layout="constrained", squeeze=False)
    f.get_layout_engine().set(w_pad=0.06, h_pad=0.05, wspace=0.04)
    for ax in a[0]:
        ax.grid(axis="y", lw=0.65, color=GRID)
        ax.set_axisbelow(True)
    return (f, *a[0])


def save(f, key):
    FIG.mkdir(exist_ok=True, parents=True)
    for ext in ("png", "pdf"):
        f.savefig(
            FIG / f"{key}.{ext}",
            dpi=300,
            metadata={"Creator": "X50 experimental project"},
        )
    plt.close(f)
    print(key)


def title(a, label):
    a.set_title(label, loc="left", pad=9, color=INK)


def scatter():
    f, a, b = chart(h=3.75)
    z = rd("point_fixed")
    for ax, key, h in [
        (a, "poa", "A   论文方法 · 纯典型值训练"),
        (b, "mixed", "B   扩展 · 混合标签训练"),
    ]:
        x = np.array([0, 0.75])
        title(ax, h)
        ax.fill_between(x, 0.8 * x, 1.2 * x, color="#e9f1f5", zorder=0)
        ax.plot(x, x, color=MUTED, lw=1.2, ls="--")
        for role, color, mark, size, lab in [
            ("train", BLUE, "o", 22, "训练 78 组"),
            ("test", ORANGE, "D", 32, "留出 20 组"),
        ]:
            sub = z[z.role == role]
            ax.scatter(
                sub.typical,
                sub[key],
                color=color,
                marker=mark,
                s=size,
                edgecolor="white",
                lw=0.5,
                alpha=0.9,
                label=lab + "   R² " + f"{point(key, role=role).r2:.4f}",
                zorder=2 if role == "train" else 3,
            )
        ax.set(
            xlim=(0, 0.75),
            ylim=(0, 0.75),
            xticks=np.arange(0, 0.76, 0.15),
            yticks=np.arange(0, 0.76, 0.15),
            xlabel="批内典型值 (m)",
            ylabel="点预测 (m)",
        )
        ax.legend(loc="upper left", handlelength=1, borderaxespad=0.3)
        ax.text(
            0.96,
            0.055,
            "浅色带为 ±20%",
            transform=ax.transAxes,
            ha="right",
            color=MUTED,
            fontsize=8.5,
        )
        ax.set_aspect("equal", adjustable="box")
    save(f, "01-point")


def adjustment():
    f, a, b = chart(h=3.45)
    z = pd.read_csv(OUT / "conditions.csv")
    title(a, "A   98 组工况的标签改动")
    a.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    h = z.full_delta_m.abs() > 0.1
    for filt, col in [(~h, BLUE), (h, ORANGE)]:
        a.scatter(
            z.loc[filt, "y"],
            z.loc[filt, "full_typical"],
            s=21,
            alpha=0.85,
            c=col,
            edgecolors="white",
            linewidth=0.4,
        )
    offs = {"Db2": (5, -11), "Db4": (-26, 4), "En7": (3, 8), "Rc5": (-23, -9)}
    for _, r in z[h].iterrows():
        a.annotate(
            r.members,
            (r.y, r.full_typical),
            xytext=offs[r.members],
            textcoords="offset points",
            color=ORANGE,
            fontsize=8.5,
        )
    a.set(
        xlim=(0, 1), ylim=(0, 1), xlabel="原始工况均值 (m)", ylabel="全量处理典型值 (m)"
    )
    a.set_aspect("equal", adjustable="box")
    title(b, "B   相同 E 下的离散程度")
    groups = z.groupby("e_gpa").agg(
        mean=("y", "mean"),
        N=("y", "size"),
        before=("y", "std"),
        after=("full_typical", "std"),
    )
    for j, (_, r) in enumerate(groups.iterrows()):
        b.plot([r.before, r.after], [j, j], color="#a4b9c5", lw=2)
    b.scatter(
        groups.before,
        range(len(groups)),
        s=35,
        facecolor="white",
        edgecolor=BLUE,
        lw=1.3,
        label="原始均值",
        zorder=3,
    )
    b.scatter(
        groups.after, range(len(groups)), s=30, color=TEAL, label="处理后", zorder=4
    )
    b.set(
        yticks=range(len(groups)),
        yticklabels=[f"{k:g}  ({int(r.N)})" for k, r in groups.iterrows()],
        xlabel="组间标准差 (m)",
        ylabel="E / GPa  (工况数)",
        xlim=(0, 0.18),
        ylim=(-0.6, len(groups) + 0.5),
    )
    b.legend(ncol=2, loc="upper left", handlelength=1, borderaxespad=0.1)
    save(f, "02-adjustment")


def convergence():
    f, a, b = chart(h=2.98)
    title(a, "A   POA · 内层平均 RMSE")
    title(b, "B   TPE · 内层加权区间评分")
    trace = pd.read_csv(where("fixed", "poa") / "trace.csv")
    q = pd.read_csv(ROOT / "rq" / "fixed" / "trials.csv")
    for ax, df, x, y, run, col, cut in [
        (a, trace, "step", "objective", "best", TEAL, 12),
        (b, q, "trial", "WIS", "running_wis", BLUE, 10),
    ]:
        ax.scatter(df[x], df[y] * 1000, s=10, c="#a5bac8", alpha=0.8, zorder=2)
        ax.step(df[x], df[run] * 1000, where="post", color=col, lw=2)
        ax.axvline(cut + 0.5, ls=":", lw=1, c=MUTED)
        z = df.loc[df[y].idxmin()]
        ax.scatter(z[x], 1000 * z[y], color=col, s=33, marker="D", zorder=4)
        ax.set(
            xlim=(0, df[x].max() * 1.03),
            xlabel="已评价的不同配置数",
            ylabel="评分 (mm)",
        )
        ax.margins(y=0.28)
        ax.text(
            0.97,
            0.95,
            f"最优 {1000 * z[y]:.3f} mm  /  第 {int(z[x])} 组",
            transform=ax.transAxes,
            color=col,
            ha="right",
            va="top",
            fontsize=8.5,
        )
    save(f, "03-search")


def ice():
    tab = np.load(OUT / "ice.npz")
    f, axs = plt.subplots(
        2, 2, figsize=(8.4, 4.65), layout="constrained", sharex="col", sharey="col"
    )
    for row, kind in enumerate(["free_locked", "poa"]):
        for col, variable in enumerate(["pf", "x_b"]):
            a = axs[row, col]
            x = tab[variable]
            m = tab[kind + "_" + variable]
            change = (m - m[:, :1]) * 1000
            color = ORANGE if row == 0 else TEAL
            for curve in change:
                a.step(x, curve, where="post", alpha=0.145, lw=0.8, color=color)
            a.step(x, np.median(change, axis=0), where="post", lw=1.7, color=INK)
            a.axhline(0, c=MUTED, ls=":", lw=0.7)
            a.grid(axis="y", lw=0.65, color=GRID)
            a.set_axisbelow(True)
            a.set_xlim(x.min(), x.max())
            lab = "无约束" if row == 0 else "单调约束"
            label = "单耗 Pf" if col == 0 else "原岩块度 Xb"
            s = -1 if col == 0 else 1
            bad = (np.maximum.accumulate(m * s, axis=1) - s * m).max(1) > 0.005
            title(a, f"{lab}  /  {label}     反向 >5 mm   {bad.sum()}/98")
            if col == 0:
                a.set_ylabel("相对起点变化 (mm)")
            if row == 1:
                a.set_xlabel("Pf (kg/m³)" if col == 0 else "Xb (m)")
    save(f, "04-ice")


def ranges():
    d = rd("interval_fixed")
    h = d[
        (d.method == "rq") & (d.target == "typical") & (d.role == "test")
    ].sort_values("mu")
    x = np.arange(len(h))
    f, a = chart(1, h=3.4)
    a.vlines(x, h.q025, h.q975, colors="#c4d6e2", linewidth=4.5, label="95% 区间")
    a.vlines(x, h.q100, h.q900, colors=BLUE, linewidth=3, label="80% 区间")
    a.scatter(
        x,
        h.mu,
        marker="o",
        color=INK,
        s=30,
        zorder=3,
        edgecolor="white",
        linewidth=0.45,
        label="点预测",
    )
    a.scatter(
        x,
        h.ref,
        marker="D",
        color=ORANGE,
        s=22,
        zorder=4,
        edgecolor="white",
        linewidth=0.45,
        label="测试典型值",
    )
    a.scatter(x, h.y, marker="x", color=TEAL, s=28, zorder=5, label="原始工况均值")
    a.set(
        xticks=x,
        xticklabels=h.members.str.replace("|", "/", regex=False),
        ylabel="X50 (m)",
        xlim=(-0.7, len(h) - 0.3),
        ylim=(0, max(h.q975.max() + 0.05, 0.9)),
    )
    a.tick_params(axis="x", labelrotation=52, labelsize=8.4)
    for tick in a.get_xticklabels():
        tick.set_ha("right")
    handles, labels = a.get_legend_handles_labels()
    a.legend(
        handles,
        labels,
        loc="upper left",
        ncol=3,
        columnspacing=1,
        handlelength=1.1,
        handletextpad=0.4,
    )
    save(f, "05-intervals")


def reliability():
    f, a, b = chart(h=3.1)
    title(a, "A   四种目标覆盖水平")
    title(b, "B   超过 0.20 m 的概率")
    a.plot([0.77, 0.98], [0.77, 0.98], c=MUTED, ls="--", lw=1.1)
    b.plot([0, 1], [0, 1], c=MUTED, ls="--", lw=1.1)
    for meth, target, color, shape, label in [
        ("rq", "typical", TEAL, "o", "典型值"),
        ("actual", "events", ORANGE, "D", "单次实测"),
    ]:
        g = interval(meth, target)
        levels = [80, 85, 90, 95]
        a.plot(
            np.array(levels) / 100,
            [g["picp" + str(k)] for k in levels],
            marker=shape,
            c=color,
            label=label,
            lw=1.7,
            ms=5,
        )
        v = rel(meth, target)
        b.scatter(
            v.predicted,
            v.observed,
            color=color,
            s=38,
            marker=shape,
            label=label,
            zorder=3,
        )
        for j, (_, r) in enumerate(v.iterrows()):
            offset = (4, 4) if shape == "o" else (3, -11)
            if j == 1:
                offset = (-18, -10) if shape == "o" else (5, 4)
            if j == 4:
                offset = (-24, 3) if shape == "o" else (-24, -12)
            if j == 3 and shape == "D":
                offset = (5, 2)
            b.annotate(
                str(int(r.N)),
                (r.predicted, r.observed),
                xytext=offset,
                textcoords="offset points",
                fontsize=8,
                color=color,
            )
    a.set(
        xlim=(0.78, 0.97),
        ylim=(0.78, 0.98),
        xticks=[0.8, 0.85, 0.9, 0.95],
        yticks=[0.8, 0.85, 0.9, 0.95],
        xlabel="目标覆盖率",
        ylabel="折外覆盖率",
    )
    b.set(
        xlim=(0, 1.04),
        ylim=(-0.03, 1.08),
        xticks=np.arange(0, 1.01, 0.2),
        yticks=np.arange(0, 1.01, 0.2),
        xlabel="分档平均预测概率",
        ylabel="分档实际超限率",
    )
    for ax in (a, b):
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.legend(loc="upper left", borderaxespad=0.2, handlelength=1.2)
    save(f, "06-reliability")


def sensitivity():
    z = pd.read_csv(OUT / "resplit/scores.csv")
    f, a, b = chart(h=3.1)
    title(a, "A   同样的九簇名额，重新抽取测试集")
    title(b, "B   测试中的高值工况数与误差")
    for i, (kind, label, col) in enumerate(
        [
            ("poa", "论文方法", TEAL),
            ("mixed", "混合标签", BLUE),
            ("v2", "上轮融合", LILAC),
        ]
    ):
        v = z[(z.method == kind) & (z.target == "typical")]
        h = v[v.seed != 42]
        vals = h.r2.to_numpy()
        p = np.percentile(vals, [10, 50, 90])
        y = 2 - i
        a.scatter(
            vals,
            y + np.random.default_rng(628).uniform(-0.18, 0.18, len(vals)),
            s=6,
            c=col,
            alpha=0.18,
            edgecolors="none",
        )
        a.plot([p[0], p[2]], [y, y], color=col, lw=2)
        a.scatter(p[1], y, marker="o", color=col, ec="white", s=50, zorder=4)
        a.scatter(
            v.loc[v.seed == 42, "r2"], [y], marker="D", color=ORANGE, s=28, zorder=5
        )
        a.text(p[1], y + 0.25, f"{p[1]:.3f}", ha="center", fontsize=8.5, color=col)
    a.set(
        yticks=[0, 1, 2],
        yticklabels=["上轮融合", "混合标签", "论文方法"],
        ylim=(-0.39, 2.6),
        xlabel="典型值 R²",
    )
    a.grid(False)
    h = z[(z.seed != 42) & (z.target == "typical") & (z.method == "poa")]
    labels = []
    for j, (k, t) in enumerate(h.groupby(h.high.clip(upper=3))):
        vals = t.rmse * 1000
        mid = vals.median()
        b.scatter(
            j + np.random.default_rng(30).uniform(-0.18, 0.18, len(t)),
            vals,
            color=TEAL,
            s=10,
            alpha=0.5,
            edgecolor="none",
        )
        b.plot([j - 0.25, j + 0.25], [mid] * 2, lw=2, color=INK)
        labels.append(("≥3" if k >= 3 else str(k)) + f"  ({len(t)})")
    b.set(
        xticks=range(len(labels)),
        xticklabels=labels,
        ylabel="典型值 RMSE (mm)",
        xlabel="均值 >0.70 m 的工况数  (划分次数)",
    )
    save(f, "08-resplit")


def cases():
    z = rd("cases_cv").head(8).iloc[::-1]
    f, a = chart(1, h=3.45)
    y = np.arange(len(z))
    for j, (_, r) in enumerate(z.iterrows()):
        a.hlines(j, r.low_ref, r.high_ref, color="#cad8e0", lw=4, zorder=1)
    for r in [1, 2, 3]:
        a.scatter(
            z["target" + str(r)],
            y,
            s=34,
            marker="o",
            color=BLUE,
            ec="white",
            lw=0.45,
            zorder=4,
            label="折内典型值" if r == 1 else None,
        )
        a.scatter(
            z["prediction" + str(r)],
            y - 0.14,
            s=26,
            marker="D",
            color=TEAL,
            ec="white",
            lw=0.5,
            zorder=3,
            label="折外预测" if r == 1 else None,
        )
    a.scatter(
        z.observed,
        y + 0.14,
        s=34,
        color=ORANGE,
        marker="x",
        label="原始工况均值",
        zorder=5,
    )
    a.set(
        yticks=y,
        yticklabels=z.members,
        xlabel="X50 (m)",
        ylim=(-0.58, len(z) + 0.6),
        xlim=(0, 1.0),
    )
    a.legend(loc="upper left", ncol=3, handlelength=1.5)
    save(f, "07-cases")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    p.add_argument("--only-resplit", action="store_true")
    opt = p.parse_args()
    if not opt.only_resplit:
        for fn in [scatter, adjustment, convergence, ice, ranges, reliability, cases]:
            fn()
    if not opt.partial:
        sensitivity()
