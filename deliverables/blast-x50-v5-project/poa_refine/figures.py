"""Publication-size static figures from held-out estimates and the audit trail."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .base import OUT
from .review import REVIEW

FIG = OUT / "figures"
INK = "#14374C"
MUTED = "#536E7B"
TEAL = "#007D70"
BLUE = "#306AA3"
AMBER = "#B65321"
SOFT = "#92B8BC"
GRAY = "#BDCFD6"
GRID = "#E4EDF0"
HARD = "#703E75"


def style():
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Noto Sans CJK SC",
                "Droid Sans Fallback",
                "DejaVu Sans",
            ],
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titlecolor": INK,
            "axes.titleweight": "normal",
            "axes.labelcolor": MUTED,
            "axes.labelsize": 10,
            "axes.edgecolor": GRAY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "text.color": INK,
            "axes.unicode_minus": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.65,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "legend.handlelength": 1.55,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.4,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def title(ax, text):
    ax.set_title(text, loc="left", pad=9)


def finish(pdf, fig, key):
    pdf.savefig(fig, bbox_inches="tight", pad_inches=0.075)
    fig.savefig(FIG / (key + ".png"), dpi=260, bbox_inches="tight", pad_inches=0.075)
    plt.close(fig)


def scatter(pdf, f):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.18), layout="constrained", sharey=True)
    cuts = [f[f.task.eq("fixed") & f.role.eq(role)] for role in ["train", "test"]]
    cuts.append(f[f.task.str.startswith("cv_") & f.role.eq("test")])
    for i, (ax, part, lab) in enumerate(
        zip(axes, cuts, ["固定训练", "固定测试", "20 次五折"], strict=True)
    ):
        y, p = part.typical, part.batch
        r = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        lim = 0.96
        ax.set_aspect("equal")
        ax.set(
            xlim=(0, lim),
            ylim=(0, lim),
            xticks=np.arange(0, 1, 0.2),
            yticks=np.arange(0, 1, 0.2),
        )
        ax.plot([0, lim], [0, lim], color=MUTED, ls=(0, (4, 3)), lw=1.1)
        ax.scatter(
            y,
            p,
            c=TEAL if i else BLUE,
            s=19 if i < 2 else 8,
            alpha=0.85 if i < 2 else 0.20,
            linewidths=0,
        )
        ax.set_xlabel("评分典型值 (m)")
        if not i:
            ax.set_ylabel("模型预测 (m)")
        title(ax, lab + "    " + f"{len(part):,} 条")
        ax.text(
            0.065, 0.87, f"R² = {r:.4f}", color=INK, transform=ax.transAxes, fontsize=11
        )
        if i == 2:
            out = part[(y - p).abs().ge(0.20)]
            ax.scatter(out.typical, out.batch, marker="x", s=22, lw=0.95, c=AMBER)
            ax.text(
                0.96,
                0.09,
                f"{len(out)} 条误差 ≥ 0.20 m",
                transform=ax.transAxes,
                color=AMBER,
                ha="right",
                fontsize=9.2,
            )
    finish(pdf, fig, "01-observed")


def shifts(pdf):
    d = pd.read_csv(OUT / "limited/full_train_98.csv")
    d = (
        d.loc[(d.y - d.typical).abs().nlargest(8).index]
        .iloc[::-1]
        .reset_index(drop=True)
    )
    fig, ax = plt.subplots(figsize=(8.75, 3.45), layout="constrained")
    ax.grid(axis="y", visible=False)
    k = np.arange(len(d))
    ax.hlines(k, d.typical, d.y, color=GRAY, lw=1.8)
    for col, color, marker, text, off in [
        ("y", INK, "o", "实测均值", 0),
        ("typical", MUTED, "|", "原典型值", 0),
        ("mild", TEAL, "D", "主树标签", 0.105),
        ("u", AMBER, "^", "原均值限幅", -0.12),
    ]:
        ax.scatter(
            d[col],
            k + off,
            c=color,
            marker=marker,
            s=95 if col == "typical" else 36,
            lw=2.4 if col == "typical" else 0,
            label=text,
            zorder=3,
        )
    ax.set_yticks(k, labels=d.members)
    ax.set(xlabel="X50 (m)", ylim=(-0.6, len(d) - 0.3))
    ax.xaxis.set_major_locator(MaxNLocator(10))
    ax.legend(ncols=4, bbox_to_anchor=(0, 1.02), loc="lower left", borderaxespad=0)
    finish(pdf, fig, "02-labels")


def search(pdf):
    fig, axes = plt.subplots(1, 2, figsize=(8.85, 2.8), layout="constrained")
    for ax, kind, source, step, val, best, metric in [
        (
            axes[0],
            "POA   ·   点预测",
            OUT / "point/batch/fixed/trace.csv",
            "step",
            "objective",
            "best",
            "内层 RMSE (mm)",
        ),
        (
            axes[1],
            "TPE   ·   典型值分布",
            OUT / "interval/batch/typical/fixed/trials.csv",
            "trial",
            "WIS",
            "running_wis",
            "内层 WIS (mm)",
        ),
    ]:
        d = pd.read_csv(source)
        i = d[val].idxmin()
        x = d[step]
        z = 1000 * d[val]
        ax.scatter(x, z, s=11 if len(d) > 50 else 23, alpha=0.68, color=SOFT, lw=0)
        ax.step(x, 1000 * d[best], lw=1.9, color=TEAL, where="post")
        ax.scatter([x[i]], [z[i]], s=37, c=AMBER, lw=0, zorder=3)
        ax.set_ylabel(metric)
        ax.set_xlabel("已评价的不同参数组合数")
        title(ax, kind + f"    第 {x[i]} 组最优")
        ax.set_xticks([1, 60, 120, 180, 240] if len(d) > 50 else [1, 8, 16, 24, 32])
        ax.yaxis.set_major_locator(MaxNLocator(5))
    finish(pdf, fig, "03-search")


def direction(pdf):
    fig, axes = plt.subplots(
        1, 2, figsize=(8.9, 3.08), layout="constrained", sharey=True
    )
    tab = pd.read_csv(OUT / "limited/full_train_98.csv")
    j = int(tab[tab.members.eq("Db2")].group.iloc[0])
    with np.load(OUT / "ice_full.npz") as ice:
        for axis, (field, desc) in zip(
            axes, [("pf", "单耗 Pf (kg/m³)"), ("x_b", "原岩块度 Xb (m)")], strict=True
        ):
            x = ice[field]
            for name, color, style, lab in [
                ("batch", TEAL, "-", "批量版"),
                ("guarded", BLUE, "--", "同批方向版"),
                ("mono", HARD, ":", "单行方向版"),
            ]:
                v = ice[f"{name}_{field}"][j]
                axis.plot(x, v, color=color, ls=style, lw=1.85, label=lab)
            position = tab[tab.group == j][field].iat[0]
            axis.axvline(position, lw=1.1, ls=(0, (2, 2)), color=AMBER)
            axis.set_xlabel(desc)
            title(axis, "Pf 方向应非增" if field == "pf" else "Xb 方向应非减")
            axis.yaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_ylabel("Db2 的条件预测 (m)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    finish(pdf, fig, "04-ice")


def stability(pdf):
    f = pd.read_csv(REVIEW / "per_repeat.csv")
    f = f[f.target.eq("typical")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.95, 3.05), layout="constrained")
    for lab, marker, color, name in [
        ("cv", "o", TEAL, "原种子"),
        ("fresh", "s", BLUE, "新增种子"),
    ]:
        d = f[f.scope.eq(lab)].pivot(index="repeat", columns="method", values="rmse")
        delta = (d.poa - d.batch) * 1000
        a.scatter(
            np.arange(1, 21) + (-0.12 if lab == "cv" else 0.12),
            delta,
            marker=marker,
            c=color,
            s=25,
            lw=0,
            label=name,
            zorder=3,
        )
    a.axhline(0, color=INK, lw=0.9)
    a.set(
        xlabel="重复次序", ylabel="论文版减批量版 RMSE (mm)", xticks=[1, 5, 10, 15, 20]
    )
    a.legend(ncols=2, loc="upper left")
    a.set_ylim(top=max(a.get_ylim()[1] * 1.27, 25))
    title(a, "每轮按相同外折配对")
    r = f[(f.scope == "ward") & (f.method == "batch")].r2
    z = f[(f.scope == "fixed") & (f.method == "batch")].r2.iloc[0]
    b.grid(axis="x", visible=False)
    b.hist(r, bins=np.arange(0.60, 1.002, 0.02), rwidth=0.89, color=SOFT)
    b.axvline(r.median(), c=TEAL, lw=2, label=f"中位数 {r.median():.3f}")
    b.axvline(z, c=AMBER, lw=1.8, ls="--", label=f"原划分 {z:.3f}")
    b.set(xlabel="批量版测试 R²", ylabel="划分次数", xlim=(0.595, 1.002))
    b.legend(loc="upper left")
    b.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    title(b, "200 次同配额重划分")
    finish(pdf, fig, "05-repeats")


def composition(pdf):
    h = pd.read_csv(REVIEW / "peers/scores.csv")
    h = h[h.method == "batch"]
    fig, axes = plt.subplots(
        1, 2, figsize=(8.95, 3.05), layout="constrained", sharey=True
    )
    for ax, k, label in zip(
        axes, ["cv20", "fresh20"], ["原 20 次五折", "新增 20 次五折"], strict=True
    ):
        d = h[h.scope == k]
        for t, color, marker, name in [
            ("typical", TEAL, "o", "对典型值"),
            ("y", AMBER, "s", "对实测均值"),
        ]:
            line = d[d.target == t].set_index("cohort").loc[[1, 2, 3, 0]]
            vals = line.rmse.to_numpy() * 1000
            loc = np.arange(4)
            ax.plot(loc, vals, color=color, lw=1.7, marker=marker, ms=5, label=name)
            for j, v in enumerate(vals):
                if t == "y" and j == 0:
                    continue
                ax.text(
                    j,
                    v + (2.3 if t == "y" else -4.4),
                    f"{v:.1f}",
                    ha="center",
                    color=color,
                    fontsize=9,
                )
        ax.set_xticks(np.arange(4), labels=["单独", "两组", "三组", "全部"])
        ax.set(xlim=(-0.3, 3.3), ylim=(31, 90))
        title(ax, label + f"    {d.focal.iloc[0]:,} 条")
    axes[0].set_ylabel("RMSE (mm)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2
    )
    finish(pdf, fig, "06-peers")


def influence(pdf, f):
    v = pd.read_csv(REVIEW / "influence.csv")
    d = v[(v.scope == "cv20") & (v["rank"] <= 7)].sort_values("rank", ascending=False)
    cases = f[(f.role == "test") & f.task.str.startswith("cv_") & f.group.isin(d.group)]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(8.85, 3.37), layout="constrained", width_ratios=[0.91, 1.3]
    )
    k = np.arange(len(d))
    a.grid(axis="y", visible=False)
    a.barh(
        k,
        d.fraction_sse * 100,
        height=0.53,
        color=[TEAL if num <= 3 else SOFT for num in d["rank"]],
    )
    for i, v in enumerate(d.fraction_sse):
        a.text(100 * v + 0.25, i, f"{100 * v:.1f}%", va="center", fontsize=9)
    a.set_xlim(0, d.fraction_sse.max() * 123)
    a.set_yticks(k, labels=d.members)
    a.set_xlabel("占全部平方误差的百分比")
    title(a, "误差贡献最大的七组")
    b.set_yticks(k, labels=d.members)
    b.grid(axis="y", visible=False)
    for m, color, marker, desc, j in [
        ("typical", BLUE, "o", "评分值", 0.115),
        ("batch", TEAL, "D", "预测值", -0.115),
    ]:
        y = cases.groupby("group")[m].agg(["mean", "min", "max"]).loc[d.group]
        b.hlines(k + j, y["min"], y["max"], colors=color, lw=1.9)
        b.scatter(y["mean"], k + j, c=color, marker=marker, lw=0, s=26, label=desc)
    b.scatter(d.y, k, marker="|", s=63, color=AMBER, lw=2, label="实测均值")
    b.set_xlabel("X50 (m)")
    b.legend(loc="lower center", bbox_to_anchor=(0.49, 1.0), ncols=3)
    for ax in (a, b):
        ax.set_ylim(-0.55, len(d) - 0.55)
    finish(pdf, fig, "07-errors")


def intervals(pdf):
    d = pd.read_csv(OUT / "interval_summary.csv")
    f = d[(d.method == "batch") & (d.scope == "cv20")].set_index("target")
    s = np.array([80, 85, 90, 95])
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.9, 3.3), layout="constrained")
    a.plot([79, 96], [79, 96], ls=(0, (4, 3)), color=MUTED, lw=1)
    for k, color, mark, lab in [
        ("typical", TEAL, "o", "典型值区间对典型值"),
        ("event", BLUE, "s", "实测区间对单次实测"),
        ("typical_for_event", AMBER, "^", "典型区间对单次实测"),
    ]:
        v = f.loc[k]
        a.plot(
            s,
            [100 * v[f"picp{i}"] for i in s],
            marker=mark,
            color=color,
            lw=1.85,
            ms=5,
            label=lab,
        )
        if k != "typical_for_event":
            b.plot(
                s,
                [1000 * v[f"mpiw{i}"] for i in s],
                marker=mark,
                color=color,
                lw=1.85,
                ms=5,
            )
    for ax in (a, b):
        ax.set_xticks(s)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_xlabel("标称覆盖率")
    a.set_ylim(68, 99)
    a.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    title(a, "实际覆盖率")
    title(b, "平均区间宽度 (mm)")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    finish(pdf, fig, "08-coverage")


def fixed(pdf):
    d = pd.read_csv(OUT / "replay/fixed/batch/conditions.csv")
    d = d[d.subset.eq("new")].sort_values("x50_typical_m")
    fig, ax = plt.subplots(figsize=(8.9, 3.66), layout="constrained")
    z = np.arange(len(d))
    ax.vlines(
        z,
        d.typical_lo80_m,
        d.typical_hi80_m,
        lw=5.5,
        color="#9BCBC7",
        label="80% 典型值区间",
    )
    ax.scatter(z, d.x50_typical_m, s=23, color=TEAL, lw=0, label="点预测", zorder=3)
    ax.scatter(
        z,
        d.typical_m,
        s=25,
        color=INK,
        lw=1.3,
        marker="x",
        label="评分典型值",
        zorder=4,
    )
    ax.scatter(
        z, d.mean_m, s=15, marker="D", color=AMBER, lw=0, label="实测均值", zorder=4
    )
    ax.grid(axis="x", visible=False)
    ax.set_xticks(
        z,
        labels=d.members.str.replace("|", " / ", regex=False),
        rotation=47,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_ylabel("X50 (m)")
    ax.set_xlim(-0.5, len(d) - 0.5)
    ax.set_ylim(0, max(d.typical_hi80_m.max(), d.mean_m.max()) * 1.08)
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, 1.015), borderaxespad=0)
    finish(pdf, fig, "09-fixed")


def light(pdf):
    """Compare models within each reference, keeping raw observations visible."""
    d = pd.read_csv(OUT / "lightmat/metrics.csv")
    d = d.loc[d.role == "test"].set_index(["scope", "target", "method"])
    targets = ["typical", "light", "mean", "event"]
    pos = np.arange(len(targets))[::-1]
    fig, axes = plt.subplots(
        1, 2, figsize=(8.95, 3.2), layout="constrained", sharey=True, sharex=True
    )
    for ax, scope, name in zip(
        axes, ["cv20", "fresh20"], ["原 20 次五折", "新增 20 次五折"], strict=True
    ):
        title(ax, name)
        ax.grid(visible=False, axis="y")
        for y in pos[:-1]:
            ax.axhline(y - 0.5, lw=0.65, color=GRID)
        for method, label, color, marker, delta in [
            ("batch", "同批 batch", TEAL, "o", 0.23),
            ("lightmat", "单行 lightmat", BLUE, "s", 0),
            ("v2_material_raw", "原均值材料单行版", AMBER, "^", -0.23),
        ]:
            values = np.array(
                [1000 * d.loc[(scope, target, method), "rmse"] for target in targets]
            )
            ax.scatter(
                values,
                pos + delta,
                marker=marker,
                color=color,
                lw=0,
                s=34,
                label=label,
                zorder=3,
            )
            for x, y in zip(values, pos + delta, strict=True):
                ax.text(x + 0.95, y, f"{x:.1f}", va="center", fontsize=8.6, color=color)
        ax.set_yticks(
            pos, labels=["典型值 a", "轻度处理值 u", "实测均值 y", "单次实测"]
        )
        ax.set(
            xlabel="RMSE (mm)",
            xlim=(47, 90.5),
            ylim=(-0.49, 3.49),
            xticks=[50, 60, 70, 80, 90],
        )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    finish(pdf, fig, "10-light")


def run():
    style()
    FIG.mkdir(exist_ok=True, parents=True)
    f = pd.read_csv(
        REVIEW / "predictions.csv.gz",
        usecols=["task", "group", "role", "members", "batch", "typical"],
    )
    with PdfPages(
        FIG / "X50-figures.pdf",
        metadata={"Title": "X50 批内典型值研究图表", "Author": "X50 研究项目"},
    ) as pdf:
        scatter(pdf, f)
        shifts(pdf)
        search(pdf)
        direction(pdf)
        stability(pdf)
        composition(pdf)
        influence(pdf, f)
        intervals(pdf)
        fixed(pdf)
        light(pdf)
    print(FIG)


if __name__ == "__main__":
    run()
