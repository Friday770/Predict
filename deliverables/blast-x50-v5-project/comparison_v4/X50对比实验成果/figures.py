"""Static scientific figures from the same outer-fold tables used by the report."""

import argparse

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

from poa_refine.figures import (
    AMBER,
    BLUE,
    GRAY,
    HARD,
    INK,
    MUTED,
    TEAL,
    plt,
    style,
)

from .common import PRIOR
from .display import (
    ABLATIONS,
    AUX,
    DIST,
    FIG,
    MATCH,
    MODELS,
    NAMES,
    OPT,
    interval,
    point,
    read,
)
from .grid import surface
from .optimizer import DEST, METHODS, SEEDS
from .optimizer import MODELS as TARGETS


def delta_text(value):
    if 0 < abs(value) < 0.005:
        return f"{value:+.3f}"
    return f"{value:+.2f}" if value else "0.00"


def draw_forest(pairs, methods, labels, heading, xtext):
    # x coordinates are signed losses in millimetres. A positive value favours the complete model.
    fig, ax = plt.subplots(figsize=(8.5, 0.325 * len(methods) + 0.85))
    fig.subplots_adjust(left=0.245, right=0.779, top=0.878, bottom=0.18)
    order = pairs.loc[methods]
    lower = order.lo.to_numpy() * 1000
    upper = order.hi.to_numpy() * 1000
    centre = order.point.to_numpy() * 1000
    y = np.arange(len(labels))
    xmin = min(0.0, lower.min())
    xmax = max(0.0, upper.max())
    pad = 0.055 * (xmax - xmin)
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(len(y) - 0.5, -0.55)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.set_yticks(y, labels, fontsize=9.8)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.grid(False, axis="y")
    ax.axvline(0, lw=1.1, color=INK, ls=(0, (3, 2)), zorder=1)
    ax.text(
        0.0,
        1.045,
        heading,
        weight="bold",
        color=INK,
        transform=ax.transAxes,
        fontsize=10.5,
    )
    ax.text(
        1.02,
        1.045,
        "差值及 95% 范围 (mm)",
        color=MUTED,
        transform=ax.transAxes,
        fontsize=9.4,
    )
    for i, (lo, md, hi) in enumerate(zip(lower, centre, upper, strict=True)):
        tint = TEAL if lo > 0 else AMBER if hi < 0 else MUTED
        ax.hlines(i, lo, hi, color=tint, lw=1.7)
        ax.vlines([lo, hi], i - 0.105, i + 0.105, color=tint, lw=1.25)
        ax.scatter(
            [md],
            [i],
            s=38,
            marker="o" if lo > 0 or hi < 0 else "D",
            color=tint,
            edgecolor="white",
            lw=0.65,
            zorder=3,
        )
        ax.text(
            1.02,
            i,
            f"{delta_text(md)}   [{delta_text(lo)}, {delta_text(hi)}]",
            color=tint,
            fontsize=9.4,
            va="center",
            transform=ax.get_yaxis_transform(),
        )
    ax.set_xlabel(xtext, labelpad=5)
    return fig


def forest(first=False):
    tab = read("point_paired")
    methods = (
        [
            "bp",
            "svr",
            "lgb",
            "default",
            "rf",
            "cat",
            "poa",
            "joint_v2_material_raw",
            "equal",
        ]
        if first
        else ABLATIONS[1:]
    )
    labels = [MODELS[m] for m in methods]
    p = tab[
        (tab.scope == "all40")
        & (tab.target == "typical")
        & (tab.unit == "source")
        & (tab.metric == "rmse")
        & (tab.method == "batch")
    ].set_index("control")
    frame = pd.DataFrame({"lo": -p.p975, "point": -p.delta, "hi": -p.p025})
    return draw_forest(
        frame,
        methods,
        labels,
        "典型值 RMSE 差值  ·  合并 40 次五折",
        "对照减批量版 (mm)     正值表示批量版误差较小"
        if first
        else "消融后减完整模型 (mm)     正值表示关闭该环节后误差增大",
    )


def matching():
    fig, ax = plt.subplots(figsize=(8.4, 3.50))
    fig.subplots_adjust(left=0.22, right=0.866, top=0.83, bottom=0.2)
    models = MATCH[::-1]
    y = np.arange(len(models))
    a = np.array([point(x).rmse * 1000 for x in models])
    b = np.array([point("project_" + x).rmse * 1000 for x in models])
    batch = point("batch").rmse * 1000
    ax.set_xlim(min(batch - 1.4, b.min() - 1), max(a.max(), b.max()) + 1.6)
    ax.hlines(y, a, b, color=GRAY, lw=1.9)
    ax.scatter(
        a,
        y,
        facecolor="white",
        edgecolor=BLUE,
        linewidth=1.6,
        s=50,
        zorder=3,
        label="逐行预测",
    )
    ax.scatter(b, y, color=TEAL, marker="D", s=34, zorder=3, label="同批变换后")
    ax.axvline(
        batch,
        color=AMBER,
        lw=1.45,
        ls=(0, (4, 2)),
        label=f"第四轮批量版  {batch:.2f} mm",
    )
    ax.set_ylim(-0.55, len(y) - 0.5)
    ax.grid(False, axis="y")
    ax.set_yticks(y, [MODELS[k] for k in models])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", pad=9)
    ax.text(1.025, 1.062, "变化 (mm)", transform=ax.transAxes, fontsize=9.7)
    for j, d in enumerate(b - a):
        ax.text(
            1.045,
            j,
            f"{d:+.2f}",
            va="center",
            transform=ax.get_yaxis_transform(),
            color=TEAL if d < 0 else AMBER,
        )
    ax.set_xlabel("典型值 RMSE (mm)    ·    越小越好")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=3, fontsize=9.65)
    return fig


SERIES = list(
    zip(
        DIST,
        [MUTED, HARD, BLUE, TEAL],
        ["s", "^", "D", "o"],
        [(0, (3, 2)), (0, (1, 1)), "-", "-"],
    )
)


def coverage():
    fig, axes = plt.subplots(1, 2, figsize=(8.45, 3.32), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.19, top=0.76, wspace=0.105)
    levels = [80, 85, 90, 95]
    for ax, target, label in zip(axes, ["typical", "event"], ["典型值", "单次实测"]):
        ax.plot([78, 97], [78, 97], ls="--", lw=1.2, color=AMBER, label="理想覆盖")
        for m, c, k, ls in SERIES:
            row = interval(m, target=target)
            ax.plot(
                levels,
                [100 * row[f"picp{n}"] for n in levels],
                marker=k,
                markersize=4.2,
                lw=1.7 if m == "batch" else 1.25,
                color=c,
                ls=ls,
                label=NAMES[m],
            )
        ax.set_title(label, loc="left", pad=6, fontsize=11)
        ax.set_xticks(levels)
        ax.set_xlim(78.7, 96.5)
        ax.set_ylim(36, 101)
        ax.set_yticks([40, 50, 60, 70, 80, 90, 100])
        ax.set_xlabel("标称覆盖率 (%)")
    axes[0].set_ylabel("实际覆盖率 (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(
        h[1:] + [h[0]],
        l[1:] + [l[0]],
        loc="upper center",
        bbox_to_anchor=(0.51, 1.025),
        ncol=5,
        fontsize=9.4,
    )
    return fig


def interval_effects():
    a = read("interval_paired")
    rows = a[
        (a.target == "typical")
        & (a.scope == "all40")
        & (a.unit == "source")
        & (a.metric == "wis")
        & (a.control == "batch")
    ].set_index("method")
    m = AUX[1:] + ["rq", "direct_cal", "direct"]
    return draw_forest(
        pd.DataFrame({"lo": rows.p025, "hi": rows.p975, "point": rows.delta}),
        m,
        [NAMES[k] for k in m],
        "典型值 WIS 差值  ·  合并 40 次五折",
        "对照减完整模型 (mm)     正值表示完整模型评分较低",
    )


def probability():
    d = read("reliability")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.35), sharey=True)
    fig.subplots_adjust(left=0.084, right=0.982, bottom=0.19, top=0.76, wspace=0.11)
    for ax, t, lab in zip(axes, ["typical", "event"], ["典型值", "单次实测"]):
        ax.plot([0, 1], [0, 1], color=AMBER, lw=1.25, ls="--", label="理想校准")
        for m, c, k, ls in SERIES:
            if m == "direct_cal":
                continue
            z = d[(d.scope == "all40") & (d.target == t) & (d.method == m)].sort_values(
                "bin"
            )
            ax.plot(
                z.prob,
                z.frequency,
                marker=k,
                color=c,
                linewidth=1.65 if m == "batch" else 1.2,
                linestyle=ls,
                markersize=4.6,
                label=NAMES[m],
            )
        ax.set_title(lab, loc="left", fontsize=11, pad=6)
        ax.set_xticks(np.arange(6) / 5)
        ax.set_yticks(np.arange(6) / 5)
        ax.set_xlim(-0.03, 1.035)
        ax.set_ylim(-0.035, 1.035)
        ax.set_xlabel("分档平均预测超限概率")
    axes[0].set_ylabel("分档实测超限频率")
    h, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        h[1:] + h[:1],
        labels[1:] + labels[:1],
        ncol=4,
        bbox_to_anchor=(0.51, 1.03),
        loc="upper center",
        fontsize=9.7,
    )
    return fig


def optimizer():
    # Average the gap after taking the best loss observed to date within each run.
    fig, axes = plt.subplots(1, 2, figsize=(8.55, 3.15))
    fig.subplots_adjust(left=0.102, right=0.986, bottom=0.20, top=0.74, wspace=0.255)
    ticks = [12, 60, 120, 180, 240]
    for ax, kind, label in zip(axes, TARGETS, ["单调 XGBoost", "第四轮批量版"]):
        logs = []
        for key in PRIOR[1:]:
            optimum = surface(key, kind).mean(1).min()
            for seed in SEEDS:
                with np.load(DEST / kind / key / f"{seed}.npz") as f:
                    assert tuple(f["methods"]) == METHODS
                    logs.append(
                        1000 * (np.minimum.accumulate(f["loss"], axis=1) - optimum)
                    )
        m = np.maximum(0, np.mean(logs, axis=0))
        assert (m[:, 11].max() - m[:, 11].min()) < 1e-12
        for j, (name, c, shape) in enumerate(
            zip(
                METHODS,
                [BLUE, TEAL, AMBER, HARD, "#6F892E", "#A95C7C", "#828991"],
                ["o", "D", "^", "s", "P", "v", "x"],
            )
        ):
            ax.plot(
                range(12, 241),
                m[j, 11:],
                lw=1.6 if j < 2 else 1.1,
                marker=shape,
                markevery=(5 + j * 4, 43),
                markersize=3.8,
                color=c,
                label=OPT[name],
                ls="--" if j == 6 else "-",
            )
        ax.set_xticks(ticks)
        ax.set_xlim(8, 244)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel("已评价的不同参数组合数")
        ax.set_title(label, loc="left", pad=7, fontsize=11)
    axes[0].set_ylabel("距内层最优的 RMSE (mm)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        l,
        ncol=7,
        bbox_to_anchor=(0.515, 1.03),
        loc="upper center",
        fontsize=9.25,
        columnspacing=1.12,
    )
    return fig


def summary_plot():
    labels = ["单次实测", "典型值"]
    targets = ["event", "typical"]
    methods = [
        "poa",
        "flex",
        "guarded",
        "batch",
        "capmat",
        "equal",
        "joint_v2_material_raw",
    ]
    fig, ax = plt.subplots(figsize=(8.45, 3.28))
    fig.subplots_adjust(left=0.24, right=0.963, top=0.84, bottom=0.195)
    y = np.arange(len(methods))
    ys = np.array([[point(k, target=t).r2 for k in methods] for t in targets])
    ax.hlines(y, ys[0], ys[1], color=GRAY, lw=1.5)
    for i, (label, c, mark) in enumerate(zip(labels, [AMBER, TEAL], ["D", "o"])):
        ax.scatter(ys[i], y, color=c, marker=mark, label=label, s=34, zorder=3)
        for j, u in enumerate(ys[i]):
            ax.annotate(
                f"{u:.4f}",
                (u, j),
                xytext=(-6 if i == 0 else 6, 0),
                textcoords="offset points",
                ha="right" if i == 0 else "left",
                va="center",
                color=c,
                fontsize=9.1,
            )
    ax.set_yticks(y, [MODELS[m] for m in methods])
    ax.set_xlim(ys.min() - 0.018, ys.max() + 0.018)
    ax.set_ylim(len(methods) - 0.4, -0.5)
    ax.tick_params(axis="y", pad=8)
    ax.spines["left"].set_visible(False)
    ax.grid(False, axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=10)
    ax.set_xlabel("相同折外预测按两种目标计算的 R²")
    return fig


PAGES = [
    ("01-precision", lambda: forest(True)),
    ("02-matched", matching),
    ("03-components", forest),
    ("04-coverage", coverage),
    ("05-interval", interval_effects),
    ("06-optimization", optimizer),
    ("07-calibration", probability),
    ("08-target", summary_plot),
]


def draw(keys):
    style()
    FIG.mkdir(exist_ok=True, parents=True)
    fn = "X50对比实验图集.pdf" if not keys else "sections.pdf"
    with PdfPages(
        FIG / fn, metadata={"Title": "X50 对比实验", "Author": "X50 研究项目"}
    ) as pdf:
        for name, fn in PAGES:
            if keys and name.split("-")[0] not in keys:
                continue
            fig = fn()
            opts = {"bbox_inches": "tight", "pad_inches": 0.085}
            fig.savefig(FIG / (name + ".png"), dpi=320, **opts)
            fig.savefig(FIG / (name + ".pdf"), **opts)
            pdf.savefig(fig, **opts)
            plt.close(fig)
            print(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", nargs="*")
    draw(parser.parse_args().pages)
