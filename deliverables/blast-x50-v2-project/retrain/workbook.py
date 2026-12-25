"""Review workbook with in-sheet formulas and row-level, fold-exclusive references."""

from pathlib import Path

import numpy as np
import pandas as pd
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name

from retrain.base import DATA, FIELDS, RESULTS

FILE = RESULTS / "X50重训结果.xlsx"
NAVY, INK, GREY, TEAL, BLUE, AMBER = (
    "#14354C",
    "#16364D",
    "#436075",
    "#006B60",
    "#245799",
    "#A23D19",
)
NUM = {
    "m": "0.00000",
    "r": "0.0000",
    "n": "0",
    "p": "0.0%",
    "i": "0.00",
    "d": "+0.00000;-0.00000;0.00000",
    "t": "General",
}
# Row indices in all detail sheets. Source group, repeat and fold identifiers start at 0.
HEAD = 3
FIRST = HEAD + 2
LABELS = {
    "observed": "原工况均值",
    "lite": "温和调整",
    "bounded": "限幅调整",
    "consensus": "组合平均",
    "typical": "固定分批",
}
FEATURE = dict(
    zip(FIELDS, ["S/B", "H/B", "B/D", "T/B", "Pf (kg/m³)", "Xb (m)", "E (GPa)"])
)
SOURCES = {"five": "实测五折", "random": "典型三折", "replay": "回放20组"}
LINES = [
    ("five", "observed", "point_raw"),
    ("five", "observed", "point"),
    ("five", "observed", "point_adjusted"),
    ("five", "observed", "xgb_mix"),
    ("random", "consensus", "mean_e"),
    ("random", "consensus", "con_raw"),
    ("random", "consensus", "consensus"),
    ("random", "consensus", "consensus_pso"),
    ("random", "observed", "consensus"),
    ("random", "observed", "point"),
    ("replay", "observed", "old_xgb"),
    ("replay", "observed", "original_views"),
    ("replay", "observed", "xgb_mix"),
    ("replay", "consensus", "consensus"),
]
START = 5


def get(name):
    return pd.read_csv(RESULTS / name)


def main_sources():
    f = get("review/common_predictions.csv.gz").query("suite=='five'").copy()
    s = (
        get("consensus/swarm_predictions.csv.gz")
        .query("suite=='random'")
        .rename(
            columns={
                "consensus": "typical_ref",
                "fixed": "consensus",
                "strong": "consensus_pso",
                "pure": "consensus_only",
            }
        )
    )
    replay = get("review/comparison_20.csv").rename(
        columns={"consensus_reference_m": "typical_ref", "observed_xgb": "old_xgb"}
    )
    a = get("contrast/predictions.csv.gz")
    keys = ["suite", "repeat", "fold", "group", "members", "observed"]

    # Join using identifiers, then check original response values independently.
    def match(z, columns):
        sub = a[a.suite == z.suite.iloc[0]]
        j = z.merge(
            sub[keys + columns],
            on=keys[:-1],
            how="inner",
            validate="one_to_one",
            suffixes=("", "_control"),
        )
        assert len(j) == len(z)
        np.testing.assert_allclose(j.observed, j.observed_control, atol=1e-12, rtol=0)
        return j

    f = match(f, ["mean_e", "point_raw", "point_adjusted"])
    s = match(s, ["point", "mean_e", "con_raw", "con_adjusted"])
    assert len(f) == len(s) == 1960 and len(replay) == 20
    return {"five": f, "random": s, "replay": replay}


class Book:
    def __init__(self, file: Path):
        self.wb = xlsxwriter.Workbook(
            file, {"strings_to_urls": False, "strings_to_formulas": False}
        )
        self.wb.set_properties(
            {"title": "X50 重训结果与标签对照", "author": "X50 研究项目"}
        )
        self.title = self.style(
            bg_color=NAVY, font_color="white", font_size=16, bold=True, indent=1
        )
        self.info = self.style(bg_color="#ECF4F7", font_color=GREY, indent=1)
        self.band = self.style(
            bg_color=TEAL, font_color="white", font_size=11, bold=True, indent=1
        )
        self.warn = self.style(bg_color="#FFF0E6", font_color=AMBER, indent=1)
        self.alert = self.wb.add_format(
            {"bg_color": "#FFE4D6", "font_color": AMBER, "bold": True}
        )
        self.formats = {}
        self.heads = {
            c: self.style(
                bg_color=c,
                font_color="white",
                bold=True,
                align="center",
                text_wrap=True,
            )
            for c in [NAVY, TEAL, BLUE, AMBER]
        }
        self.refs = {}

    def style(self, **kw):
        return self.wb.add_format(
            dict(
                {
                    "font_name": "Microsoft YaHei",
                    "font_color": INK,
                    "font_size": 10,
                    "valign": "vcenter",
                    "align": "left",
                },
                **kw,
            )
        )

    def field(self, kind, row, tint=""):
        key = (kind, row % 2, tint)
        if key not in self.formats:
            palette = {
                TEAL: ["#DEF3ED", "#E9F7F3"],
                BLUE: ["#E5EFFC", "#F0F6FD"],
                AMBER: ["#FFECE0", "#FFF5EF"],
                "": ["#F0F5F7", "#FFFFFF"],
            }
            self.formats[key] = self.style(
                num_format=NUM[kind],
                align="left" if kind == "t" else "right",
                indent=1,
                font_color=tint or INK,
                bg_color=palette[tint][row % 2],
                bold=bool(tint),
            )
        return self.formats[key]

    def sheet(self, name, accent=TEAL):
        sh = self.wb.add_worksheet(name)
        sh.hide_gridlines(2)
        sh.set_tab_color(accent)
        sh.set_landscape()
        sh.set_paper(9)
        sh.fit_to_pages(1, 0)
        sh.set_margins(0.25, 0.25, 0.4, 0.45)
        sh.set_footer("&L爆破块度 X50    /    第二轮重训&R&A     &P / &N")
        sh.set_default_row(19)
        sh.set_zoom(90)
        return sh

    def detail(
        self, name, title, note, frame, cols, freeze=2, accent=TEAL, high=(), flags=()
    ):
        sh = self.sheet(name, accent)
        end = len(cols) - 1
        sh.merge_range(0, 0, 0, end, title, self.title)
        sh.set_row(0, 34)
        sh.merge_range(1, 0, 1, end, note, self.info)
        sh.set_row(1, 25)
        sh.set_row(2, 6)
        sh.set_row(HEAD, 32)
        identifiers = [c[0] for c in cols]
        assert len(identifiers) == len(set(identifiers))
        self.refs[name] = {}
        for j, (key, label, width, kind) in enumerate(cols):
            sh.set_column(j, j, width)
            tint = accent if key in high else NAVY
            sh.write(HEAD, j, label, self.heads[tint])
            letter = xl_col_to_name(j)
            self.refs[name][key] = (
                f"'{name}'!${letter}${FIRST}:${letter}${FIRST + len(frame) - 1}"
            )
            if key in flags:
                sh.conditional_format(
                    HEAD + 1,
                    j,
                    HEAD + len(frame),
                    j,
                    {
                        "type": "formula",
                        "criteria": f"=ABS({letter}{FIRST})>0.1000000001",
                        "format": self.alert,
                    },
                )
        for r, vals in enumerate(
            frame[identifiers].itertuples(index=False, name=None), HEAD + 1
        ):
            for c, val in enumerate(vals):
                key, _, _, kind = cols[c]
                fmt = self.field(kind, r, accent if key in high else "")
                if pd.isna(val):
                    sh.write_blank(r, c, None, fmt)
                else:
                    sh.write(r, c, val, fmt)
        sh.autofilter(HEAD, 0, HEAD + len(frame), end)
        sh.repeat_rows(0, HEAD)
        sh.freeze_panes(HEAD + 1, freeze)
        sh.print_area(0, 0, HEAD + len(frame), end)
        return sh

    def cover(self, sh, src):
        widths = [22, 21, 22, 13, 15, 15, 14, 16]
        for j, w in enumerate(widths):
            sh.set_column(j, j, w)

        def across(r, txt, style, height=24):
            sh.merge_range(r, 0, r, 7, txt, style)
            sh.set_row(r, height)

        def head(r, labels):
            sh.set_row(r, 23)
            for j, name in enumerate(labels):
                sh.write(r, j, name, self.heads[NAVY])

        across(0, "爆破块度 X50    /    降离散重训与实测复核", self.title, 36)
        across(
            1,
            "110 条实测合为 98 个不同输入工况。20 轮验证中每组预测 20 次，所有分数都由逐次折外结果合并计算。",
            self.info,
        )
        across(
            2,
            "组合平均典型值由验证批的实测独立平滑得到。原工况均值保留原实测信息。两种评分对应不同预测目标。",
            self.warn,
        )
        across(
            3,
            "01    /    模型表现      ·      指标公式链接到逐组预测表，偏差为预测减参考",
            self.band,
        )
        head(
            4,
            [
                "验证方式",
                "计分目标",
                "模型",
                "预测数",
                "RMSE (m)",
                "MAE (m)",
                "R²",
                "偏差 (m)",
            ],
        )
        for i, (suite, ref, model) in enumerate(LINES, START):
            key = SOURCES[suite]
            z = src[suite]
            actual = "observed" if ref == "observed" else "typical_ref"
            y = z[actual].to_numpy()
            err = z[model].to_numpy() - y
            yref, pref = self.refs[key][actual], self.refs[key][model]
            tint = {
                START + 1: BLUE,
                START + 6: TEAL,
                START + 8: AMBER,
                START + 12: BLUE,
            }.get(i, "")
            for j, val in enumerate(
                [
                    {
                        "five": "20 次五折",
                        "random": "20 次 E 均衡三折",
                        "replay": "原 78/20 回放",
                    }[suite],
                    "原工况均值" if ref == "observed" else "组合平均典型值",
                    model,
                ]
            ):
                sh.write(i, j, val, self.field("t", i, tint))
            sums = f"SUMXMY2({yref},{pref})"
            for j, (expr, kind, value) in enumerate(
                [
                    (f"COUNT({yref})", "n", len(y)),
                    (f"SQRT({sums}/D{i + 1})", "m", np.sqrt((err**2).mean())),
                    (f"SUMPRODUCT(ABS({pref}-{yref}))/D{i + 1}", "m", abs(err).mean()),
                    (f"1-{sums}/DEVSQ({yref})", "r", 1 - (err**2).mean() / y.var()),
                    (f"AVERAGE({pref})-AVERAGE({yref})", "d", err.mean()),
                ],
                3,
            ):
                sh.write_formula(
                    i, j, "=" + expr, self.field(kind, i, tint), float(value)
                )
        across(
            19,
            "02    /    训练标签变化      ·      全量 98 组用于部署，交叉验证时每折重新计算",
            self.band,
        )
        head(
            20,
            [
                "版本",
                "调整组数",
                "平均绝对改动 (m)",
                "最大 (m)",
                "改动 > 10 cm",
                "同 E 标准差",
                "降幅",
                "值 > 0.70 m",
            ],
        )
        a = get("review/adjustment_summary.csv")
        for i, g in enumerate(a.itertuples(), 21):
            for j, (v, k) in enumerate(
                [
                    (LABELS[g.model], "t"),
                    (g.modified, "n"),
                    (g.mean_abs_change, "m"),
                    (g.max_abs_change, "m"),
                    (g.over_10cm, "n"),
                    (g.within_e_sd, "m"),
                    (g.sd_reduction, "p"),
                    (g.above_70cm, "n"),
                ]
            ):
                sh.write(
                    i, j, v, self.field(k, i, TEAL if g.model == "consensus" else "")
                )
        across(26, "03    /    如何使用", self.band)
        across(
            27,
            "point 用于预测实测均值。point_raw 与 point_adjusted 只换训练标签，分别用原均值和温和版。",
            self.info,
        )
        across(
            28,
            "consensus 用于预测平滑典型值。con_raw 是同结构原标签对照，mean_e 只用相同 E 的训练均值。",
            self.info,
        )
        across(
            29,
            "固定 20 组已查看且没有超过 0.70 m 的工况。xgb_mix 在另 200 次同配额重划分中的 R² 中位数为 0.8431。",
            self.warn,
        )
        across(
            30,
            "组合平均版将 5 个高值全部压至 0.70 m 以下。点击下方工作表查看全部实测、改动、折外预测和误差来源。",
            self.warn,
        )
        sh.freeze_panes(5, 0)
        sh.fit_to_pages(1, 1)
        sh.print_area(0, 0, 30, 7)


def write_details(b, src):
    group = [("group", "组号", 10, "n"), ("members", "原始编号", 23, "t")]
    rep = [("repeat", "轮次", 10, "n"), ("fold", "折号", 10, "n")]
    n = ("n", "次数", 9, "n")
    feat = [(k, FEATURE[k], max(11, len(FEATURE[k]) + 6), "i") for k in FIELDS]
    raw = ("observed", "实测均值", 14, "m")
    tref = ("typical_ref", "典型参考", 14, "m")

    def preds(names):
        return [(k, k, max(14, len(k) + 6), "m") for k in names.split()]

    f = pd.read_csv(DATA / "conditions_98.csv")
    changes = [("observed_m", "实测均值", 14, "m")]
    for k in ["lite", "bounded", "consensus", "typical"]:
        changes.extend(
            [
                (k + "_m", LABELS[k], 14, "m"),
                (k + "_delta_m", LABELS[k] + "改动", 16, "d"),
            ]
        )
    b.detail(
        "工况98组",
        "98 个工况    /    四种建模标签与原始实测均值",
        "改动为处理值减工况均值，橙色格表示绝对值超过 0.10 m。原始单位同输入表。全量处理值只用于最终拟合，不能直接拆分验证。",
        f,
        [
            *group,
            n,
            ("observations", "逐次实测 (m)", 25, "t"),
            *changes,
            ("bounded_limit_m", "限幅上限", 14, "m"),
            ("n_combinations", "参与组合数", 14, "n"),
            ("batch", "固定批次", 12, "t"),
            *feat,
        ],
        high=("observed_m", "consensus_m"),
        flags=[k + "_delta_m" for k in LABELS if k != "observed"],
    )
    e = pd.read_csv(DATA / "changes_110.csv")
    cols = [
        ("sample_id", "原始编号", 14, "t"),
        group[0],
        ("repeat_count", "组内次数", 13, "n"),
        ("x50_m", "单次实测", 14, "m"),
        ("target_group_m", "实测均值", 14, "m"),
    ]
    delta = []
    for k in ["lite", "bounded", "consensus", "typical"]:
        dl = ("" if k == "bounded" else k + "_") + "event_delta_m"
        cols.extend(
            [
                ("target_" + k + "_m", LABELS[k], 14, "m"),
                (dl, LABELS[k] + "差值", 16, "d"),
            ]
        )
        delta.append(dl)
    b.detail(
        "实测110条",
        "每条原始实测的去向    /    110 条均保留",
        "差值为建模标签减单次实测，与按工况均值计算的改动不同。橙色格表示绝对值超过 0.10 m。组号用于关联其他工作表。",
        e,
        [*cols, *feat],
        high=["x50_m", "target_group_m"],
        flags=delta,
        accent=BLUE,
    )
    b.detail(
        SOURCES["replay"],
        "固定 78/20 回放    /    20 个留出工况对应 21 条实测",
        "旧划分已用于研究，不能作为新独立测试。典型参考在这 20 组内重算。原始实测均值不变。各预测列均为米。",
        src["replay"],
        [
            *group,
            n,
            raw,
            tref,
            *preds(
                "old_xgb original_views bounded_xgb xgb_mix tpe_xgb point consensus consensus_only consensus_pso"
            ),
            ("xgb_mix_error_m", "xgb_mix 对实测均值误差", 18, "d"),
            ("consensus_error_vs_observed_m", "consensus 对实测均值误差", 20, "d"),
            ("consensus_error_vs_typical_m", "consensus 对典型值误差", 20, "d"),
        ],
        high=["xgb_mix", "consensus"],
        accent=BLUE,
        flags=[
            "xgb_mix_error_m",
            "consensus_error_vs_observed_m",
            "consensus_error_vs_typical_m",
        ],
    )
    b.detail(
        SOURCES["five"],
        "工况实测均值    /    20 次五折，共 1,960 次折外预测",
        "组号、轮次、折号从 0 开始。point_raw 和 point_adjusted 是同一结构使用 0% 和 100% 温和版的对照。历史误差只使用当前训练折。",
        src["five"],
        [
            *group,
            *rep,
            raw,
            *preds(
                "point point_raw point_adjusted old_material lite point_pso mean_e old_xgb original_views xgb_mix tpe_xgb consensus"
            ),
            ("same_e_n", "同 E 数量", 13, "n"),
            ("risk_m", "同 E 历史误差", 16, "m"),
        ],
        high=["observed", "point"],
        accent=BLUE,
    )
    b.detail(
        SOURCES["random"],
        "组合平均典型值    /    20 次按 E 均衡三折，共 1,960 次折外预测",
        "训练与验证分别处理。con_raw 和 con_adjusted 保留同一结构，改用 0% 和 100% 组合平均标签。consensus_only 只取处理版材料校准分量。",
        src["random"],
        [
            *group,
            *rep,
            ("e_gpa", "E (GPa)", 13, "i"),
            raw,
            tref,
            *preds(
                "consensus consensus_only consensus_pso con_raw con_adjusted mean_e point"
            ),
        ],
        high=["typical_ref", "consensus"],
    )
    z = get("ablation/scores_200.csv")
    table = pd.DataFrame({"seed": sorted(z.seed.unique())})
    cols = [("seed", "重划分种子", 16, "n")]
    for key in ["xgb_mix", "point", "original_views", "old_xgb"]:
        w = z.loc[z.model == key, ["seed", "rmse", "mae", "r2"]]
        table = table.merge(
            w.set_index("seed").add_prefix(key + "_"), on="seed", validate="one_to_one"
        )
        for metric, label in [("rmse", "RMSE"), ("mae", "MAE"), ("r2", "R²")]:
            cols.append(
                (
                    key + "_" + metric,
                    key + "\n" + label,
                    max(15, len(key) + 5),
                    "r" if metric == "r2" else "m",
                )
            )
    b.detail(
        "重划分200次",
        "重新抽取 78 组训练、20 组测试    /    按原 9 簇配额",
        "所有划分均保留。每次全新训练，每行只对该次 20 组未改工况均值评分。RMSE、MAE 单位为米。各次测试集有重叠。",
        table,
        cols,
        freeze=1,
        high=["point_r2", "xgb_mix_r2"],
        accent=BLUE,
    )
    z = (
        get("review/by_condition.csv")
        .query("suite=='five' and model=='point'")
        .sort_values("sse_fraction", ascending=False)
    )
    b.detail(
        "误差来源",
        "默认模型 point    /    按总平方误差贡献从高到低排序",
        "误差来自每组 20 次折外预测。平均预测只作展示。偏差为平均预测减实测均值，全部长度以米计。预警指同 E 资料不足或历史误差偏大。",
        z,
        [
            *group,
            ("e_gpa", "E (GPa)", 13, "i"),
            raw,
            ("avg_prediction", "平均预测", 13, "m"),
            ("min_prediction", "最低预测", 13, "m"),
            ("max_prediction", "最高预测", 13, "m"),
            ("condition_rmse_m", "RMSE", 13, "m"),
            ("condition_mae_m", "MAE", 13, "m"),
            ("bias_m", "平均偏差", 14, "d"),
            ("sse_fraction", "平方误差占比", 17, "p"),
            ("risk_alerts", "预警次数", 13, "n"),
        ],
        flags=["bias_m"],
        high=["sse_fraction"],
        accent=AMBER,
    )
    z = get("scorecard.csv")
    b.detail(
        "模型总表",
        "模型得分    /    不同评价目标与验证方式分列",
        "预测数包含重复轮次。按单次实测评分时，预测映射到各原始记录。实际比较应筛选相同的验证方式和计分目标。最后两列用于定位 CSV。",
        z,
        [
            ("验证方式", "验证方式", 28, "t"),
            ("计分目标", "计分目标", 21, "t"),
            ("model", "模型", 22, "t"),
            ("n", "预测数", 12, "n"),
            ("rmse", "RMSE (m)", 14, "m"),
            ("mae", "MAE (m)", 14, "m"),
            ("r2", "R²", 13, "r"),
            ("bias_m", "偏差 (m)", 14, "d"),
            ("within_5cm", "绝对误差 ≤ 5 cm", 19, "p"),
            ("suite", "划分代码", 16, "t"),
            ("reference", "参考代码", 16, "t"),
        ],
        high=["计分目标"],
        accent=TEAL,
    )


def build():
    src = main_sources()
    tmp = FILE.with_suffix(".tmp.xlsx")
    b = Book(tmp)
    cover = b.sheet("概览", NAVY)
    write_details(b, src)
    b.cover(cover, src)
    b.wb.close()
    tmp.replace(FILE)
    print(FILE)


if __name__ == "__main__":
    build()
