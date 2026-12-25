"""Compare in-sample fit with the exact V2 holdout and repeated validation predictions."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from retrain.ablation import refit
from retrain.base import RESULTS, arr, plans, read
from retrain.consensus import labels
from retrain.contrast import NAMES, compare
from retrain.forecast import Predictor
from retrain.workbook import BLUE, FIRST, NAVY, TEAL, Book

OUT = RESULTS / "X50训练与测试对照.xlsx"
SUITES = {
    "replay": "固定 78/20",
    "three_e": "20 次均衡三折",
    "five": "20 次五折",
    "ten": "20 次十折",
    "full": "全量拟合",
}
N_FOLDS = {"three_e": 3, "five": 5, "ten": 10}
TEST = {"replay": "留出测试", "three_e": "验证折", "five": "验证折", "ten": "验证折"}
MODELS = ("xgb_mix", "consensus", "point")
KEYS = ["suite", "repeat", "fold", "group"]
TARGETS = {"observed": "原始均值", "typical_ref": "平滑典型值", "x50_m": "单次实测"}
PAIRS = [
    ("xgb_mix", "observed"),
    ("consensus", "typical_ref"),
    ("consensus", "observed"),
    ("point", "observed"),
]


def one_fit(args):
    # Inputs to the learner consist only of training targets plus the seven query features.
    x, y, n, q = args
    b = compare((x, y, n, q))
    trees = refit((x, y, n, q))
    return {
        "xgb_mix": trees[:, 1:, :].mean(axis=(1, 2)),
        **{name: b[:, NAMES.index(name)] for name in ("consensus", "point")},
    }


def assemble(workers):
    raw, d = read()
    x, y, n, _ = arr(d)
    tasks = [item for item in plans(d) if item[0] in SUITES]
    jobs = [(x[t], y[t], n[t], x) for *_, t, v in tasks]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(one_fit, jobs))
    frames = []
    for (key, r, k, t, v), p in zip(tasks, results, strict=True):
        np.testing.assert_array_equal(np.sort(np.r_[t, v]), np.arange(len(x)))
        if key in ("replay", "full"):
            # The deployed models supply the reported values. Refits independently check both subsets.
            saved = Predictor("replay" if key == "replay" else "final")
            np.testing.assert_array_equal(saved.support["groups"], t)
            np.testing.assert_allclose(
                saved.support["observed"], y[t], atol=1e-12, rtol=0
            )
            for m in MODELS:
                stored = saved.predict(x, m)
                np.testing.assert_allclose(p[m], stored, atol=1e-11, rtol=0)
                p[m] = stored
        for training, idx in [(True, t), (False, v)]:
            if not len(idx):
                continue
            # Rebuild each target in its own pool after generating predictions.
            typical = labels(x[idx], y[idx], n[idx])[0]["consensus"]
            if training and key in ("replay", "full"):
                np.testing.assert_allclose(
                    typical, saved.support["consensus"], atol=1e-12, rtol=0
                )
            block = d.iloc[idx][["group", "members", "n"]].copy()
            block["suite"] = key
            block["repeat"] = r
            block["fold"] = k
            block["training"] = training
            block["observed"] = y[idx]
            block["typical_ref"] = typical
            for name in MODELS:
                block[name] = p[name][idx]
            frames.append(block)
    z = pd.concat(frames, ignore_index=True)
    assert not z.duplicated(KEYS).any()
    for name, folds in N_FOLDS.items():
        sub = z[z.suite == name]
        assert len(sub) == 20 * folds * 98
        by_group = sub.groupby(["repeat", "group"]).training
        assert (by_group.sum() == folds - 1).all() and (by_group.count() == folds).all()
    held = z[~z.training].set_index(KEYS).sort_index()
    files = [
        ("ablation/predictions.csv.gz", ["observed", "xgb_mix", "point"]),
        (
            "consensus/swarm_predictions.csv.gz",
            ["observed", "typical_ref", "consensus"],
        ),
    ]
    for path, cols in files:
        a = pd.read_csv(RESULTS / path).rename(
            columns={"consensus": "typical_ref", "fixed": "consensus"}
        )
        a["suite"] = a.suite.replace({"random": "three_e"})
        a = a[a.suite.isin(TEST)].set_index(KEYS).sort_index()
        pd.testing.assert_index_equal(held.index, a.index)
        np.testing.assert_allclose(held[cols], a[cols], atol=1e-11, rtol=0)
    print(
        f"PASS {len(tasks)} fits, {len(held)} validation/holdout rows, all three predictions per row matched"
    )
    return raw, z


def statistics(frame, target, model):
    y = frame[target].to_numpy()
    p = frame[model].to_numpy()
    return (
        len(y),
        root_mean_squared_error(y, p),
        mean_absolute_error(y, p),
        r2_score(y, p),
    )


def tabulate(raw, z):
    rows = []
    fold_rows = []
    for mode, design_label in SUITES.items():
        f = z[z.suite == mode]
        for inside, part in f.groupby("training", sort=False):
            role = "训练集" if inside else TEST[mode]
            events = part.merge(
                raw[["group", "sample_id", "x50_m"]], on="group", how="left"
            )
            assert len(events) == part.n.sum()
            for model, target in [*PAIRS, *[(m, "x50_m") for m in MODELS]]:
                block = events if target == "x50_m" else part
                size, rmse, mae, r2 = statistics(block, target, model)
                rows.append(
                    [
                        mode,
                        design_label,
                        role,
                        model,
                        target,
                        TARGETS[target],
                        size,
                        rmse,
                        mae,
                        r2,
                    ]
                )
            if mode in N_FOLDS:
                for (r, k), fold in part.groupby(["repeat", "fold"]):
                    for m, t in PAIRS:
                        fold_rows.append(
                            [
                                design_label,
                                r + 1,
                                k + 1,
                                role,
                                m,
                                TARGETS[t],
                                *statistics(fold, t, m),
                            ]
                        )
    summary = pd.DataFrame(
        rows,
        columns=[
            "suite",
            "design",
            "role",
            "model",
            "reference",
            "target",
            "n",
            "rmse",
            "mae",
            "r2",
        ],
    )
    by_fold = pd.DataFrame(
        fold_rows,
        columns=[
            "design",
            "repeat",
            "fold",
            "role",
            "model",
            "target",
            "n",
            "rmse",
            "mae",
            "r2",
        ],
    )
    card = pd.read_csv(RESULTS / "scorecard.csv")
    for r in summary[summary.role != "训练集"].itertuples():
        ref = {"observed": "observed", "x50_m": "event", "typical_ref": "consensus"}[
            r.reference
        ]
        suite = "random" if r.suite == "three_e" and r.model == "consensus" else r.suite
        a = card[
            (card.suite == suite) & (card.reference == ref) & (card.model == r.model)
        ]
        assert len(a) == 1
        np.testing.assert_allclose(
            a[["n", "rmse", "mae", "r2"]].to_numpy()[0],
            [r.n, r.rmse, r.mae, r.r2],
            atol=1e-11,
            rtol=0,
        )
    print(summary.query("reference!='x50_m'").round(6).to_string(index=False))
    return summary, by_fold


def workbook(summary, by_fold, z):
    tmp = OUT.with_suffix(".tmp.xlsx")
    book = Book(tmp)
    book.wb.set_properties(
        {"title": "X50 训练、留出测试与交叉验证", "author": "X50 研究项目"}
    )
    s = book.sheet("训练与测试", NAVY)
    design = ("design", "实验", 20, "t")
    role = ("role", "数据集", 14, "t")
    model = ("model", "模型", 18, "t")
    target = ("target", "计分目标", 18, "t")
    trial = [("repeat", "轮次", 11, "n"), ("fold", "折号", 10, "n")]
    cols = [
        model,
        target,
        ("n", "预测数", 13, "n"),
        ("rmse", "RMSE (m)", 15, "m"),
        ("mae", "MAE (m)", 15, "m"),
        ("r2", "R²", 13, "r"),
    ]
    book.detail(
        "全部指标",
        "三种计分目标    /    训练、留出与交叉验证",
        "单次实测按原记录逐条计分，原始均值按不同输入工况等权计分。重复交叉验证的预测数包含同一工况在各次拟合中的出现次数。",
        summary,
        [design, role, *cols],
        high=["role"],
    )
    book.detail(
        "分折指标",
        "每一折的训练和验证结果",
        "各折独立拟合。轮次和折号从 1 开始。首页汇总全部逐次预测后计分，直接平均此页各行的 R² 会产生差异。",
        by_fold,
        [design, *trial, role, *cols],
        high=["role"],
    )
    refs = {}
    sizes = {}
    for key, label in SUITES.items():
        for inside, block in z[z.suite == key].groupby("training", sort=False):
            name = {
                "replay": "固定",
                "five": "五折",
                "three_e": "三折",
                "ten": "十折",
                "full": "全量",
            }[key]
            scope = "训练" if inside else TEST[key]
            sheet = name + scope
            count = len(block)
            if key in N_FOLDS:
                count_label = f"{count:,} 次预测"
                ids = trial
            else:
                count_label = f"{count} 组，{int(block.n.sum())} 条实测"
                ids = []
            sizes[key, inside] = count_label
            body = block.copy()
            body[["repeat", "fold"]] += 1
            book.detail(
                sheet,
                f"{label}    /    {scope}    /    {count_label}",
                "单位为米。典型值在相应数据子集内独立构造。工况编号与原处理表一致。各模型只用训练部分拟合。",
                body,
                [
                    ("group", "组号", 10, "n"),
                    ("members", "原始编号", 23, "t"),
                    *ids,
                    ("n", "实测数", 12, "n"),
                    ("observed", "原始均值", 15, "m"),
                    ("typical_ref", "平滑典型值", 16, "m"),
                    *[(m, m, 17, "m") for m in MODELS],
                ],
                high=["observed", "typical_ref"],
                accent=BLUE if inside else TEAL,
            )
            refs[key, inside] = book.refs[sheet]
    for j, w in enumerate([19, 18, 15, 15, 14, 15, 15, 14]):
        s.set_column(j, j, w)

    def band(i, title, fmt, h=21):
        s.merge_range(i, 0, i, 7, title, fmt)
        s.set_row(i, h)

    band(0, "X50    /    训练集与测试、验证结果对照", book.title, 32)
    band(
        1,
        "原始均值由七项输入完全一致的原实测取平均。平滑典型值经过降离散处理，两种目标的得分应分开解读。",
        book.info,
    )
    band(
        2,
        "固定 20 组已在前期查看，未包含实测均值超过 0.70 m 的工况。所有 5 个高值都在固定训练集。",
        book.warn,
    )
    s.merge_range(3, 0, 3, 1, "计分口径", book.heads[NAVY])
    s.merge_range(3, 2, 3, 4, "训练集    /    样本内拟合", book.heads[BLUE])
    s.merge_range(3, 5, 3, 7, "留出测试集或验证折", book.heads[TEAL])
    for j, label in enumerate(["模型", "参考值", *(["RMSE (m)", "MAE (m)", "R²"] * 2)]):
        s.write(4, j, label, book.heads[NAVY if j < 2 else BLUE if j < 5 else TEAL])
    pos = 5
    check = {}
    lookup = summary.set_index(["suite", "role", "model", "reference"])
    for key, label in SUITES.items():
        note = f"{label}    /    训练 {sizes[key, True]}"
        if key in TEST:
            note += f"    /    {TEST[key]} {sizes[key, False]}"
        else:
            note += "    /    全部工况参与拟合，无留出集"
        band(pos, note, book.band)
        pos += 1
        for m, t in PAIRS:
            s.write(pos, 0, m, book.field("t", pos))
            s.write(
                pos,
                1,
                TARGETS[t],
                book.field("t", pos, TEAL if t == "typical_ref" else ""),
            )
            for inside, start in [(True, 2), (False, 5)]:
                if (key, inside) not in refs:
                    for col in range(start, start + 3):
                        s.write(pos, col, "—", book.field("t", pos))
                    continue
                columns = refs[key, inside]
                a, p = columns[t], columns[m]
                sq = f"SUMXMY2({a},{p})"
                formulas = [
                    f"SQRT({sq}/COUNT({a}))",
                    f"SUMPRODUCT(ABS({p}-{a}))/COUNT({a})",
                    f"1-{sq}/DEVSQ({a})",
                ]
                role_name = "训练集" if inside else TEST[key]
                values = lookup.loc[
                    (key, role_name, m, t), ["rmse", "mae", "r2"]
                ].values
                for j, (fn, value) in enumerate(zip(formulas, values, strict=True)):
                    fmt = book.field(
                        "r" if j == 2 else "m",
                        pos,
                        (BLUE if inside else TEAL) if j == 2 else "",
                    )
                    s.write_formula(pos, start + j, "=" + fn, fmt, float(value))
                    check[pos + 1, start + j + 1] = float(value)
            pos += 1
    band(
        pos,
        "交叉验证对全部逐次预测合并计分。同一工况在 20 轮中各验证 20 次，折内训练预测包含多次重复。",
        book.info,
    )
    band(
        pos + 1,
        "三折按弹性模量 E 均衡划分。训练指标衡量对已知数据的拟合程度，预测新工况时应优先参考验证折。",
        book.info,
    )
    s.freeze_panes(5, 2)
    s.print_area(0, 0, pos + 1, 7)
    s.fit_to_pages(1, 1)
    book.wb.close()
    wb = load_workbook(tmp, read_only=True, data_only=True)
    assert len(wb.sheetnames) == 12 and len(check) == 108
    assert sum(w.max_row - FIRST + 1 for w in wb.worksheets[3:]) == len(z)
    sheet = list(wb.worksheets[0].values)
    for (r, c), expected in check.items():
        np.testing.assert_allclose(sheet[r - 1][c - 1], expected, atol=1e-12, rtol=0)
    wb.close()
    tmp.replace(OUT)
    print("PASS 108 metrics, 12 worksheets", OUT)


def main():
    parser = argparse.ArgumentParser(
        description="复核第二轮模型在各自训练与测试数据上的表现"
    )
    parser.add_argument("--workers", type=int, default=16)
    opt = parser.parse_args()
    raw, z = assemble(opt.workers)
    scores, folds = tabulate(raw, z)
    workbook(scores, folds, z)


if __name__ == "__main__":
    main()
