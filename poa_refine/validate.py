"""Verify a labelled batch separately for conditions exposed and unexposed in training."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from poa_typical.predict import COLUMNS, checked
from poa_typical.validate import scores

from .batch import forward
from .bounded import bounded
from .engine import EXPORTS
from .predict import Model, batches, read_inputs


def labelled_groups(frame, model):
    x, _z = checked(frame)
    if "x50_m" not in frame:
        raise ValueError("验证需要 x50_m 实测值。未实测时请使用 poa_refine.predict。")
    y = pd.to_numeric(frame.x50_m, errors="coerce").to_numpy(float)
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("x50_m 必须为有限正数，单位 m。")
    raw = pd.DataFrame(x, columns=COLUMNS)
    if "sample_id" in frame:
        names = frame.sample_id
        if (
            names.isna().any()
            or names.astype(str).str.strip().eq("").any()
            or not names.astype(str).is_unique
        ):
            raise ValueError("sample_id 需非空且唯一，未编号可以省略。")
        raw["sample_id"] = names.astype(str).to_numpy()
    else:
        raw["sample_id"] = np.arange(1, len(x) + 1).astype(str)
    raw["batch_id"] = (
        frame.batch_id.to_numpy() if "batch_id" in frame else batches(frame) + 1
    )
    batches(raw)
    raw["x50_m"] = y
    groupby = raw.groupby(["batch_id", *COLUMNS], sort=False)
    raw["group"] = groupby.ngroup()
    base = groupby.agg(
        n=("x50_m", "size"), members=("sample_id", "|".join), mean_m=("x50_m", "mean")
    ).reset_index()
    base["group"] = np.arange(len(base))
    base["subset"] = np.where(
        model.match(base[COLUMNS].to_numpy()) == "new", "new", "seen"
    )
    return raw, base


def evaluate_light(frame, stage="full"):
    """Check the single-row lightmat estimator without borrowing an interval model."""
    from .moderate import load, predict

    model, weights = load(stage)
    raw, base = labelled_groups(frame, model)
    p = predict(base[[*COLUMNS, "batch_id"]], model, weights, single_only=True)
    groups = base.copy()
    for col in (
        "match",
        "check",
        "same_e_groups",
        "same_e_xb_groups",
        "outside_range",
        "stage",
        "lightmat_m",
    ):
        groups[col] = p[col].to_numpy()
    groups["model"] = "lightmat"
    # Only the references use the observations and their multiplicities.
    groups["typical_m"] = np.nan
    for _, part in groups.groupby(["batch_id", "subset"], sort=False):
        groups.loc[part.index, "typical_m"] = forward(
            part[COLUMNS].to_numpy(), part.mean_m.to_numpy()
        )
    groups["light_m"] = bounded(groups.mean_m, groups.typical_m, groups.n)
    groups["shift_from_mean_m"] = groups.light_m - groups.mean_m
    groups["bound_from_mean_m"] = 0.03 / np.sqrt(groups.n)
    for name in ("light_m", "mean_m", "typical_m"):
        groups["error_" + name] = groups.lightmat_m - groups[name]
    lines = raw.merge(
        groups.drop(columns=["batch_id", *COLUMNS]),
        on="group",
        validate="many_to_one",
        sort=False,
    )
    lines["error_event_m"] = lines.lightmat_m - lines.x50_m
    rows = []
    for label, g in groups.groupby("subset"):
        for col in ("light_m", "mean_m", "typical_m", "x50_m"):
            z = lines[lines.subset == label] if col == "x50_m" else g
            rows.append(scores(z.assign(x50_typical_m=z.lightmat_m), col, None, label))
    return pd.DataFrame(rows), groups, lines


def evaluate(frame, model, threshold=0.20):
    raw, base = labelled_groups(frame, model)
    estimates = []
    for _, part in base.groupby(["batch_id", "subset"], sort=False):
        # Exclusive batches are formed before prediction AND independently before scoring.
        f = model.predict(part[COLUMNS], threshold=threshold, details=True)
        f = f.drop(columns=["sample_id", "batch_id"])
        f["group"] = part.group.to_numpy()
        f["typical_m"] = forward(part[COLUMNS].to_numpy(), part.mean_m.to_numpy())
        estimates.append(f)
    groups = base.merge(
        pd.concat(estimates, ignore_index=True), on="group", validate="one_to_one"
    )
    lines = raw.merge(
        groups.drop(columns=["batch_id", *COLUMNS]),
        on="group",
        validate="many_to_one",
        sort=False,
    )
    rows = []
    for label, g in groups.groupby("subset"):
        rows.extend(
            [
                scores(g, "typical_m", "typical", label),
                scores(g, "mean_m", None, label),
                scores(lines[lines.subset.eq(label)], "x50_m", "event", label),
            ]
        )
    groups["error_typical_m"] = groups.x50_typical_m - groups.typical_m
    groups["error_mean_m"] = groups.x50_typical_m - groups.mean_m
    lines["error_event_m"] = lines.x50_typical_m - lines.x50_m
    return pd.DataFrame(rows), groups, lines


def main():
    p = argparse.ArgumentParser(
        description="按批次识别训练中已见工况，独立评价新工况。"
    )
    p.add_argument("input", type=Path)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--stage", choices=["fixed", "full"], default="full")
    p.add_argument("--method", choices=[*EXPORTS, "lightmat"], default="flex")
    p.add_argument("--threshold", type=float)
    args = p.parse_args()
    if args.output_dir.exists():
        p.error("请指定新的输出目录。")
    try:
        frame = read_inputs(args.input)
        if args.method == "lightmat":
            if args.threshold is not None:
                p.error("lightmat 只输出点预测，不能设置超限概率阈值。")
            tab = evaluate_light(frame, args.stage)
        else:
            tab = evaluate(
                frame,
                Model(args.stage, args.method),
                0.2 if args.threshold is None else args.threshold,
            )
        args.output_dir.mkdir(parents=True)
        for name, part in zip(
            ["scores", "conditions", "observations"], tab, strict=True
        ):
            part.to_csv(
                args.output_dir / (name + ".csv"),
                index=False,
                encoding="utf-8-sig",
                mode="x",
            )
    except (ValueError, OSError, ArithmeticError) as ex:
        p.error(str(ex))
    columns = ["subset", "target", "N", "rmse_m", "mae_m", "r2"]
    if "picp80" in tab[0]:
        columns.append("picp80")
    else:
        print(
            "light_m 为轻度处理值，mean_m 为实测均值，typical_m 为典型值，x50_m 为单次实测。"
        )
    print(tab[0][columns].round(6).to_string(index=False))
    print("以 new 为准。seen 表示原输入或树输入在训练中已出现。")
    if "new" not in tab[1].subset.values:
        print("本批没有新工况，不能视为独立验证。")
    if tab[1].check.ne("within_marginal_ranges").any():
        print("有未见 E、超范围或同 E 例数偏少的工况，请核对 check 列。")


if __name__ == "__main__":
    main()
