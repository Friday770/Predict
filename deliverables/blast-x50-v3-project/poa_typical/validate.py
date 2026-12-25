"""Evaluate a labelled batch without fitting. Separate training matches before any smoothing."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from retrain.consensus import labels

from .distribution import LEVELS, QCOLS, crps, wis
from .predict import COLUMNS, METHODS, Model, checked, read_inputs


def scores(frame, reference, family, subset):
    y = frame[reference].to_numpy(float)
    mu = frame.x50_typical_m.to_numpy()
    error = mu - y
    mse = np.square(error).mean()
    record = {
        "stage": frame.stage.iat[0],
        "method": frame.model.iat[0],
        "subset": subset,
        "target": reference,
        "N": len(y),
        "rmse_m": np.sqrt(mse),
        "mae_m": abs(error).mean(),
        "r2": 1.0 - mse / y.var() if y.var() > 1.0e-18 else None,
        "bias_m": error.mean(),
    }
    if family:
        q = frame[[f"{family}_{k}_m" for k in QCOLS]].to_numpy()
        for level in LEVELS:
            lo = frame[f"{family}_lo{level}_m"].to_numpy()
            hi = frame[f"{family}_hi{level}_m"].to_numpy()
            record[f"picp{level}"] = np.mean((lo <= y) & (y <= hi))
            record[f"mpiw{level}_m"] = np.mean(hi - lo)
        prob = frame[f"{family}_p_gt"].to_numpy()
        record.update(
            wis_m=wis(y, q).mean(),
            crps_m=crps(y, q).mean(),
            threshold_m=frame.threshold_m.iat[0],
            brier=np.mean((prob - (y > frame.threshold_m.to_numpy())) ** 2),
        )
    return record


def evaluate(frame, model, threshold=0.20):
    x, _ = checked(frame)
    if "x50_m" not in frame:
        raise ValueError("验证需要 x50_m 实测列，未实测时请使用 poa_typical.predict。")
    y = pd.to_numeric(frame.x50_m, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("x50_m 必须是以米计的有限正数。")
    if "sample_id" in frame:
        names = frame.sample_id.astype(str)
        if names.str.strip().eq("").any() or not names.is_unique:
            raise ValueError(
                "请为每条实测提供非空的唯一编号，也可以省略 sample_id 列。"
            )
    else:
        names = pd.Series(np.arange(1, len(frame) + 1)).astype(str)
    raw = pd.DataFrame(x, columns=COLUMNS)
    raw["sample_id"] = names.to_numpy()
    raw["x50_m"] = y
    grouped = raw.groupby(COLUMNS, sort=False)
    raw["group"] = grouped.ngroup()
    base = grouped.agg(
        n=("x50_m", "size"), members=("sample_id", "|".join), mean_m=("x50_m", "mean")
    ).reset_index()
    # Prediction is a function solely of the seven input columns and the frozen model.
    estimates = model.predict(base[COLUMNS], threshold=threshold, details=True).drop(
        columns="sample_id"
    )
    groups = pd.concat([base, estimates], axis=1)
    groups["group"] = np.arange(len(base))
    groups["subset"] = np.where(groups.match == "new", "new", "seen")
    groups["typical_m"] = np.nan
    groups["batch_E"] = groups.groupby(["subset", "e_gpa"]).n.transform("size")
    for _, b in groups.groupby(["subset", "e_gpa"], sort=False):
        value = labels(b[COLUMNS].to_numpy(), b.mean_m.to_numpy(), b.n.to_numpy())[0][
            "consensus"
        ]
        groups.loc[b.index, "typical_m"] = value
    lines = raw.merge(
        groups.drop(columns=COLUMNS), on="group", validate="many_to_one", sort=False
    )
    records = []
    for subset, g in groups.groupby("subset"):
        records.append(scores(g, "typical_m", "typical", subset))
        records.append(scores(g, "mean_m", None, subset))
        records.append(scores(lines[lines.subset == subset], "x50_m", "event", subset))
    groups["error_typical_m"] = groups.x50_typical_m - groups.typical_m
    groups["error_mean_m"] = groups.x50_typical_m - groups.mean_m
    lines["error_event_m"] = lines.x50_typical_m - lines.x50_m
    return pd.DataFrame(records), groups, lines


def main():
    p = argparse.ArgumentParser(
        description="使用冻结模型复核带有 x50_m 的实测数据，按训练中是否出现分开评分。"
    )
    p.add_argument("input", type=Path)
    p.add_argument("output_dir", type=Path, help="新建文件夹，已有文件夹不会被覆盖")
    p.add_argument("--stage", choices=["fixed", "full"], default="full")
    p.add_argument("--method", choices=METHODS, default="poa")
    p.add_argument("--threshold", type=float, default=0.2)
    a = p.parse_args()
    if a.output_dir.exists():
        p.error("该输出路径已存在，请指定新目录。")
    try:
        results, groups, lines = evaluate(
            read_inputs(a.input), Model(a.stage, a.method), a.threshold
        )
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    a.output_dir.mkdir(parents=True, exist_ok=False)
    for name, table in [
        ("scores", results),
        ("conditions", groups),
        ("observations", lines),
    ]:
        table.to_csv(a.output_dir / (name + ".csv"), index=False, encoding="utf-8-sig")
    print(
        results[["subset", "target", "N", "rmse_m", "mae_m", "r2", "picp80"]]
        .round(5)
        .to_string(index=False)
    )
    print(
        "new 和 seen 按点模型训练输入分开。典型值分别在各自批内计算，mean_m 是工况均值，x50_m 是单次实测。"
    )
    if not groups.subset.eq("new").any():
        print("本批没有新工况，结果不能作为独立测试。")
    if groups.check.ne("within_marginal_ranges").any():
        print(
            "存在未见 E、样本稀少或超出训练范围的输入，详见 conditions.csv 的 check 列。"
        )


if __name__ == "__main__":
    main()
