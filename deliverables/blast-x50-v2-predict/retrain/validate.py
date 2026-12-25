"""Score a new cohort offline. No refitting. Previously observed inputs are tagged separately."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from retrain.consensus import labels
from retrain.forecast import Predictor, read_table


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def metrics(y, p):
    e = p - y
    mse = (e * e).mean()
    return {
        "n": len(y),
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(abs(e))),
        "r2": float(1 - mse / y.var()) if y.var() > 1.0e-15 else None,
        "bias_m": float(e.mean()),
    }


def read_labeled(source):
    _, q = read_table(source)
    with source.open(newline="", encoding="utf-8-sig") as stream:
        csvreader = csv.DictReader(stream)
        for key in ["sample_id", "x50_m"]:
            if key not in (csvreader.fieldnames or []):
                raise ValueError(f"缺少 {key}。")
        rows = list(csvreader)
    ids = [(row.get("sample_id") or "").strip() for row in rows]
    if not all(ids) or len(set(ids)) != len(ids) or any("|" in name for name in ids):
        raise ValueError(
            "请逐次填写唯一的 sample_id，使用原始实测表，编号中不要包含分组符号 |。"
        )
    y = np.array([float(row["x50_m"]) for row in rows])
    if not (np.isfinite(y) & (y > 0)).all():
        raise ValueError("每条 x50_m 必须是以米计的有限正数。")
    return ids, q, y


def score_cohort(source, dest, stage="final", folder=None):
    m = Predictor(stage, folder)
    ids, q, y = read_labeled(source)
    used = {name for group in m.support["members"] for name in group.split("|")}
    if set(ids) & used:
        raise ValueError("有编号已作为训练实测使用，请核对来源，同一记录不可重复计分。")
    x, idx, n = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    mean = np.bincount(idx, weights=y) / n
    seen = np.array([tuple(row) in m.seen for row in x])
    estimates = m.forecast(x, "compare")
    pred = np.column_stack(list(estimates.values()))
    names = list(estimates)
    records = []
    groups = []
    summary = []
    notes = list(m.checks(x, "compare"))
    typical = np.zeros(len(x))
    for scope, mask in [("new", ~seen), ("seen", seen)]:
        if not mask.any():
            continue
        typical[mask] = labels(x[mask], mean[mask], n[mask])[0]["consensus"]
        event = mask[idx]
        for j, key in enumerate(names):
            for target, a, p in [
                ("observed", mean[mask], pred[mask, j]),
                ("event", y[event], pred[idx[event], j]),
                ("consensus", typical[mask], pred[mask, j]),
            ]:
                summary.append(
                    dict(
                        scope=scope,
                        stage=stage,
                        model=key,
                        target=target,
                        **metrics(a, p),
                    )
                )
    for i, (row, obs) in enumerate(zip(x, mean)):
        same, both, risk, note = notes[i]
        groups.append(
            dict(
                group=i,
                members="|".join(ids[k] for k in np.flatnonzero(idx == i)),
                n=int(n[i]),
                scope="seen" if seen[i] else "new",
                observed_m=obs,
                consensus_reference_m=typical[i],
                **{k + "_m": v[i] for k, v in estimates.items()},
                same_e_n=same,
                same_e_xb_n=both,
                point_support_rmse_m=risk,
                domain_note=note,
            )
        )
    for name, index, val in zip(ids, idx, y):
        records.append(
            dict(
                sample_id=name,
                group=index,
                scope="seen" if seen[index] else "new",
                x50_m=val,
                **{k + "_m": v[index] for k, v in estimates.items()},
            )
        )
    dest.mkdir(parents=True, exist_ok=False)
    table(dest / "conditions.csv", groups)
    table(dest / "events.csv", records)
    table(dest / "scores.csv", summary)
    (dest / "audit.json").write_text(
        json.dumps(
            {
                "stage": stage,
                "training_groups": m.info["n"],
                "test_events": len(y),
                "test_groups": len(x),
                "new": int((~seen).sum()),
                "seen": int(seen.sum()),
                "raw_sha256": m.info["raw_sha256"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def main():
    p = argparse.ArgumentParser(
        description="对带实测值的新批次评分。输入字段还需 sample_id 和 x50_m。"
    )
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path, help="请指定尚未使用的输出文件夹")
    p.add_argument("--stage", choices=["final", "replay"], default="final")
    p.add_argument("--model-dir", type=Path, help="可选，指定 refit 新生成的模型目录")
    args = p.parse_args()
    try:
        rows = score_cohort(args.source, args.output, args.stage, args.model_dir)
    except (OSError, ValueError, TypeError, ImportError, FloatingPointError) as e:
        p.error(str(e))
    for row in rows:
        if row["target"] == "observed":
            print(json.dumps(row, ensure_ascii=False))
    if not any(row["scope"] == "new" for row in rows):
        print("这些输入均已出现，不能用于评价新工况精度。")


if __name__ == "__main__":
    main()
