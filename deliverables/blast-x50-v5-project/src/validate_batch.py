"""Score a labelled field batch against existing models, without fitting anything."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from common import DATA, MODELS, ROOT, scores, write_json
from observations import read_observations
from predict import BlastPredictor
from prepare import FIELDS, TARGET


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_records(model):
    """Verify that the record ledger represents these fitted conditions."""
    file = model.path / "records.csv" if model.site else DATA / "records.csv"
    df = pd.read_csv(
        file,
        dtype={"sample_id": str},
        keep_default_na=False,
        converters={k: float for k in [*FIELDS, TARGET]},
    )
    if model.stage == "heldout":
        df = df.loc[df.split == "dev"]
    orig = df.groupby(FIELDS, sort=False)[TARGET].agg(["size", "mean"]).reset_index()
    fit = model.local
    if not (
        df.sample_id.is_unique
        and np.array_equal(orig[FIELDS].to_numpy(), fit["x"])
        and np.array_equal(orig["size"], fit["n"])
        and np.allclose(orig["mean"], fit["y"], atol=1e-12, rtol=0)
    ):
        raise ValueError("训练记录与所选模型不一致，请检查模型目录。")
    return df


def comparison(extra, sources):
    # Group before scoring. Repeated events have the same prediction.
    by = extra.groupby(FIELDS, sort=False)
    obs = extra.copy()
    obs["group"] = by.ngroup()
    cond = by.agg(
        n=(TARGET, "size"), x50_m=(TARGET, "mean"), members=("sample_id", "|".join)
    ).reset_index()
    cond["group"] = np.arange(len(cond))
    x = cond[FIELDS].to_numpy(dtype=float)
    occupied = np.zeros(len(cond), dtype=bool)
    for label, model in sources.items():
        df = training_records(model)
        same = extra.sample_id.isin(df.sample_id)
        if same.any():
            raise ValueError(
                f"样本编号已参与 {label} 训练（{same.sum()} 条）。只能检验未参与训练的实测。"
            )
        seen = set(map(tuple, model.local["x"]))
        # Use the predictor's precision policy also for train/test overlap.
        in_training = np.array([tuple(row) in seen for row in model._inputs(x)])
        occupied |= in_training
        cond[label + "_seen"] = in_training
        cond[label + "_note"] = list(model.checks(x, "all"))
    cond["scope"] = np.where(occupied, "seen", "new")
    records = obs.merge(cond[["group", "scope"]], on="group", validate="many_to_one")
    table = []
    for label, model in sources.items():
        outputs = model.forecast(x, "all")
        for kind, pred in outputs.items():
            col = f"{label}_{kind}_m"
            cond[col] = pred
            records[col] = pred[records.group.to_numpy()]
            for unit, frame in (("condition", cond), ("event", records)):
                for scope in ("new", "seen"):
                    part = frame.loc[frame.scope == scope]
                    if part.empty:
                        continue
                    y = part[TARGET].to_numpy()
                    p = part[col].to_numpy()
                    table.append(
                        {
                            "scope": scope,
                            "unit": unit,
                            "version": label,
                            "model": kind,
                            "n": len(y),
                            **scores(y, p),
                            "bias_m": np.mean(p - y),
                            "within_5cm": np.mean(np.abs(p - y) <= 0.05),
                        }
                    )
    return cond, records, pd.DataFrame(table)


def run(path, dest, site=None, stage="final"):
    if dest.exists():
        raise ValueError("结果目录已存在，请给本次验证指定新的目录。")
    if site is not None and stage != "final":
        raise ValueError("固定留出复核不能同时指定现场模型。")
    if site is not None and not (site / "site.json").is_file():
        raise ValueError("请提供由 calibrate 导出的现场模型目录。")
    extra = read_observations(path)
    sources = {stage: BlastPredictor(stage, MODELS)}
    if site is not None:
        sources["site"] = BlastPredictor(folder=site)
    cond, obs, tab = comparison(extra, sources)
    meta = {
        "input_sha256": digest(path),
        "models_sha256": {
            label: {
                p.name: digest(p)
                for p in sorted(model.path.iterdir())
                if p.is_file() and p.suffix in {".ubj", ".npz", ".json", ".csv"}
            }
            for label, model in sources.items()
        },
        "code_sha256": {
            k: digest(ROOT / k)
            for k in [
                "predict.py",
                "src/weighted.py",
                "src/shape.py",
                "src/smooth.py",
                "src/material.py",
                "src/material_smooth.py",
                "src/observations.py",
                "src/validate_batch.py",
                "src/common.py",
            ]
        },
        "training_ledger_sha256": digest(DATA / "records.csv"),
        "observations": len(obs),
        "conditions": len(cond),
        "new_conditions": int((cond.scope == "new").sum()),
        "seen_conditions": int((cond.scope == "seen").sum()),
        "note": "new 为未出现在任一被比较模型训练中的输入。seen 为重复工况，另计分。样本只有一个或目标近乎常数时 R² 留空。未重训或选择模型。数据独立性需结合现场记录核实。",
    }
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent, prefix="validation-") as tmp:
        directory = Path(tmp)
        for name, frame in [
            ("observations", obs),
            ("conditions", cond),
            ("scores", tab),
        ]:
            frame.to_csv(directory / (name + ".csv"), encoding="utf-8-sig", index=False)
        write_json(directory / "metadata.json", meta)
        if dest.exists():
            raise ValueError("验证目录已被创建，未写入。")
        directory.rename(dest)
    return tab, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="用已训练的模型检验新实测，独立列出相同工况。"
    )
    parser.add_argument("csv", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--model-dir", type=Path, help="可额外指定一份现场重训模型，与原模型配对比较"
    )
    parser.add_argument("--stage", choices=["final", "heldout"], default="final")
    opt = parser.parse_args()
    try:
        tab, meta = run(opt.csv, opt.directory, opt.model_dir, opt.stage)
    except (OSError, ValueError, FloatingPointError) as exc:
        parser.error(str(exc))
    print(
        f"已验证 {meta['observations']} 条实测。新工况 {meta['new_conditions']} 组，重复工况 {meta['seen_conditions']} 组。"
    )
    main = tab[(tab.scope == "new") & (tab.unit == "condition")]
    if main.empty:
        print("没有未见过的工况，仅列出重复工况成绩。")
    else:
        print(main.round(6).to_string(index=False))
    print("结果目录", opt.directory)
