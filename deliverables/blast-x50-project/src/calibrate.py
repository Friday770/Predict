"""Fit a separate deployment model from the original records plus new observations.

The site bundle has no validation scores. Predictions on its own inputs must not
be treated as a test. Original observations, model files and splits are immutable.
"""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from bench import base
from common import arrays, features, write_json
from fit import device_setup
from material_fit import fit_material
from observations import read_observations
from predict import MATERIAL_MODELS, BlastPredictor
from prepare import FIELDS, HASH, RAW, TARGET
from recipe import PARAMETERS, learn, save_checked, verify_inputs
from weighted import CENTER


def combine(path):
    extra = read_observations(path)
    raw = pd.read_csv(RAW, dtype={"sample_id": str})
    combined = pd.concat([raw, extra], ignore_index=True)
    if not combined.sample_id.is_unique:
        raise ValueError("新数据的样本编号与原始数据重复，请勿将原始数据再次加入。")
    by = combined.groupby(FIELDS, sort=False)
    combined["group"] = by.ngroup()
    a = by.agg(
        n=(TARGET, "size"),
        x50_m=(TARGET, "mean"),
        members=("sample_id", "|".join),
        lower=(TARGET, "min"),
        upper=(TARGET, "max"),
    ).reset_index()
    a["group"] = np.arange(len(a))
    a["new_records"] = (
        a.group.map(combined.iloc[len(raw) :].group.value_counts())
        .fillna(0)
        .astype(int)
    )
    assert a.n.sum() == len(combined) and a.new_records.sum() == len(extra)
    combined["group_mean"] = combined.group.map(a.x50_m)
    combined["origin"] = np.where(combined.index < len(raw), "original", "new")
    return combined, a


def build(path, dest, cpu):
    verify_inputs()
    if dest.exists():
        raise ValueError("目标目录已存在，请给本次校准指定新的目录名。")
    records, df = combine(path)
    x, y = arrays(df)
    device = device_setup(cpu)
    model, _, _ = learn(df, device)
    tree = base("paper").fit(features(x, "phys"), y)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix="site-fit-") as tmp:
        folder = Path(tmp)
        save_checked(folder / "blast_x50.npz", model)
        tree.save_model(folder / "paper_site.ubj")
        fit_material(df, device, folder / "material.json")
        df.to_csv(folder / "groups.csv", index=False, encoding="utf-8-sig")
        records.to_csv(folder / "records.csv", index=False, encoding="utf-8-sig")
        write_json(folder / "ensemble.json", {"local": CENTER, "levels": 21})
        write_json(
            folder / "site.json",
            {
                "original_sha256": HASH,
                "additional_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "records": len(records),
                "conditions": len(df),
                "additional_records": int(df.new_records.sum()),
                "repeated_conditions": int((df.n > 1).sum()),
                "rho": float(model["q"][:, 7].mean()),
                "recipe": PARAMETERS,
                "note": "新实测与原始记录共同拟合。该版本无独立验证分数。",
            },
        )
        trained = BlastPredictor(folder=folder)
        test = trained.forecast(x[:3], "all")
        assert set(test) == {
            "local",
            "xgb",
            "equal",
            "monotone",
            "smooth",
            *MATERIAL_MODELS,
        }
        np.testing.assert_array_equal(test["continuous"], test["material"])
        np.testing.assert_array_equal(test["smooth"], test["equal"])
        np.testing.assert_array_equal(
            test["xgb"], tree.predict(features(x[:3], "phys"))
        )
        if dest.exists():
            raise ValueError("目标目录已被创建，未写入。")
        folder.rename(dest)
    print(f"已合并 {len(records)} 条实测、{len(df)} 个工况。新模型单独保存到 {dest}")
    print("本次重训没有独立测试成绩。请用未参与校准的实测工况做后续验证。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="加入真实观测并独立训练现场模型")
    ap.add_argument("csv", type=Path)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--cpu", action="store_true")
    opt = ap.parse_args()
    try:
        build(opt.csv, opt.directory, opt.cpu)
    except (OSError, ValueError) as e:
        ap.error(str(e))
