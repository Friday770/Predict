"""Read labelled field observations, preserving textual sample IDs."""

import csv

import numpy as np
import pandas as pd

from prepare import FIELDS, TARGET

COLUMNS = ["sample_id", *FIELDS, TARGET]


def read_observations(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        names = next(reader, [])
        if len(set(names)) != len(names) or not set(COLUMNS).issubset(names):
            raise ValueError("需要唯一列名和完整输入、sample_id、x50_m 字段。")
        if any(row and len(row) != len(names) for row in reader):
            raise ValueError("新数据行的列数与表头不一致。")
    extra = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={"sample_id": str},
        keep_default_na=False,
        usecols=COLUMNS,
    )[COLUMNS]
    if extra.empty:
        raise ValueError("请提供至少一条带 X50 实测值的新记录。")
    extra["sample_id"] = extra.sample_id.str.strip()
    for col in [*FIELDS, TARGET]:
        extra[col] = pd.to_numeric(extra[col], errors="coerce")
        if not np.isfinite(extra[col]).all() or (extra[col] <= 0).any():
            raise ValueError(f"新记录中的 {col} 必须是有限正数。")
    ids = extra.sample_id
    if ids.str.contains(r"[|\r\n]").any() or not ids.is_unique or ids.eq("").any():
        raise ValueError("样本编号不得重复、留空或含竖线和换行。")
    return extra
