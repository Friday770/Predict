"""Offline batch inference. Training labels and preprocessing of evaluation batches are never needed."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from .distribution import HI, LEVELS, LO, QCOLS, TAU, cdf, combine, correct, features

ROOT = Path(__file__).resolve().parent / "models"
COLUMNS = ["s_b", "h_b", "b_d", "t_b", "pf", "x_b", "e_gpa"]
# point, distribution of typical values, distribution of single observations
METHODS = {
    "poa": ("poa", "rq", "actual"),
    "mixed": ("mixed", "mixed", "mixed_actual"),
    "response": ("resp_mixed", "resp", "resp_actual"),
}


def signatures(x, dtype):
    """Numeric equality in the raw columns or the actual float32 tree input."""
    return [
        hashlib.sha256(row.tobytes()).hexdigest()
        for row in np.asarray(x, dtype=dtype, order="C")
    ]


def read_inputs(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    if not header or len(set(header)) != len(header):
        raise ValueError("输入表缺少列名或有重复列名")
    return pd.read_csv(
        path, encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False
    )


def read_model(dir_path):
    c = json.loads((dir_path / "config.json").read_text())
    if c["direct"] or not np.array_equal(c["quantiles"], TAU):
        raise ValueError("区间模型类型或分位点与推理脚本不一致")
    models = [lgb.Booster(model_file=str(dir_path / (name + ".txt"))) for name in QCOLS]
    return c["parameters"], np.array(c["reference"]), models


def quantiles(bundle, x, mu):
    p, emp, models = bundle
    learned = np.column_stack([m.predict(x, num_threads=1) for m in models])
    a = combine(mu, learned, emp, p["beta"], p["omega"])
    return correct(a, p["kappa"])


def checked(frame):
    if not len(frame) or not frame.columns.is_unique:
        raise ValueError("数据不能为空，列名需唯一")
    missing = [k for k in COLUMNS if k not in frame.columns]
    if missing:
        raise ValueError("缺少输入列 " + ", ".join(missing))
    x = frame[COLUMNS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    bad = ~np.isfinite(x) | (x <= 0)
    if bad.any():
        i, j = np.argwhere(bad)[0]
        raise ValueError(f"第 {i + 1} 条记录的 {COLUMNS[j]} 必须为有限正数")
    s, h, b, t, p, u, e = x.T
    with np.errstate(over="ignore", under="ignore"):
        z = np.column_stack([s, h, b * t, p, u, e])
    if (z > np.finfo(np.float32).max).any() or (z < np.finfo(np.float32).tiny).any():
        raise ValueError("输入值或 T/D 超出可计算范围")
    return x, z


class Model:
    def __init__(self, stage="full", method="poa", root=ROOT):
        if stage not in ("fixed", "full") or method not in METHODS:
            raise ValueError("不支持的模型标识")
        path = Path(root) / stage
        self.stage = stage
        self.method = method
        self.support = json.loads((path / "support.json").read_text())
        if self.support["fields"] != COLUMNS:
            raise ValueError("输入字段顺序不一致")
        tree, typ, obs = METHODS[method]
        if method not in self.support["uses"]:
            raise ValueError(f"当前目录未训练 {method} 模型。")
        self.original = set(self.support["original"])
        self.effective = set(self.support["effective"])
        self.tree = xgb.Booster(params={"nthread": 1})
        self.tree.load_model(path / (tree + ".ubj"))
        self.tree.set_param({"nthread": 1, "device": "cpu"})
        self.typical = read_model(path / typ)
        self.event = read_model(path / obs)

    def predict(self, frame, threshold=0.20, details=False):
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("超限阈值必须是非负有限数，单位为 m")
        x, z = checked(frame)
        mu = self.tree.predict(xgb.DMatrix(z, nthread=1)).astype(float)
        feature = features(z, mu)
        ids = (
            frame.sample_id.to_numpy()
            if "sample_id" in frame
            else np.arange(1, len(frame) + 1)
        )
        cols = {
            "sample_id": ids,
            "model": self.method,
            "stage": self.stage,
            "x50_typical_m": mu,
            "threshold_m": threshold,
        }
        for family, bundle in [("typical", self.typical), ("event", self.event)]:
            q = quantiles(bundle, feature, mu)
            if not (
                np.all(np.isfinite(q))
                and (np.diff(q, axis=1) >= 0).all()
                and q.min() >= 0
            ):
                raise ArithmeticError("分位数校验失败")
            cols[family + "_median_m"] = q[:, 9]
            for level, j, k in zip(LEVELS, LO, HI):
                cols[f"{family}_lo{level}_m"] = q[:, j]
                cols[f"{family}_hi{level}_m"] = q[:, k]
            cols[family + "_p_gt"] = 1.0 - cdf(threshold, q)
            if details:
                for j, name in enumerate(QCOLS):
                    cols[family + "_" + name + "_m"] = q[:, j]
        scope = np.column_stack([x, z[:, 2]])
        low = np.array(self.support["min"])
        high = np.array(self.support["max"])
        bad = (scope < low - 1.0e-12) | (scope > high + 1.0e-12)
        counts = np.array(
            [self.support["counts"].get(str(float(v)), 0) for v in x[:, 6]]
        )
        columns = zip(signatures(x, "<f8"), signatures(z, "<f4"), strict=True)
        cols["match"] = [
            "seen_original"
            if raw in self.original
            else "seen_effective"
            if tree in self.effective
            else "new"
            for raw, tree in columns
        ]
        cols["same_e_groups"] = counts
        cols["outside_range"] = [
            "|".join(k for k, b in zip([*COLUMNS, "t_d"], flags) if b) for flags in bad
        ]
        cols["pf_used"] = self.support["uses"][self.method]["pf"]
        cols["check"] = np.select(
            [counts == 0, bad.any(1), counts < 3],
            ["unseen_E", "out_of_range", "sparse_E"],
            default="within_marginal_ranges",
        )
        return pd.DataFrame(cols)


def main():
    p = argparse.ArgumentParser(
        description="预测 X50 典型值和两类区间。原始 7 项输入均需给出。"
    )
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--threshold", type=float, default=0.20)
    p.add_argument("--method", choices=METHODS, default="poa")
    p.add_argument("--stage", choices=["fixed", "full"], default="full")
    p.add_argument("--details", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    for path in (a.input, ROOT.parent.parent / "blast.csv"):
        if path.resolve() == a.output.resolve() or (
            path.exists() and a.output.exists() and a.output.samefile(path)
        ):
            p.error("输出文件不能覆盖输入文件或 blast.csv")
    if a.output.exists() and not a.overwrite:
        p.error("输出文件已存在，请更换文件名或使用 --overwrite")
    if a.output.suffix.lower() != ".csv":
        p.error("输出文件应以 .csv 结尾")
    try:
        data = read_inputs(a.input)
        model = Model(a.stage, a.method)
        start = perf_counter()
        out = model.predict(data, a.threshold, a.details)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    elapsed = perf_counter() - start
    a.output.parent.mkdir(exist_ok=True, parents=True)
    out.to_csv(a.output, encoding="utf-8-sig", index=False, float_format="%.12g")
    print(f"{len(out)} 条预测已保存到 {a.output}，推理 {elapsed * 1000:.2f} ms。")
    print("typical 为批内平滑典型值，event 为单次实测。区间和超限概率分别校准。")
    seen = int((out.match != "new").sum())
    if seen:
        print(
            f"其中 {seen} 行输入在训练中已出现或对点模型等价。不能把这些行当作全新工况验证。"
        )
    if not out.pf_used.all():
        print("注意：本版本点模型的树未使用 pf，不能用它判断改变单耗带来的变化。")
    if (out.check != "within_marginal_ranges").any():
        print("存在新 E、同 E 训练样本不足或超出训练范围的输入，详见 check 列。")


if __name__ == "__main__":
    main()
