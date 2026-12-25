"""Offline X50 prediction. Each explicit batch is processed separately."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from poa_typical.distribution import HI, LEVELS, LO, QCOLS, cdf, features
from poa_typical.predict import COLUMNS, checked, quantiles, read_model, signatures

from .engine import BATCH, EXPORTS, estimate, six, tree_keys

MODELS = Path(__file__).resolve().parent / "models"


def read_inputs(path):
    import csv

    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        fields = next(csv.reader(handle), [])
    if not fields or len(set(fields)) != len(fields):
        raise ValueError("表头缺失或列名重复。")
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={"sample_id": str, "batch_id": str},
        keep_default_na=False,
    )


def load_trees(path, kind):
    out = {}
    for k in tree_keys(kind):
        m = xgb.Booster(params={"device": "cpu", "nthread": 1})
        m.load_model(path / (k + ".ubj"))
        m.set_param({"device": "cpu", "nthread": 1})
        out[k] = m
    return out


def batches(frame):
    if "batch_id" not in frame:
        return np.zeros(len(frame), int)
    s = frame.batch_id
    if s.isna().any() or s.astype(str).str.strip().eq("").any():
        raise ValueError("batch_id 不能有空值。只有一批输入时可省略此列。")
    return pd.factorize(s.astype(str), sort=False)[0]


def validate_numeric(x):
    if (
        not np.isfinite(x).all()
        or (x < np.finfo(np.float32).tiny).any()
        or (x > np.finfo(np.float32).max).any()
    ):
        raise ValueError("输入数值过小或过大，超出计算范围。")


class Model:
    def __init__(self, stage="full", method="flex", root=MODELS, intervals=True):
        if stage not in ["fixed", "full"] or method not in EXPORTS:
            raise ValueError("未知模型或训练版本")
        self.stage = stage
        self.method = method
        path = Path(root) / stage
        self.trees = load_trees(path, method)
        self.dist = {}
        if intervals:
            for form in ["typical", "event"]:
                self.dist[form] = read_model(path / method / form)
        with np.load(path / "centres.npz", allow_pickle=False) as v:
            self.arr = tuple(v[k] for k in ("x", "y", "n", "a", "h"))
        x = self.arr[0]
        if (
            len(x) != (98 if stage == "full" else 78)
            or not np.isfinite(np.column_stack(self.arr)).all()
        ):
            raise ValueError("训练参数与工况数量不一致")
        self.keys = set(signatures(x, "<f8"))
        self.effective = set(signatures(six(x), "<f4"))
        sample = np.column_stack([x, six(x)[:, 2]])
        self.lo = sample.min(0)
        self.hi = sample.max(0)

    def match(self, x):
        return np.array(
            [
                "seen_original"
                if a in self.keys
                else "seen_effective"
                if b in self.effective
                else "new"
                for a, b in zip(
                    signatures(x, "<f8"), signatures(six(x), "<f4"), strict=True
                )
            ]
        )

    def point(self, x, batch_codes=None):
        """Predict unlabelled rows. Exact duplicates count once per batch."""
        validate_numeric(x)
        if batch_codes is None:
            batch_codes = np.zeros(len(x), int)
        mu = np.empty(len(x))
        counts = np.empty(len(x), int)
        for batch in np.unique(batch_codes):
            take = batch_codes == batch
            z, inv = np.unique(x[take], axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if self.method in BATCH:
                    pred = estimate(self.trees, self.method, self.arr, z)
                else:
                    pred = np.concatenate(
                        [
                            estimate(self.trees, self.method, self.arr, z[j : j + 256])
                            for j in range(0, len(z), 256)
                        ]
                    )
            mu[take] = pred[inv]
            _, i, n = np.unique(z[:, 6], return_inverse=True, return_counts=True)
            counts[take] = n[i.reshape(-1)][inv]
        if not np.isfinite(mu).all() or (mu < 0.0).any():
            raise ValueError("发现无效预测，请检查输入单位与范围。")
        return mu, counts

    def predict(self, frame, threshold=0.2, details=False):
        if threshold < 0 or not np.isfinite(threshold):
            raise ValueError("超限阈值必须为非负有限数，单位 m。")
        x, z = checked(frame)
        codes = batches(frame)
        mu, batch_n = self.point(x, codes)
        names = (
            frame.sample_id.to_numpy()
            if "sample_id" in frame
            else np.arange(1, len(x) + 1)
        )
        ans = {
            "sample_id": names,
            "batch_id": frame.batch_id.to_numpy() if "batch_id" in frame else codes + 1,
            "model": self.method,
            "stage": self.stage,
            "x50_typical_m": mu,
            "threshold_m": threshold,
        }
        for form, dist in self.dist.items():
            q = quantiles(dist, features(z, mu), mu)
            if not (
                np.isfinite(q).all()
                and (np.diff(q, axis=1) >= 0).all()
                and q.min() >= 0
            ):
                raise ValueError("区间分位数校验失败")
            ans[form + "_median_m"] = q[:, 9]
            for level, j, k in zip(LEVELS, LO, HI, strict=True):
                ans[f"{form}_lo{level}_m"] = q[:, j]
                ans[f"{form}_hi{level}_m"] = q[:, k]
            ans[form + "_p_gt"] = 1.0 - cdf(threshold, q)
            if details:
                for j, key in enumerate(QCOLS):
                    ans[f"{form}_{key}_m"] = q[:, j]
        ans.update(self.support(x, z, batch_n))
        return pd.DataFrame(ans)

    def support(self, x, z, batch_n):
        """Use the same match, range and support checks for every interface."""
        ans = {}
        x0 = self.arr[0]
        scope = np.column_stack([x, z[:, 2]])
        bad = (scope < self.lo - 1.0e-12) | (scope > self.hi + 1.0e-12)
        counts = (x[:, None, 6] == x0[None, :, 6]).sum(1)
        ans["match"] = self.match(x)
        ans["same_e_groups"] = counts
        ans["same_e_xb_groups"] = (x[:, None, 5:] == x0[None, :, 5:]).all(axis=2).sum(1)
        ans["batch_e"] = batch_n
        ans["uses_peers"] = (self.method in BATCH) & (batch_n >= 2)
        ans["outside_range"] = [
            "|".join(k for k, take in zip([*COLUMNS, "t_d"], row, strict=True) if take)
            for row in bad
        ]
        ans["check"] = np.select(
            [counts == 0, bad.any(1), counts < 3],
            ["unseen_E", "out_of_range", "sparse_E"],
            default="within_marginal_ranges",
        )
        return ans


def main():
    cli = argparse.ArgumentParser(
        description="预测 X50 典型值，使用单行模型或同批工况输入。"
    )
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--stage", choices=["fixed", "full"], default="full")
    cli.add_argument("--method", choices=EXPORTS, default="flex")
    cli.add_argument("--threshold", type=float, default=0.2)
    cli.add_argument("--details", action="store_true")
    cli.add_argument("--point-only", action="store_true")
    args = cli.parse_args()
    if (
        args.output.suffix.lower() != ".csv"
        or args.output.exists()
        or args.output.is_symlink()
        or args.output.resolve() == args.input.resolve()
    ):
        cli.error("输出路径应为新的 CSV，不能覆盖原有数据。")
    try:
        df = read_inputs(args.input)
        model = Model(args.stage, args.method, intervals=not args.point_only)
        out = model.predict(df, args.threshold, args.details)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        out.to_csv(
            args.output,
            encoding="utf-8-sig",
            index=False,
            mode="x",
            float_format="%.14g",
        )
    except (OSError, ValueError, ArithmeticError) as ex:
        cli.error(str(ex))
    print(f"{len(out)} 条预测已保存至 {args.output}。X50 单位为米。")
    if args.method in BATCH:
        print("已按 batch_id 和 E 计算同批预测。未填写 batch_id 时，文件视为一个批次。")
    if args.method in ["flex", "batch", "capmat"]:
        print("该精度版整体不保证 Pf、Xb 的单调响应。")
    if out.match.ne("new").any():
        print(
            "包含训练中出现过的输入或等价输入，详见 match。验证请使用 poa_refine.validate。"
        )
    if out.check.ne("within_marginal_ranges").any():
        print("有输入超出训练范围或同 E 训练例数不足，请核对 check 列。")


if __name__ == "__main__":
    main()
