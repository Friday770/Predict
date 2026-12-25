"""Predict X50 in metres from the seven original explanatory fields.

Example: .venv/bin/python predict.py examples/inputs.csv --model all
The default local estimator uses only NumPy. Loading an XGBoost model additionally
requires xgboost or xgboost-cpu. The monotone blend also needs SciPy. No fitting, network access, or GPU is needed.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from src.weighted import predict, predict_members

ROOT = Path(__file__).resolve().parent
FIELDS = ("s_b", "h_b", "b_d", "t_b", "pf", "x_b", "e_gpa")
MATERIAL_MODELS = ("material", "free_grid", "continuous")
MODELS = (
    "local",
    "xgb",
    "grid",
    "equal",
    "stacked",
    "monotone",
    "smooth",
    *MATERIAL_MODELS,
)


def matrix(x):
    a = np.array(x, dtype=np.float64, ndmin=2)
    if a.ndim != 2 or a.shape[1] != 7 or not len(a):
        raise ValueError("每条工况必须提供 7 个输入值。")
    bad = np.argwhere(~np.isfinite(a) | (a <= 0))
    if len(bad):
        i, j = bad[0]
        raise ValueError(f"第 {i + 1} 条记录的 {FIELDS[j]} 必须是有限正数。")
    return a


def xgb_features(x):
    s, h, b, t, p, u, e = x.T
    return np.column_stack([s, h, b * t, p, u, e])


class BlastPredictor:
    def __init__(self, stage="final", folder=None):
        if stage not in ["heldout", "final"]:
            raise ValueError("未知模型版本。")
        self.stage = stage
        self.path = Path(folder) if folder else ROOT / "models"
        self.site = (self.path / "site.json").is_file()
        if self.site and stage != "final":
            raise ValueError("校准模型只有重新拟合后的版本，不能用于复核固定留出。")
        file = "blast_x50.npz" if stage == "final" else "holdout_78.npz"
        with np.load(self.path / file, allow_pickle=False) as z:
            self.local = {k: z[k] for k in z.files}
        if tuple(self.local["fields"]) != FIELDS:
            raise ValueError("输入字段与模型不匹配。")
        # The original table has at most two decimals. A calibration campaign
        # may legitimately contain finer readings. For those columns, never
        # merge distinct observed values that share a float32 representation.
        self._fine = {}
        for j, col in enumerate(self.local["x"].T):
            if not np.array_equal(col.round(2), col):
                values = np.unique(col)
                self._fine[j] = (values, values.astype(np.float32))
        self._trees = {}
        self.mix = None
        self._material_config = None
        self.options = MODELS if stage == "final" else ("local", "xgb")
        if self.site:
            self.options = ("local", "xgb", "equal", "monotone", "smooth")
            if (self.path / "material.json").is_file():
                self.options += MATERIAL_MODELS

    def _inputs(self, x):
        """Remove float representation noise, retaining genuine new readings."""
        a = matrix(x)
        with np.errstate(over="ignore", under="ignore"):
            rounded = a.round(2)
            single = a.astype(np.float32)
            match = (single == rounded.astype(np.float32)) & np.isfinite(single)
            cleaned = np.where(match & (rounded > 0), rounded, a)
            for j, (values, buckets) in self._fine.items():
                key = single[:, j]
                left = np.searchsorted(buckets, key, side="left")
                right = np.searchsorted(buckets, key, side="right")
                unique = (right - left == 1) & np.isfinite(key) & (key > 0)
                cleaned[:, j] = a[:, j]
                cleaned[unique, j] = values[left[unique]]
        return cleaned

    def _tree(self, x, name):
        if name not in self._trees:
            from xgboost import Booster

            model = Booster()
            model.load_model(self.path / name)
            model.set_param({"nthread": 1, "device": "cpu"})
            self._trees[name] = model
        return self._trees[name].inplace_predict(xgb_features(x)).astype(float)

    def _combine(self, x, g, kind):
        if self.mix is None:
            self.mix = json.loads(
                (self.path / "ensemble.json").read_text(encoding="utf-8")
            )
        config = self.mix
        steps = config["levels"]
        if kind == "equal":
            q = np.tile(config["local"], (2, 1))
            q[0, 9] = 0
            a, b = predict_members({**self.local, "q": q}, x)
            return (a + b + g) / 3.0
        # Reproduce the same piecewise-linear interpolation used for training.
        params = np.array(config["theta"])
        rho, wx, wt = params.T
        z = rho * (steps - 1)
        k = np.minimum(z.astype(int), steps - 2)
        q = np.tile(config["local"], (2 * steps, 1))
        q[:, 7] = np.tile(np.linspace(0.0, 1.0, steps), 2)
        q[:steps, 9] = 0.0
        basis = predict_members({**self.local, "q": q}, x).reshape(2, steps, len(x))
        frac = (z - k)[:, None]
        a, b = (1.0 - frac) * basis[:, k] + frac * basis[:, k + 1]
        return (
            wx[:, None] * g
            + (1 - wx[:, None]) * ((1 - wt[:, None]) * a + wt[:, None] * b)
        ).mean(0)

    def _material(self, x, name, file):
        from src.material import predict as estimate
        from src.material_smooth import blended

        if self._material_config is None:
            params = json.loads(
                (self.path / "material.json").read_text(encoding="utf-8")
            )
            if params["training_groups"] != len(self.local["x"]):
                raise ValueError("材料校准参数与工况数量不匹配。")
            self._material_config = params
        par = self._material_config["material" if name == "continuous" else name]

        def tree(v):
            return self._tree(v, file)

        pieces = []
        for i in range(0, len(x), 128):
            a = x[i : i + 128]
            if name == "continuous":
                pieces.append(blended(self.local, a, tree, **par))
            else:
                pieces.append(estimate(self.local, a, tree(a), **par))
        return np.concatenate(pieces)

    def forecast(self, x, which="local"):
        a = self._inputs(x)
        options = self.options
        if which != "all" and which not in options:
            raise ValueError("此模型版本不提供所选方法。")
        methods = options if which == "all" else (which,)
        result = {}
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if "local" in methods:
                result["local"] = predict(self.local, a)
            file = "paper_98.ubj" if self.stage == "final" else "paper_78.ubj"
            if self.site:
                file = "paper_site.ubj"
            if any(
                k in methods for k in ["xgb", "equal", "stacked", "monotone", "smooth"]
            ):
                g = self._tree(a, file)
                if "xgb" in methods:
                    result["xgb"] = g
            if "grid" in methods:
                result["grid"] = self._tree(a, "grid_98.ubj")
            for k in ("equal", "stacked"):
                if k in methods or (k == "equal" and "smooth" in methods):
                    result[k] = np.concatenate(
                        [
                            self._combine(a[i : i + 128], g[i : i + 128], k)
                            for i in range(0, len(a), 128)
                        ]
                    )
            if "monotone" in methods:
                from src.shape import shape_predict

                result["monotone"] = (g + 2 * shape_predict(self.local, a)) / 3.0
            if "smooth" in methods:
                from src.smooth import transition

                result["smooth"] = transition(
                    self.local["x"][:, 6],
                    a,
                    result["equal"],
                    lambda aux: self.predict(aux, "equal"),
                )
                if "equal" not in methods:
                    del result["equal"]
            for name in MATERIAL_MODELS:
                if name in methods:
                    result[name] = self._material(a, name, file)
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError("预测结果异常，请检查输入数量级和单位。")
        return result

    def predict(self, x, which="local"):
        if which == "all":
            raise ValueError("多模型预测请调用 forecast。")
        return self.forecast(x, which)[which]

    def checks(self, x, which="local"):
        ref = self.local["x"]
        low = ref.min(0)
        high = ref.max(0)
        seen = {tuple(row) for row in ref}
        for row in self._inputs(x):
            flags = []
            if tuple(row) in seen:
                flags.append("训练集已有相同输入")
            out = [FIELDS[i] for i in np.flatnonzero((row < low) | (row > high))]
            if out:
                flags.append("超出训练范围（" + "、".join(out) + "）")
            nearby = ref[ref[:, 6] == row[6]]
            if not len(nearby):
                flags.append("未见过的弹性模量")
            else:
                if len(nearby) < 5:
                    flags.append(f"同弹性模量仅有 {len(nearby)} 个训练工况")
                if which not in MATERIAL_MODELS:
                    z = nearby[:, 1] * nearby[:, 4]
                    if not z.min() <= row[1] * row[4] <= z.max():
                        flags.append("同弹性模量下局部趋势外推")
                if which in MATERIAL_MODELS or (
                    which == "all" and "material" in self.options
                ):
                    support = nearby[nearby[:, 5] == row[5]]
                    if not len(support):
                        flags.append("无相同 E 和 Xb 的训练工况")
                    else:
                        if len(support) < 3:
                            flags.append(f"相同 E 和 Xb 仅有 {len(support)} 个训练工况")
                        v = support[:, 0] * support[:, 1] * support[:, 4]
                        if not v.min() <= row[0] * row[1] * row[4] <= v.max():
                            flags.append("相同 E 和 Xb 下局部趋势外推")
            yield "；".join(flags) if flags else ""


def read_table(path):
    values = []
    ids = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        names = r.fieldnames or []
        if len(names) != len(set(names)):
            raise ValueError("表头存在重复字段。")
        missing = [k for k in FIELDS if k not in names]
        if missing:
            raise ValueError("缺少输入字段 " + ", ".join(missing))
        for i, row in enumerate(r, 1):
            if None in row:
                raise ValueError(f"第 {i} 条数据列数超过表头。")
            ids.append(row.get("sample_id") or str(i))
            vals = []
            for key in FIELDS:
                try:
                    vals.append(float(row[key]))
                except (TypeError, ValueError) as e:
                    raise ValueError(
                        f"第 {i} 条记录的 {key} 缺失或无法转成数字。"
                    ) from e
            values.append(vals)
    if not values:
        raise ValueError("未找到输入数据。")
    return ids, matrix(values)


def main():
    cli = argparse.ArgumentParser(
        description="根据七项输入预测爆破块度 X50，输出单位为米。"
    )
    cli.add_argument("csv", type=Path, help="UTF-8 格式的输入 CSV")
    cli.add_argument("-o", "--output", type=Path, help="输出文件，省略时写入标准输出")
    cli.add_argument("--model", choices=(*MODELS, "all"), default="local")
    cli.add_argument("--model-dir", type=Path, help="可选的校准模型目录")
    cli.add_argument(
        "--stage",
        choices=["heldout", "final"],
        default="final",
        help="heldout 用于复核已冻结的 78 组模型",
    )
    args = cli.parse_args()
    try:
        if args.output and (
            args.output.resolve() == args.csv.resolve()
            or args.output.resolve() == (ROOT / "blast.csv").resolve()
        ):
            raise ValueError("输出文件不能覆盖输入或原始数据。")
        ids, x = read_table(args.csv)
        model = BlastPredictor(args.stage, folder=args.model_dir)
        results = model.forecast(x, args.model)
        names = ["x50_pred_m"] if len(results) == 1 else [f"x50_{k}_m" for k in results]

        def write(handle):
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["sample_id", *FIELDS, *names, "domain_note"])
            for i, (label, note) in enumerate(zip(ids, model.checks(x, args.model))):
                writer.writerow(
                    [label, *x[i], *[f"{p[i]:.8f}" for p in results.values()], note]
                )

        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
                write(handle)
        else:
            write(sys.stdout)
    except (OSError, ValueError, FloatingPointError, ImportError) as e:
        cli.error(str(e))


if __name__ == "__main__":
    main()
