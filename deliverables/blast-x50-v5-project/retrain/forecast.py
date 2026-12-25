"""Offline V2 predictor. Run from the project root with python -m retrain.forecast."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from retrain.batch_mix import predict_parts
from retrain.domain import DEFAULT_RISK, continuous, flags
from retrain.methods import six
from retrain.offset import features, restore, trend
from retrain.power import alternatives

HOME = Path(__file__).resolve().parent
FIELDS = ("s_b", "h_b", "b_d", "t_b", "pf", "x_b", "e_gpa")
MAIN = ("point", "lite", "continuous", "point_pso")
BATCH = ("typical", "typical3", "typical_pso")
CONTROLS = (
    "bounded_xgb",
    "bounded_material",
    "bounded_pso",
    "graph3_pso",
    "graph9_pso",
    "old_xgb",
    "old_material",
)
TUNED = ("tpe_xgb", "typical_tpe", "xgb_mix")
CONSENSUS = ("consensus", "consensus_only", "consensus_pso")
METHODS = MAIN + BATCH + CONTROLS + TUNED + CONSENSUS
STAGES = ("final", "replay", "A", "B", "C")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def matrix(x):
    a = np.array(x, dtype=float, ndmin=2)
    if a.ndim != 2 or a.shape[1] != len(FIELDS) or len(a) == 0:
        raise ValueError("工况表应有至少一行，每行包含 7 个输入数值。")
    bad = np.argwhere(~np.isfinite(a) | (a <= 0))
    if len(bad):
        i, j = bad[0]
        raise ValueError(f"第 {i + 1} 条的 {FIELDS[j]} 应填写有限正数。")
    # Keep genuine readings. Remove only two-decimal float32 representation noise.
    with np.errstate(over="ignore", under="ignore"):
        single = a.astype(np.float32)
        if np.any((single <= 0) | ~np.isfinite(single)):
            raise ValueError("输入数值超出算法可以表示的范围。")
        rnd = a.round(2)
        return np.where((rnd > 0) & (single == rnd.astype(np.float32)), rnd, a)


def read_table(file):
    ids = []
    rows = []
    with Path(file).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        keys = reader.fieldnames or []
        if len(set(keys)) != len(keys):
            raise ValueError("输入表有重复列名。")
        absent = [k for k in FIELDS if k not in keys]
        if absent:
            raise ValueError("缺少输入列 " + "、".join(absent))
        for i, row in enumerate(reader, 1):
            if None in row:
                raise ValueError(f"第 {i} 条列数过多。")
            ids.append(row.get("sample_id") or str(i))
            line = []
            for key in FIELDS:
                try:
                    line.append(float(row[key]))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"第 {i} 条的 {key} 缺失或不是数字。") from exc
            rows.append(line)
    return ids, matrix(rows)


class Predictor:
    def __init__(self, stage="final", folder=None):
        if stage not in STAGES:
            raise ValueError("未知模型阶段。")
        self.path = (Path(folder) if folder else HOME / "models") / stage
        self.stage = stage
        self.info = json.loads(
            (self.path / "manifest.json").read_text(encoding="utf-8")
        )
        if self.info["stage"] != stage or tuple(self.info["fields"]) != FIELDS:
            raise ValueError("模型版本或字段定义不一致。")
        self.options = tuple(self.info["options"])
        self.w = {k: np.asarray(z) for k, z in self.info["weights"].items()}
        self.trees = {}
        with np.load(self._checked("support.npz"), allow_pickle=False) as pack:
            self.support = {k: pack[k] for k in pack.files}
        self.x = self.support["x"]
        self.n = self.support["n"]
        if len(self.x) != self.info["n"] or not np.array_equal(
            self.support["groups"], self.info["groups"]
        ):
            raise ValueError("训练数据与模型不匹配。")
        self.seen = {tuple(v) for v in self.x}

    def _checked(self, key):
        file = self.path / key
        if digest(file) != self.info["hashes"][key]:
            raise ValueError(f"{key} 与训练时的记录不符。")
        return file

    def _booster(self, key):
        if key not in self.trees:
            from xgboost import Booster

            model = Booster()
            model.load_model(self._checked(key + ".ubj"))
            model.set_param({"nthread": 1, "device": "cpu"})
            self.trees[key] = model
        return self.trees[key]

    def _tpe(self, name, q):
        predictions = []
        offsets = {}
        for member in self.info["tpe"][name]:
            label, family = member["label"], member["family"]
            if (label, family) not in offsets:
                offsets[label, family] = trend(
                    self.x, self.support[label], self.n, q, family
                )
            direct = self._booster(member["key"]).inplace_predict(features(q, family))
            predictions.append(restore(direct.astype(float), offsets[label, family]))
        return np.mean(predictions, axis=0)

    def _forecast(self, q, names):
        tree = {}
        parts = {}
        out = {}

        def g(key):
            if key not in tree:
                tree[key] = np.maximum(
                    0.0, self._booster(key).inplace_predict(six(q)).astype(float)
                )
            return tree[key]

        def h(key):
            if key not in parts:
                parts[key] = predict_parts(self.x, self.support[key], self.n, q, g(key))
            return parts[key]

        local = None
        for name in names:
            if name in TUNED:
                val = self._tpe(name, q)
            elif name == "continuous":
                val = continuous(
                    self.x, q, lambda a: self._forecast(a, ("point",))["point"]
                )
            elif name == "lite" and local is None:
                val = (
                    alternatives(
                        self.x, self.support["slope_lite"], self.n, q, g("slope_lite")
                    )
                    @ self.w[name][16:]
                )
            elif name in MAIN:
                if local is None:
                    local = np.column_stack(
                        [
                            alternatives(self.x, self.support[k], self.n, q, g(k))
                            for k in ["observed", "slope_lite"]
                        ]
                    )
                val = local @ self.w[name]
            elif name == "consensus_only":
                val = h("consensus")[:, 0]
            elif name in CONSENSUS:
                val = np.column_stack([h("observed"), h("consensus")]) @ self.w[name]
            elif name in BATCH:
                adjusted = "robust3" if name == "typical3" else "robust9"
                val = np.column_stack([h("observed"), h(adjusted)]) @ self.w[name]
            elif name.endswith("_pso"):
                key = name.split("_")[0]
                val = (
                    np.column_stack([h("observed")[:, :4], h(key)[:, :4]])
                    @ self.w[name]
                )
            else:
                key = "observed" if name.startswith("old_") else "bounded"
                val = g(key) if name.endswith("_xgb") else h(key)[:, 0]
            out[name] = val
        return out

    def choose(self, which):
        if which == "all":
            return self.options
        if which == "compare":
            return tuple(
                k
                for k in ("point", "bounded_xgb", "xgb_mix", "consensus", "typical")
                if k in self.options
            )
        if which not in self.options:
            raise ValueError(f"{self.stage} 可选模型为 " + ", ".join(self.options))
        return (which,)

    def forecast(self, x, which="point"):
        a = matrix(x)
        methods = self.choose(which)
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            parts = [
                self._forecast(a[i : i + 128], methods) for i in range(0, len(a), 128)
            ]
            ans = {k: np.concatenate([v[k] for v in parts]) for k in methods}
        if not all(np.all(np.isfinite(val) & (val >= 0)) for val in ans.values()):
            raise ValueError("预测异常，请核对输入单位与量级。")
        return ans

    def predict(self, x, which="point"):
        if which in ("all", "compare"):
            raise ValueError("多模型请使用 forecast 方法。")
        return self.forecast(x, which)[which]

    def checks(self, x, which="point"):
        q = matrix(x)
        methods = self.choose(which)
        e = q[:, 6, None] == self.x[:, 6]
        counts = e.sum(1)
        both = e & (q[:, 5, None] == self.x[:, 5])
        use_risk = "risk" in self.support and any(k in MAIN for k in methods)
        risk = (
            flags(self.support["risk"], q)[1] if use_risk else np.full(len(q), np.nan)
        )
        lo, hi = self.x.min(0), self.x.max(0)
        for row, n, both_i, r in zip(q, counts, both, risk):
            notes = []
            if tuple(row) in self.seen:
                notes.append("训练中已有相同输入")
            outside = [FIELDS[j] for j in np.flatnonzero((row < lo) | (row > hi))]
            if outside:
                notes.append("超训练范围（" + "、".join(outside) + "）")
            if n == 0:
                notes.append("未见弹性模量，需本地实测校准")
            elif n < 3:
                notes.append("同 E 历史工况不足 3 个")
            if np.isfinite(r) and r > DEFAULT_RISK:
                notes.append("点预测在同 E 下历史误差较大")
            if any(k not in ["old_xgb", "bounded_xgb"] for k in methods) and n:
                if not np.any(both_i):
                    notes.append("无相同 E、Xb 的训练工况")
                else:
                    t = self.x[both_i]
                    z = t[:, 0] * t[:, 1] * t[:, 4]
                    if not z.min() <= row[0] * row[1] * row[4] <= z.max():
                        notes.append("相同 E、Xb 下局部趋势外推")
            yield (
                int(n),
                int(both_i.sum()),
                None if not np.isfinite(r) else float(r),
                "；".join(notes),
            )


def main():
    parser = argparse.ArgumentParser(
        description="用 7 项输入估算 X50（米）。point 面向工况实测均值，consensus 面向组合平均典型值。"
    )
    parser.add_argument("csv", type=Path)
    parser.add_argument("--stage", choices=STAGES, default="final")
    parser.add_argument(
        "--model-dir", type=Path, help="可选，指定 refit 新生成的模型目录"
    )
    parser.add_argument("--model", choices=(*METHODS, "compare", "all"), default=None)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    which = args.model or ("point" if args.stage in ("final", "replay") else "typical")
    try:
        if args.output:
            dst = args.output.resolve()
            reserved = [args.csv.resolve(), (HOME.parent / "blast.csv").resolve()]
            if (
                dst in reserved
                or (
                    args.model_dir
                    and dst.is_relative_to(args.model_dir.resolve() / args.stage)
                )
                or any(
                    dst.is_relative_to(HOME / k)
                    for k in ["processed", "models", "results"]
                )
            ):
                raise ValueError("禁止覆盖输入、原始数据、处理表或训练结果。")
        ids, x = read_table(args.csv)
        fitted = Predictor(args.stage, args.model_dir)
        pred = fitted.forecast(x, which)
        heads = [f"x50_{k}_m" for k in pred]
        detail = " / ".join(dict.fromkeys(fitted.info["targets"][k] for k in pred))

        def emit(handle):
            w = csv.writer(handle, lineterminator="\n")
            w.writerow(
                [
                    "sample_id",
                    *FIELDS,
                    *heads,
                    "stage",
                    "target_note",
                    "same_e_n",
                    "same_e_xb_n",
                    "point_support_rmse_m",
                    "domain_note",
                ]
            )
            for i, (num, both, risk, note) in enumerate(fitted.checks(x, which)):
                w.writerow(
                    [
                        ids[i],
                        *x[i],
                        *[f"{a[i]:.10f}" for a in pred.values()],
                        args.stage,
                        detail,
                        num,
                        both,
                        "" if risk is None else f"{risk:.6f}",
                        note,
                    ]
                )

        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            with args.output.open("w", encoding="utf-8-sig", newline="") as h:
                emit(h)
        else:
            emit(sys.stdout)
    except (OSError, ValueError, ImportError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
