"""Optional batch point comparisons, with no interval or monotonicity claim."""

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from poa_typical.predict import checked
from retrain.batch_mix import predict_parts

from .batch import forward
from .engine import six
from .final_model import components
from .gp_engine import final, mix
from .predict import MODELS, Model, batches, read_inputs

NAMES = ["poa_mild", "single", "batch_mix", "material", "trend"]
MODELS_OUT = [
    "joint_v2_material_raw",
    "joint_v2_balanced",
    "joint_v2_trend_raw",
    "stack",
    "equal",
    "kriging",
    "kriging_half",
]


def design(ar, query, poa, tree):
    x, y, n, _a, _h = ar
    terms = []
    for kind in ["flex", "batch"]:
        offset, mult = components(kind, ar, query)
        terms.append(np.maximum(0.0, offset + mult * poa))
    old = predict_parts(x, y, n, query, tree)
    combo = 0.8 * old[:, 0] + 0.16 * old[:, 3] + 0.04 * old[:, 4]
    after = forward(query, np.column_stack([terms[1], combo, old[:, 6], old[:, 0]]))
    return np.column_stack([poa, terms[0], after])


def compare(frame, stage="full", root=MODELS):
    model = Model(stage, "mild", root, intervals=False)
    result = model.predict(frame)
    x, _ = checked(frame)
    method = json.loads((root / stage / "stack.json").read_text())
    if method["order"] != NAMES:
        raise ValueError("组合权重与基础模型顺序不一致")
    weights = np.asarray(method["weights"])
    tree = xgb.Booster(params={"nthread": 1})
    tree.load_model(root / stage / "material.ubj")
    tree.set_param({"nthread": 1, "device": "cpu"})
    limited = Model(stage, "capmat", root, intervals=False)
    spec = np.asarray(
        json.loads((root / stage / "kriging.json").read_text())["spec"], dtype=float
    )
    if spec.shape != (64, 17) or not np.isfinite(spec).all():
        raise ValueError("克里金参数不完整")
    codes = batches(frame)
    cols = np.empty((len(x), len(MODELS_OUT)))
    for label in np.unique(codes):
        use = codes == label
        q, ids, inv = np.unique(x[use], axis=0, return_index=True, return_inverse=True)
        mu = result.x50_typical_m.to_numpy()[use][ids]
        raw = tree.predict(xgb.DMatrix(six(q), nthread=1)).astype(float)
        a = design(model.arr, q, mu, raw)
        feats = a[:, :5]
        forest = (
            limited.trees["capmat"]
            .predict(xgb.DMatrix(six(q), nthread=1))
            .astype(float)
        )
        gp = mix(q, final(limited.arr, q, spec), forest)
        blend = (gp + limited.point(q)[0]) / 2
        vals = np.column_stack(
            [a[:, 5], a[:, 3], a[:, 4], feats @ weights, feats.mean(1), gp, blend]
        )
        cols[use] = vals[inv.reshape(-1)]
    out = result[
        [
            "sample_id",
            "batch_id",
            "stage",
            "match",
            "same_e_groups",
            "batch_e",
            "outside_range",
            "check",
        ]
    ].copy()
    out[[k + "_m" for k in MODELS_OUT]] = cols
    return out


def main():
    cli = argparse.ArgumentParser(description="仅用于同批工况的补充点预测对照。")
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--stage", choices=["fixed", "full"], default="full")
    args = cli.parse_args()
    if (
        args.output.suffix.lower() != ".csv"
        or args.output.exists()
        or args.output.is_symlink()
    ):
        cli.error("请使用新的 CSV 文件名")
    try:
        out = compare(read_inputs(args.input), args.stage)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        out.to_csv(
            args.output,
            mode="x",
            index=False,
            encoding="utf-8-sig",
            float_format="%.14g",
        )
    except (ValueError, OSError, ArithmeticError) as e:
        cli.error(str(e))
    print(f"{len(out)} 行研究对照已保存。各列为典型值点预测，单位 m，无整体单调保证。")


if __name__ == "__main__":
    main()
