"""Small-change point estimators. This module only needs the inference dependencies."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import lsq_linear

from poa_typical.predict import checked
from retrain.batch_mix import predict_parts

from .batch import forward
from .bounded import parts, response
from .direction import directed
from .engine import six
from .final_model import local
from .predict import MODELS, Model, batches, read_inputs, validate_numeric

COMPONENTS = ["tree", "geo", "power", "pooled", "material", "flex"]
CASES = {
    "caporder": ("typical", 4),
    "capblend": ("typical", 6),
    "lightorder": ("light", 4),
    "lightblend": ("light", 6),
}
BASIS = ["capmat", "caplocal"]
SINGLE = ["lightmat", "pre_capmat", "v2_material_raw"]


def pooled(x, u, q):
    """Fit a two-sign constrained trend, then partially pool training E intercepts."""
    _, k, counts = np.unique(x[:, 6], return_inverse=True, return_counts=True)
    wt = 1.0 / (counts[k] * len(counts))
    cols = [3, 4, 0, 1, 2, 5]
    z = np.log(six(x)[:, cols])
    v = np.log(six(q)[:, cols])
    scale = np.sqrt(wt @ ((z - wt @ z) ** 2)).clip(min=0.10)
    ref = np.array([-0.10, 0.20, 0.0, 0.0, 0.0, 0.0]) * scale
    lo = np.full(6, -np.inf)
    hi = np.full(6, np.inf)
    lo[1] = hi[0] = 0.0
    design = np.vstack([np.sqrt(wt[:, None]) * (z - wt @ z) / scale, np.eye(6)])
    y = np.r_[np.sqrt(wt) * (np.log(u) - wt @ np.log(u)), ref]
    opt = lsq_linear(design, y, bounds=(lo, hi), method="bvls")
    if not opt.success:
        raise ArithmeticError("先验岭回归未收敛")
    coef = opt.x / scale
    assert coef[0] <= 1.0e-12 and coef[1] >= -1.0e-12
    fitted = np.exp(z @ coef)
    base = (wt @ u) / (wt @ fitted)
    same = q[:, None, 6] == x[None, :, 6]
    # Three observations of shrinkage, as in the material estimator.
    bias = np.log(u / (base * fitted))
    centre = same @ bias / (same.sum(1) + 3.0)
    return np.exp(v @ coef + centre) * base


def initial(arr, q, tree, raw):
    """Return focal estimates before projection. No q-dependent feature statistics."""
    x, _, n, _, _ = arr
    u = response(arr)
    geo = local("mono", x, u, n, u, u, q)
    same = q[:, None, 6] == x[None, :, 6]
    w = same * np.sqrt(n)[None, :]
    w = w / w.sum(1, keepdims=True).clip(min=1)

    def prior(z):
        return z[:, 4] ** (-0.10) * z[:, 5] ** 0.20

    power = (w @ (u / prior(x))) * prior(q)
    trend = pooled(x, u, q)
    first = np.column_stack([np.maximum(tree, 0.0), geo, power, trend, raw])
    first[~same.any(axis=1)] = trend[~same.any(axis=1), None]
    if not np.isfinite(first).all() or (first < 0).any():
        raise ValueError("初值不在有效范围内")
    return first


def project(q, first):
    others = np.broadcast_to(first[:, 4:].mean(1, keepdims=True), first[:, :4].shape)
    signed = directed(q, first[:, :4], others, flat=True)
    full = np.column_stack([signed, forward(q, first[:, 4:])])
    modest = first + np.clip(0.70 * (full - first), -0.03, 0.03)
    return {"typical": full, "light": modest}


def predict_set(model, q, weights):
    mat = xgb.DMatrix(six(q), nthread=1)
    pre = []
    for name in BASIS:
        tree = model.trees[name].predict(mat).astype(float)
        if name == "capmat":
            focal = tree
        offset, share = parts(name, model.arr, q)
        pre.append((offset + share * tree).clip(min=0))
    first = initial(model.arr, q, focal, np.column_stack(pre))
    options = project(q, first)
    return np.column_stack(
        [options[obj][:, :n] @ weights[method] for method, (obj, n) in CASES.items()]
    )


def load(stage="full", root=MODELS):
    model = Model(stage, "capmat", root, intervals=False)
    for method in ("caplocal", "lightmat", "material"):
        extra = xgb.Booster(params={"nthread": 1, "device": "cpu"})
        extra.load_model(root / stage / (method + ".ubj"))
        extra.set_param({"nthread": 1, "device": "cpu"})
        model.trees[method] = extra
    meta = json.loads((root / stage / "moderate.json").read_text())
    if (
        meta["task"] != stage
        or meta["components"] != COMPONENTS
        or len(model.arr[0]) != meta["n"]
    ):
        raise ValueError("参数与模型不一致")
    weights = {}
    for name, (_, n) in CASES.items():
        w = np.array(meta["weights"][name], float)
        if (
            w.shape != (n,)
            or not np.isfinite(w).all()
            or min(w) < 0
            or abs(w.sum() - 1) > 1.0e-10
        ):
            raise ValueError("组合权重错误")
        weights[name] = w
    return model, weights


def single(model, q):
    mat = xgb.DMatrix(six(q), nthread=1)
    offset, share = parts("capmat", model.arr, q)
    raw = model.trees["material"].predict(mat).astype(float)
    old = predict_parts(*model.arr[:3], q, raw)[:, 0]
    results = [
        (offset + share * model.trees[m].predict(mat).astype(float)).clip(min=0)
        for m in ("lightmat", "capmat")
    ]
    return np.column_stack([*results, old])


def predict(frame, model, weights, single_only=False):
    x, z = checked(frame)
    validate_numeric(x)
    codes = batches(frame)
    counts = np.ones(len(x), int)
    out = pd.DataFrame(
        {
            "sample_id": frame.sample_id.to_numpy()
            if "sample_id" in frame
            else np.arange(1, len(frame) + 1),
            "batch_id": frame.batch_id.to_numpy() if "batch_id" in frame else codes + 1,
            "stage": model.stage,
        }
    )
    for name, values in model.support(x, z, counts).items():
        if name not in {"batch_e", "uses_peers"}:
            out[name] = values
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        solo = np.vstack([single(model, x[j : j + 256]) for j in range(0, len(x), 256)])
    if not np.isfinite(solo).all() or (solo < 0).any():
        raise ValueError("单行估计无效，请检查输入量纲")
    out[[k + "_m" for k in SINGLE]] = solo
    if single_only:
        return out
    result = np.empty((len(x), len(CASES)))
    for code in np.unique(codes):
        take = code == codes
        q, ix = np.unique(x[take], axis=0, return_inverse=True)
        _, rep, n = np.unique(q[:, 6], return_inverse=True, return_counts=True)
        counts[take] = n[rep.reshape(-1)][ix.reshape(-1)]
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            result[take] = predict_set(model, q, weights)[ix.reshape(-1)]
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError("预测无效，请检查输入量纲")
    out["batch_e"] = counts
    out[[m + "_m" for m in CASES]] = result
    return out


def main():
    p = argparse.ArgumentParser(description="轻度处理和先验方向对照，仅输出点预测。")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--stage", choices=["full", "fixed"], default="full")
    p.add_argument(
        "--single-only", action="store_true", help="仅计算三个互相独立的单行估计"
    )
    a = p.parse_args()
    if a.output.suffix.lower() != ".csv" or a.output.exists() or a.output.is_symlink():
        p.error("请指定一个新的 CSV 文件")
    try:
        frame = read_inputs(a.input)
        r = predict(frame, *load(a.stage), single_only=a.single_only)
        a.output.parent.mkdir(exist_ok=True, parents=True)
        r.to_csv(
            a.output, index=False, encoding="utf-8-sig", mode="x", float_format="%.14g"
        )
    except (ValueError, OSError, ArithmeticError) as exc:
        p.error(str(exc))
    print(f"{len(r)} 行。单行轻度模型见 lightmat_m，粒径单位 m。")
    if not a.single_only:
        print(
            "同批典型值见 caporder 和 capblend，轻度处理见 lightorder 和 lightblend。"
        )
    if r.match.ne("new").any() or r.check.ne("within_marginal_ranges").any():
        print("请检查 match 和 check 列，已见输入与超出训练范围的工况需要分别核对。")


if __name__ == "__main__":
    main()
