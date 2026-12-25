"""Portable refit of the fixed models from labeled events, with a per-record change log."""

import argparse
import json
import platform
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xgboost as xgb

from retrain.batch_mix import coefs
from retrain.clean import reduce
from retrain.consensus import labels
from retrain.domain import risk_data
from retrain.forecast import FIELDS, Predictor, digest
from retrain.methods import six
from retrain.offset import FAMILIES, features, kernel, prior
from retrain.power import ANCHOR, alternatives, weights
from retrain.strata import adjust
from retrain.validate import read_labeled, table

LABELS = {
    "point": "工况实测均值",
    "lite": "工况实测均值（温和调整训练）",
    "continuous": "工况实测均值（读数连续过渡）",
    "bounded_xgb": "限幅训练的 XGBoost 工况预测",
    "xgb_mix": "两版处理标签、五种形式的 XGBoost 均值",
    "consensus": "三工况组合平均典型值（非单次实测）",
    "consensus_only": "三工况组合平均典型值（只用修改标签）",
    "old_xgb": "未改标签的 XGBoost 工况预测",
    "old_material": "未改标签的材料校准工况预测",
}
CONFIG = {
    "max_depth": 2,
    "learning_rate": 0.05,
    "min_child_weight": 1,
    "reg_lambda": 5,
    "reg_alpha": 0.0,
    "gamma": 0.0,
}
ITERATIONS = 500


def aggregate(ids, features, values):
    groups = {}
    for j, row in enumerate(features):
        groups.setdefault(tuple(row), []).append(j)
    indices = list(groups.values())
    x = np.array(list(groups))
    n = np.array([len(a) for a in indices], float)
    members = np.array(["|".join(ids[i] for i in a) for a in indices])
    y = np.array([fsum(values[a]) / len(a) for a in indices])
    return x, y, n, members, indices


def train(x, y, n, family="paper"):
    params = dict(
        objective="reg:squarederror",
        tree_method="hist",
        seed=2026,
        nthread=1,
        device="cpu",
        **CONFIG,
    )
    if family == "paper":
        params["monotone_constraints"] = "(0,0,0,-1,1,0)"
    if family not in ("paper", "extra"):
        delta = np.log(y) - prior(x)
        y = delta - kernel(x, n, x, family) @ delta
    return xgb.train(
        params,
        xgb.DMatrix(features(x, family), label=y, nthread=1),
        num_boost_round=ITERATIONS,
    )


def support_errors(x, y, n):
    # The published five-fold inner partitions use the same shuffled indices.
    inner = np.zeros((3, len(x)))
    for r in range(3):
        order = np.random.RandomState(323101 + r).permutation(len(x))
        for v in np.array_split(order, min(5, len(x))):
            v = np.sort(v)
            t = np.setdiff1d(np.arange(len(x)), v)
            z = adjust(x[t], y[t], n[t])["slope_lite"]
            parts = []
            for val in (y[t], z):
                tree = train(x[t], val, n[t]).inplace_predict(six(x[v])).astype(float)
                parts.append(alternatives(x[t], val, n[t], x[v], np.maximum(0, tree)))
            inner[r, v] = np.column_stack(parts) @ weights(ANCHOR)
    return risk_data(x, y, inner)


def refit(source, destination):
    source = Path(source)
    dest = Path(destination)
    if dest.exists():
        raise FileExistsError("请指定尚未使用的模型目录。")
    before = digest(source)
    ids, xx, yy = read_labeled(source)
    if before != digest(source):
        raise ValueError("读取期间实测表发生变化，请重试。")
    x, y, n, members, indices = aggregate(ids, xx, yy)
    if len(x) < 2:
        raise ValueError("计算折外历史误差需要至少两个不同的工况。")
    processed = {
        "observed": y,
        "slope_lite": adjust(x, y, n)["slope_lite"],
        "bounded": reduce(x, y, n, "bounded"),
        "consensus": labels(x, y, n)[0]["consensus"],
    }
    if not all(np.all(np.isfinite(a) & (a > 0)) for a in processed.values()):
        raise ValueError("处理后的标签异常，请核对输入量级。")
    config = {
        "point": weights(ANCHOR),
        "lite": weights(np.array([1, 1, 0, 0, 0.5])),
        "consensus": coefs(np.array([0.7, 0.5, 0.0, 0.0, 0.20, 0.20, 0.0])),
    }
    group = np.arange(len(x))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".x50-") as tmp:
        base = Path(tmp) / "bundle"
        folder = base / "final"
        folder.mkdir(parents=True)
        risk = support_errors(x, y, n)
        np.savez_compressed(
            folder / "support.npz",
            x=x,
            n=n,
            members=members,
            groups=group,
            risk=risk,
            **processed,
        )
        for key, z in processed.items():
            train(x, z, n).save_model(folder / (key + ".ubj"))
        config_list = []
        for label in ("slope_lite", "bounded"):
            for family in FAMILIES:
                key = f"xgb_mix_{len(config_list):02d}"
                # Reuse each paper-view tree, fitting only 8 extra trees.
                if family == "paper":
                    key = label
                else:
                    train(x, processed[label], n, family).save_model(
                        folder / (key + ".ubj")
                    )
                config_list.append(
                    dict(
                        label=label,
                        family=family,
                        key=key,
                        n_estimators=ITERATIONS,
                        **CONFIG,
                    )
                )
        manifest = {
            "stage": "final",
            "fields": FIELDS,
            "n": len(x),
            "events": len(ids),
            "groups": group.tolist(),
            "raw_sha256": before,
            "options": list(LABELS),
            "targets": LABELS,
            "weights": {k: w.tolist() for k, w in config.items()},
            "tpe": {"xgb_mix": config_list},
            "hashes": {p.name: digest(p) for p in sorted(folder.iterdir())},
            "python": platform.python_version(),
            "xgboost": xgb.__version__,
            "unit": "m",
            "source": "fixed refit without hyperparameter search",
        }
        (folder / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf8",
        )
        conditions = []
        ledgers = [None] * len(ids)
        for i, subset in enumerate(indices):
            changes = {k + "_m": v[i] for k, v in processed.items()}
            detail = dict(group=i, n=len(subset), **dict(zip(FIELDS, x[i])), **changes)
            conditions.append(dict(members=members[i], **detail))
            for j in subset:
                ledgers[j] = dict(
                    sample_id=ids[j],
                    x50_m=yy[j],
                    **detail,
                    **{k + "_delta_m": v[i] - yy[j] for k, v in processed.items()},
                )
        table(base / "conditions.csv", conditions)
        table(base / "changes.csv", ledgers)
        check = Predictor(folder=base)
        check.forecast(x, "all")
        if dest.exists():
            raise FileExistsError("请指定尚未使用的模型目录。")
        base.rename(dest)
    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="从原始实测重新计算训练标签，快速重训固定版本。不重新寻优。"
    )
    parser.add_argument(
        "data", type=Path, help="逐次实测 CSV，含唯一 sample_id、七个输入字段和 x50_m"
    )
    parser.add_argument("output", type=Path, help="新模型文件夹")
    args = parser.parse_args()
    try:
        m = refit(args.data, args.output)
    except (
        ValueError,
        OSError,
        TypeError,
        FloatingPointError,
        xgb.core.XGBoostError,
    ) as exc:
        parser.error(str(exc))
    print(
        f"已使用 {m['events']} 条实测、{m['n']} 个工况，重新拟合 {len(m['options'])} 个固定方案。"
    )
    print(
        f"已写入 {args.output}，用 --model-dir 指定该目录。请另用独立实测评价新模型。"
    )


if __name__ == "__main__":
    main()
