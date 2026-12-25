"""Repeated-observation sensitivity, isolated from the historical holdout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from poa_refine.base import arrays, develop
from poa_refine.batch import forward
from poa_refine.bounded import response
from poa_refine.final_model import components
from poa_typical.base import csv, data, digest, index, metrics, transform, write
from poa_typical.baselines import PAPER
from poa_typical.point import fit_point, matrix
from retrain.components import design, material

HERE = Path(__file__).resolve().parent
DIGEST = "2a591d5a04ac73c52aa7ba182a4ca23947736dbe16cf818a83057193444265ea"
OUT = HERE / "results"
MAIN = {
    "joint_material": "typical",
    "joint_local": "typical",
    "single_material": "light",
}
TYPES = ("raw", "limited", "absolute", "relative")


def labels(ids, raw, arr):
    """Only within-training-condition scatter affects the variance components."""
    x, y, n, a, _ = arr
    z = raw.loc[raw.group.isin(ids), ["group", "x50_m"]]
    groups = z.groupby("group", sort=True).x50_m
    np.testing.assert_array_equal(groups.size().index, ids)
    np.testing.assert_array_equal(groups.size(), n)
    np.testing.assert_allclose(groups.mean(), y, atol=1e-14, rtol=0)
    tab = pd.DataFrame(
        {
            "group": ids,
            "e_gpa": x[:, 6],
            "n": n.astype(int),
            "y": y,
            "typical": a,
            "limited": response(arr),
        }
    )
    df = int(len(z) - len(ids))
    tab["repeat_df"] = df
    tab["repeat_groups"] = int((n > 1).sum())
    for name, log in [("absolute", False), ("relative", True)]:
        observed = np.log(z.x50_m) if log else z.x50_m
        y0 = np.log(y) if log else y
        reference = np.log(a) if log else a
        residual = observed - observed.groupby(z.group).transform("mean")
        pooled = (residual.to_numpy() ** 2).sum() / max(df, 1)
        noise = pooled / n
        fraction = np.zeros(len(ids))
        for e in np.unique(x[:, 6]):
            part = x[:, 6] == e
            if part.sum() < 3 or df == 0 or pooled <= 0:
                continue
            between = max(np.var(y0[part], ddof=1) - noise[part].mean(), 0)
            fraction[part] = noise[part] / (between + noise[part])
        aim = y0 + fraction * (reference - y0)
        move = (np.exp(aim) if log else aim) - y
        bound = 0.03 / np.sqrt(n)
        tab[name] = y + np.clip(move, -bound, bound)
        tab["fraction_" + name] = fraction
        tab["sigma_" + name] = np.sqrt(pooled)
        assert ((tab[name] - y).abs() <= bound + 1e-14).all()
        assert ((tab[name] - a).abs() <= abs(y - a) + 1e-14).all()
    return tab


def predict(ar, q, label, tree):
    x, _, n, a, _ = ar
    d = design(x, label, n, q, np.zeros((len(q), 3)))
    base = (material(d) + tree * (1.0 - d[:, 6]) / 3).clip(min=0)
    offset, factor = components("flex", (x, label, n, a, label), q)
    local = (offset + factor * tree).clip(min=0)
    return {
        "joint_material": forward(q, base),
        "joint_local": forward(q, local),
        "single_material": base,
    }


def one(fold):
    rep, k, t, v = fold
    pool, holdout = index()["fixed"]
    assert not np.intersect1d(np.r_[t, v], holdout).size
    np.testing.assert_array_equal(np.sort(np.r_[t, v]), pool)
    a = arrays(t)
    q, y, n, typical, h = arrays(v)
    tab = labels(t, data()[0], a).assign(repeat=rep, fold=k)
    result = pd.DataFrame(
        {
            "repeat": rep,
            "fold": k,
            "group": v,
            "y": y,
            "typical": typical,
            "light": response((q, y, n, typical, h)),
        }
    )
    for name in TYPES:
        target = tab["y" if name == "raw" else name].to_numpy()
        model = fit_point(matrix(transform(a[0]), target), PAPER)
        tree = model.predict(matrix(transform(q))).astype(float)
        for kind, p in predict(a, q, target, tree).items():
            result[kind + "_" + name] = p
    return tab, result


def go(workers):
    assert digest(HERE / "设计.md") == DIGEST
    with ProcessPoolExecutor(workers) as p:
        frames = list(p.map(one, develop()))
    changes, pred = (
        pd.concat(group, ignore_index=True) for group in zip(*frames, strict=True)
    )
    assert len(changes) == 6240 and len(pred) == 1560
    assert pred.groupby("group").size().eq(20).all()
    assert not pred.group.isin(index()["fixed"][1]).any()
    for u in (changes, pred):
        assert not u.duplicated(["repeat", "fold", "group"]).any()
    assert changes.merge(pred, on=["repeat", "fold", "group"]).empty
    csv(changes, OUT / "training_6240.csv.gz")
    csv(pred, OUT / "predictions_1560.csv")
    all_scores = []
    per = []
    for struct, target in MAIN.items():
        for ref in (target, "y"):
            for method in TYPES:
                name = struct + "_" + method
                header = {"structure": struct, "target": ref, "treatment": method}
                all_scores.append({**header, **metrics(pred[ref], pred[name])})
                for nr, b in pred.groupby("repeat"):
                    per.append({**header, "repeat": nr, **metrics(b[ref], b[name])})
    scores = pd.DataFrame(all_scores)
    detail = pd.DataFrame(per)
    csv(scores, OUT / "metrics.csv")
    csv(detail, OUT / "per_repeat.csv")
    reference = scores.query(
        "structure=='joint_material' and target=='typical' and treatment=='limited'"
    ).iloc[0]
    assert abs(reference.rmse - 0.06080406444073228) < 1e-12
    decisions = []
    for struct, target in MAIN.items():
        sub = scores[
            (scores.structure == struct) & (scores.target == target)
        ].set_index("treatment")
        daily = detail[(detail.structure == struct) & (detail.target == target)].pivot(
            index="repeat", columns="treatment", values="rmse"
        )
        for candidate in TYPES[2:]:
            a = sub.loc[candidate]
            b = sub.loc["limited"]
            r = sub.loc["raw"]
            wins = int((daily[candidate] < daily.limited).sum())
            decisions.append(
                {
                    "structure": struct,
                    "target": target,
                    "method": candidate,
                    "rmse": a.rmse,
                    "vs_limited_m": a.rmse - b.rmse,
                    "vs_raw_m": a.rmse - r.rmse,
                    "mae_delta_m": a.mae - b.mae,
                    "wins": wins,
                    "advance": bool(
                        a.rmse < min(b.rmse, r.rmse) and a.mae <= b.mae and wins > 10
                    ),
                }
            )
    flags = pd.DataFrame(decisions)
    csv(flags, OUT / "decision.csv")
    folds = changes.groupby(["repeat", "fold"]).first()
    audit = {
        "protocol": DIGEST,
        "development_groups": 78,
        "excluded_fixed": 20,
        "n_predictions": len(pred),
        "n_train_rows": len(changes),
        "sets": len(frames),
        "fits": len(frames) * len(TYPES),
        "mean_abs_shift": {
            m: float((changes[m] - changes.y).abs().mean()) for m in TYPES[1:]
        },
        "variation": {
            c: [float(folds[c].min()), float(folds[c].median()), float(folds[c].max())]
            for c in ["repeat_df", "repeat_groups", "sigma_absolute", "sigma_relative"]
        },
        "advance": int(flags.advance.sum()),
    }
    write(OUT / "audit.json", audit)
    print(flags.to_string(index=False))
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    go(parser.parse_args().workers)
