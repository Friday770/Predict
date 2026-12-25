"""Check monotonicity for the same focal member while other inputs stay fixed."""

from itertools import combinations

import numpy as np
import pandas as pd
import xgboost as xgb

from poa_typical.base import csv, data, index
from retrain.clean import SCALE

from .base import OUT
from .bounded import parts
from .engine import EXPORTS, six
from .final_model import components
from .predict import Model


def pre(model, x):
    part = model.method
    tree = model.trees[part].predict(xgb.DMatrix(six(x), nthread=1)).astype(float)
    if part == "mild":
        return np.maximum(tree, 0.0)
    offset, w = (
        parts(part, model.arr, x)
        if part == "capmat"
        else components(part, model.arr, x)
    )
    return np.maximum(offset + w * tree, 0.0)


def projected(queries, own, others, peers, guarded):
    """Same focal predictions via direct local linear solves, independent of the CLI."""
    if not len(others):
        return own
    m = min(3, 1 + len(others))
    take = np.array(list(combinations(range(len(others)), m - 1)))
    u = np.empty((len(queries), len(take), m))
    u[:, :, 0] = own[:, None]
    u[:, :, 1:] = peers[take][None, :, :]
    mid = np.median(u, axis=2, keepdims=True)
    y = u.clip(mid - 0.1, mid + 0.1)
    if guarded:
        return (0.1 * y[:, :, 0] + 0.9 * y.mean(2)).mean(1)
    z = np.empty((*y.shape, 6))
    z[:, :, 0, :] = queries[:, None, :6]
    z[:, :, 1:, :] = others[take, :6][None]
    d = ((z[:, :, :, None, :] - z[:, :, None, :, :]) / SCALE) ** 2
    w = 1 / (m * np.sqrt(1.0 + d.sum(-1)))
    mat = np.eye(m) + 9.0 * (w.sum(3)[:, :, :, None] * np.eye(m) - w)
    sol = np.linalg.solve(mat, y[:, :, :, None])[:, :, :, 0]
    return sol[:, :, 0].mean(1)


def run():
    x = data()[2]
    rows = []
    cases = []
    for stage in ["fixed", "full"]:
        _t, v = index()[stage]
        models = {kind: Model(stage, kind, intervals=False) for kind in EXPORTS}
        tables = pd.read_csv(OUT / "core" / ("predictions.csv.gz"))
        truth = tables[tables.task.eq(stage)].sort_values("group")
        p0 = pre(models["batch"], x)
        p1 = pre(models["capmat"], x)
        cohorts = np.isin(np.arange(len(x)), v)
        paths = {}
        for j, field, sign in [(4, "pf", -1.0), (5, "x_b", 1.0)]:
            grid = np.unique(
                np.r_[x[:, j], np.linspace(x[:, j].min(), x[:, j].max(), 201)]
            )
            paths[field] = grid
            g = np.repeat(x, len(grid), axis=0)
            g[:, j] = np.tile(grid, len(x))
            curves = {
                k: np.concatenate(
                    [pre(m, g[start : start + 512]) for start in range(0, len(g), 512)]
                ).reshape(len(x), len(grid))
                for k, m in models.items()
                if k != "guarded"
            }
            curves["guarded"] = curves["mono"].copy()
            for i in range(len(x)):
                same = (
                    (x[:, 6] == x[i, 6])
                    & (cohorts == cohorts[i])
                    & (np.arange(len(x)) != i)
                )
                focus = g[i * len(grid) : (i + 1) * len(grid)]
                for k in ["batch", "guarded", "capmat"]:
                    curves[k][i] = projected(
                        focus,
                        curves[k][i],
                        x[same],
                        (p1 if k == "capmat" else p0)[same],
                        k == "guarded",
                    )
            for k, val in curves.items():
                paths[k + "_" + field] = val
                reverse = (np.maximum.accumulate(sign * val, axis=1) - sign * val).max(
                    1
                )
                span = np.ptp(val, axis=1)
                orig = val[np.arange(len(x)), np.searchsorted(grid, x[:, j])]
                np.testing.assert_allclose(orig, truth[k], atol=1.0e-12, rtol=0)
                if k in ["mono", "mild", "guarded"]:
                    assert reverse.max() <= 1.0e-7, (k, field, reverse.max())
                rows.append(
                    {
                        "stage": stage,
                        "method": k,
                        "field": field,
                        "N": len(x),
                        "knots": len(grid),
                        "reversed": int((reverse > 1.0e-7).sum()),
                        "over_5mm": int((reverse > 0.005).sum()),
                        "flat": int((span < 1.0e-7).sum()),
                        "max_violation_m": reverse.max(),
                        "median_change_m": np.median(span),
                    }
                )
                cases.append(
                    pd.DataFrame(
                        {
                            "stage": stage,
                            "method": k,
                            "field": field,
                            "group": np.arange(len(x)),
                            "members": truth.members.to_numpy(),
                            "reversal": reverse,
                            "span": span,
                        }
                    )
                )
        np.savez_compressed(OUT / ("ice_" + stage + ".npz"), **paths)
    csv(pd.DataFrame(rows), OUT / "ice.csv")
    csv(pd.concat(cases, ignore_index=True), OUT / "ice_groups.csv")
    print(pd.DataFrame(rows).round(6).to_string(index=False))


if __name__ == "__main__":
    run()
