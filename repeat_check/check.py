"""Rebuild group variance via pair differences; check split membership and every score."""

import itertools
import math

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from poa_refine.base import develop
from poa_typical.base import data, digest, index, typical, write

from .develop import DIGEST, HERE, MAIN, OUT, TYPES


def check():
    assert digest(HERE / "设计.md") == DIGEST
    train = pd.read_csv(OUT / "training_6240.csv.gz")
    pred = pd.read_csv(OUT / "predictions_1560.csv")
    raw, _, x, y, n = data()
    readings = raw.groupby("group").x50_m.apply(np.array)
    top = 0.0
    train_map = dict(tuple(train.groupby(["repeat", "fold"])))
    pred_map = dict(tuple(pred.groupby(["repeat", "fold"])))
    assert len(train_map) == len(pred_map) == 100
    for rep, k, t, v in develop():
        a, b = train_map[rep, k], pred_map[rep, k]
        np.testing.assert_array_equal(t, a.group)
        np.testing.assert_array_equal(v, b.group)
        np.testing.assert_array_equal(index()["fixed"][0], np.sort(np.r_[t, v]))
        np.testing.assert_allclose(a.e_gpa, x[t, 6])
        np.testing.assert_allclose(a.y, y[t])
        for z in [a, b]:
            ii = z.group.to_numpy()
            np.testing.assert_allclose(z.typical, typical(ii))
            limit = 0.03 / np.sqrt(n[ii])
            expected = np.minimum(
                np.maximum(0.3 * y[ii] + 0.7 * typical(ii), y[ii] - limit),
                y[ii] + limit,
            )
            np.testing.assert_allclose(
                z["limited" if z is a else "light"], expected, atol=1e-14, rtol=0
            )
        df = int((n[t] - 1).sum())
        assert len(a) == len(t) and a.repeat_df.eq(df).all()
        for term, log in [("absolute", False), ("relative", True)]:
            variance = 0
            for values in readings.loc[t]:
                if len(values) < 2:
                    continue
                val = np.log(values) if log else values
                variance += sum(
                    (v1 - v2) ** 2 for v1, v2 in itertools.combinations(val, 2)
                ) / len(val)
            variance /= max(df, 1)
            np.testing.assert_allclose(
                a["sigma_" + term], math.sqrt(variance), atol=1e-14, rtol=0
            )
            for e, d in a.groupby("e_gpa"):
                ix = d.group.to_numpy()
                m = n[ix]
                centre = math.fsum(1 / j for j in m) * variance / len(m)
                spread = (
                    np.var(np.log(y[ix]) if log else y[ix], ddof=1) if len(m) > 2 else 0
                )
                gain = (
                    1 / (1 + np.maximum(spread - centre, 0) * m / variance)
                    if len(m) > 2 and variance > 0
                    else np.zeros(len(m))
                )
                np.testing.assert_allclose(
                    gain, d["fraction_" + term], atol=1e-12, rtol=0
                )
                value = (
                    y[ix] ** (1 - gain) * d.typical.to_numpy() ** gain
                    if log
                    else y[ix] * (1 - gain) + d.typical.to_numpy() * gain
                )
                expected = np.clip(
                    value, y[ix] - 0.03 / np.sqrt(m), y[ix] + 0.03 / np.sqrt(m)
                )
                top = max(top, abs(d[term] - expected).max())
    assert top < 1e-12
    worst = 0.0
    count = 0
    for name in ["metrics", "per_repeat"]:
        table = pd.read_csv(OUT / (name + ".csv"))
        assert len(table) == (24 if name == "metrics" else 480)
        for row in table.itertuples(index=False):
            block = pred if name == "metrics" else pred[pred.repeat == row.repeat]
            v, p = block[row.target], block[row.structure + "_" + row.treatment]
            a = [
                root_mean_squared_error(v, p),
                mean_absolute_error(v, p),
                r2_score(v, p),
            ]
            worst = max(worst, max(abs(np.asarray(a) - [row.rmse, row.mae, row.r2])))
            assert len(p) == row.N
            count += 1
    flags = pd.read_csv(OUT / "decision.csv")
    assert len(flags) == len(MAIN) * len(TYPES[2:])
    assert worst < 1e-12 and not flags.advance.any()
    values = {
        "folds": len(train_map),
        "training_rows": len(train),
        "validation_rows": len(pred),
        "metric_rows": count,
        "max_error_label": float(top),
        "max_error_score": float(worst),
        "excluded_holdout": len(index()["fixed"][1]),
    }
    write(OUT / "verified.json", values)
    print(values)


if __name__ == "__main__":
    check()
