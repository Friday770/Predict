"""CPU deployment latency and directional sensitivity. No training rerun."""

import platform
from time import perf_counter

import numpy as np
import pandas as pd

from common import RES, arrays, load, write_json
from predict import MODELS, BlastPredictor


def benchmark(model, x):
    output = []
    rounds = {1: 100, 98: 10}
    for kind in MODELS:
        for n, it in rounds.items():
            if kind == "monotone":
                it = 10 if n == 1 else 1
            v = x[:n]
            model.predict(v, kind)
            timings = []
            for _ in range(9):
                start = perf_counter()
                for _ in range(it):
                    model.predict(v, kind)
                timings.append((perf_counter() - start) * 1.0e3 / it)
            output.append(
                {
                    "model": kind,
                    "batch": n,
                    "repeats": 9,
                    "iterations": it,
                    "median_ms": float(np.median(timings)),
                    "p90_ms": float(np.quantile(timings, 0.9)),
                    "median_us_per_row": 1000 * np.median(timings) / n,
                }
            )
    return pd.DataFrame(output)


def directions(model, x):
    rows = []
    for col, field, sign in [(4, "pf", -1.0), (5, "x_b", 1.0)]:
        grid = np.linspace(x[:, col].min(), x[:, col].max(), 65)
        v = np.repeat(x, len(grid), 0)
        v[:, col] = np.tile(grid, len(x))
        output = model.forecast(v, "all")
        for name, y in output.items():
            h = sign * y.reshape(len(x), -1)
            reversals = (np.maximum.accumulate(h, axis=1) - h).max(1)
            if name in ["xgb", "grid", "monotone"]:
                assert reversals.max() < 2.0e-6
            rows.append(
                {
                    "model": name,
                    "feature": field,
                    "grid_points": len(grid),
                    "curves": len(x),
                    "reversals_gt_5mm": int((reversals > 0.005).sum()),
                    "max_reverse_m": float(reversals.max()),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = load(False)
    (RES / "summary").mkdir(exist_ok=True, parents=True)
    x, _ = arrays(d)
    m = BlastPredictor()
    a = benchmark(m, x)
    a.to_csv(RES / "summary" / "latency.csv", index=False)
    print(a.round(4).to_string(index=False))
    h = directions(m, x)
    h.to_csv(RES / "summary" / "response_check.csv", index=False)
    print(h.to_string(index=False))
    write_json(
        RES / "summary" / "runtime.json",
        {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
            "numpy": np.__version__,
        },
    )
