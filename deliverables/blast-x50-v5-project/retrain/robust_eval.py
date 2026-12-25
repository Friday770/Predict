"""Full matched-trend sensitivity experiment with untouched condition and event targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from retrain.analysis import grouped_bootstrap
from retrain.base import RESULTS, arr, csv, read, scores
from retrain.methods import booster, six
from retrain.power import ANCHOR, alternatives, estimate, weights
from retrain.recheck import checks
from retrain.robust import NAMES
from retrain.robust import estimate as robust
from retrain.strata import adjust

DEST = RESULTS / "robust"


def fit_predict(task):
    x, y, n, v = task
    lite = adjust(x, y, n)["slope_lite"]
    pred = []
    local = []
    for label in (y, lite):
        tree = booster().fit(six(x), label).predict(six(v)).astype(float)
        pred.append(alternatives(x, label, n, v, tree))
        a, _, _ = estimate(x, label, n, v, tree)
        local.append((0.75 * a[:, :2, 1] + 0.25 * a[:, :2, -1]).mean(1))
    pt = np.column_stack(pred) @ weights(ANCHOR)
    fallback = 0.25 * local[0] + 0.75 * local[1]
    return np.column_stack([pt, robust(x, y, lite, n, v, fallback, pt)])


def run(workers):
    raw, d = read()
    x, y, n, _ = arr(d)
    tasks = [(x[t], y[t], n[t], x[v]) for *_, t, v in checks(d)]
    with ProcessPoolExecutor(workers) as pool:
        pred = np.concatenate(list(pool.map(fit_predict, tasks)))
    f = pd.read_csv(RESULTS / "recheck" / "predictions.csv.gz")[
        ["suite", "repeat", "fold", "group", "members", "observed", "point"]
    ].copy()
    np.testing.assert_allclose(f.point, pred[:, 0], atol=1e-11, rtol=0)
    f[list(NAMES)] = pred[:, 1:]
    assert np.isfinite(pred).all() and np.all(pred > 0)
    csv(f, DEST / "predictions.csv.gz")
    log = []
    pairs = []
    for key, g in f.groupby("suite"):
        if key == "resampling":
            continue
        ev = g.merge(raw[["group", "x50_m"]], on="group")
        blue = g[g.observed > 0.70]
        for name in ("point", *NAMES):
            for sub, ref, tar in [
                (g, "observed", "observed"),
                (ev, "event", "x50_m"),
                (blue, "large", "observed"),
            ]:
                if not len(sub):
                    continue
                log.append(
                    dict(
                        suite=key,
                        reference=ref,
                        model=name,
                        n=len(sub),
                        **scores(sub[tar], sub[name]),
                    )
                )
        if key in ("five", "ten", "near"):
            pairs.extend(
                dict(suite=key, **z)
                for z in grouped_bootstrap("point", "robust_avg", g)
            )
    tab = pd.DataFrame(log)
    csv(tab, DEST / "metrics.csv")
    csv(pd.DataFrame(pairs), DEST / "paired.csv")
    print(
        tab.query("reference=='observed' and suite in ['five','ten']")
        .round(6)
        .to_string(index=False)
    )
    print(
        tab.query(
            "reference=='large' and suite=='five' and model in ['point','robust_avg']"
        )
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    run(p.parse_args().workers)
