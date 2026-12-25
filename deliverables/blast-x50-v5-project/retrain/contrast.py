"""Refit with identical model structure and different training labels, plus an E-only control."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from retrain.analysis import grouped_bootstrap
from retrain.base import RESULTS, arr, csv, read, scores
from retrain.batch_mix import predict_parts
from retrain.consensus import labels
from retrain.consensus_eval import FIXED, cases
from retrain.methods import booster, six
from retrain.power import ANCHOR, alternatives, weights
from retrain.strata import adjust

DEST = RESULTS / "contrast"
NAMES = [
    "mean_e",
    "point_raw",
    "point",
    "point_adjusted",
    "con_raw",
    "consensus",
    "con_adjusted",
]


def compare(job):
    x, y, n, v = job
    eq = v[:, 6, None] == x[:, 6]
    baseline = np.divide(
        eq @ y, eq.sum(1), out=np.full(len(v), y.mean()), where=eq.sum(1) > 0
    )
    alt = adjust(x, y, n)["slope_lite"]
    typ = labels(x, y, n)[0]["consensus"]
    g0, g1, g2 = [
        booster().fit(six(x), z).predict(six(v)).astype(float) for z in (y, alt, typ)
    ]
    bp = weights(ANCHOR)[16:] / ANCHOR[0]
    bc = FIXED[:7] + FIXED[7:]
    raw = alternatives(x, y, n, v, g0) @ bp
    adj = alternatives(x, alt, n, v, g1) @ bp
    cr = predict_parts(x, y, n, v, g0) @ bc
    ca = predict_parts(x, typ, n, v, g2) @ bc
    return np.column_stack(
        [
            baseline,
            raw,
            (1 - ANCHOR[0]) * raw + ANCHOR[0] * adj,
            adj,
            cr,
            FIXED[:7].sum() * cr + FIXED[7:].sum() * ca,
            ca,
        ]
    )


def run(workers):
    DEST.mkdir(exist_ok=True, parents=True)
    _, d = read()
    x, y, n, _ = arr(d)
    plan = list(cases(x, y, n, d))
    jobs = [(x[t], y[t], n[t], x[v]) for *_, t, v in plan]
    with ProcessPoolExecutor(workers) as pool:
        preds = np.concatenate(list(pool.map(compare, jobs)))
    saved = pd.read_csv(RESULTS / "consensus" / "swarm_predictions.csv.gz")
    np.testing.assert_array_equal(saved.group, np.concatenate([z[-1] for z in plan]))
    np.testing.assert_allclose(
        saved.fixed, preds[:, NAMES.index("consensus")], atol=1e-11, rtol=0
    )
    f = saved[
        [
            "group",
            "members",
            "e_gpa",
            "suite",
            "repeat",
            "fold",
            "observed",
            "consensus",
        ]
    ].rename(columns={"consensus": "typical_ref"})
    f[NAMES] = preds
    old = pd.read_csv(RESULTS / "review" / "predictions.csv.gz")
    joint = f.assign(suite=f.suite.replace({"random": "three_e"})).merge(
        old, on=["suite", "repeat", "fold", "group"], how="inner", validate="one_to_one"
    )
    assert len(joint) == len(old)
    np.testing.assert_allclose(joint.point_x, joint.point_y, atol=1e-11, rtol=0)
    csv(f, DEST / "predictions.csv.gz")
    stats = []
    pairs = []
    for suite, z in f.groupby("suite"):
        for col, ref in [("observed", "observed"), ("typical_ref", "consensus")]:
            base = np.sum((z.mean_e - z[col]) ** 2)
            for model in NAMES:
                ratio = 1 - np.sum((z[model] - z[col]) ** 2) / base
                stats.append(
                    dict(
                        suite=suite,
                        reference=ref,
                        model=model,
                        n=len(z),
                        **scores(z[col], z[model]),
                        sse_reduction_vs_mean_e=ratio,
                    )
                )
            if suite in ("five", "ten", "random", "replay"):
                target = z.assign(observed=z[col])
                for a, b in [
                    ("point_raw", "point"),
                    ("con_raw", "consensus"),
                    ("mean_e", "point"),
                    ("mean_e", "consensus"),
                ]:
                    pairs.extend(
                        dict(suite=suite, reference=ref, **m)
                        for m in grouped_bootstrap(a, b, target)
                    )
    table = pd.DataFrame(stats)
    csv(table, DEST / "metrics.csv")
    csv(pd.DataFrame(pairs), DEST / "paired.csv")
    print(
        table.query(
            "(suite == 'five' and reference == 'observed') or (suite == 'random' and reference == 'consensus')"
        )
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers)
