"""Create input-only examples, check each portable model against its original predictions."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import xgboost as xgb

from .base import DIR, FIELDS, MODELS, OUT, csv, data, index, transform, write
from .distribution import cdf
from .interval import ROOT
from .point import where
from .predict import METHODS, QCOLS, Model, signatures


def export(repeats=25, core=False):
    _raw, d, x, _y, _n = data()
    z = transform(x)
    frame = d[FIELDS].copy()
    frame.insert(0, "sample_id", d.members)
    checks = []
    ex = DIR / "examples"
    ex.mkdir(exist_ok=True)
    csv(frame.iloc[index()["fixed"][1]], ex / "fixed20_inputs.csv")
    csv(frame.iloc[index()["fixed"][1][:3]], ex / "example.csv")
    for stage in ["fixed", "full"]:
        t, v = index()[stage]
        a = np.c_[x[t], z[t, 2]]
        uses = {}
        for method, (tree, qt, qe) in METHODS.items():
            if core and not (MODELS / stage / (tree + ".ubj")).exists():
                continue
            obs = xgb.Booster(params={"nthread": 1})
            obs.load_model(MODELS / stage / (tree + ".ubj"))
            counts = obs.get_score(importance_type="weight")
            uses[method] = {"pf": "f3" in counts, "x_b": "f4" in counts}
        write(
            MODELS / stage / "support.json",
            {
                "fields": FIELDS,
                "counts": {
                    str(float(k)): int((x[t, 6] == k).sum()) for k in np.unique(x[t, 6])
                },
                "min": a.min(0),
                "max": a.max(0),
                "uses": uses,
                "N": len(t),
                "original": signatures(x[t], "<f8"),
                "effective": signatures(z[t], "<f4"),
            },
        )
        for method, (tree, qt, qe) in METHODS.items():
            if core and method != "poa":
                continue
            start = perf_counter()
            model = Model(stage, method)
            load = perf_counter() - start
            pred = model.predict(frame, details=True)
            np.testing.assert_array_equal(pred.index[pred.match == "new"], v)
            np.testing.assert_array_equal(pred.index[pred.match == "seen_original"], t)
            p0 = pd.read_csv(where(stage, tree) / "pred.csv").prediction.to_numpy()
            np.testing.assert_allclose(pred.x50_typical_m, p0, atol=1.0e-12, rtol=0)
            delta = 0.0
            for label, name in [("typical", qt), ("event", qe)]:
                tab = pd.read_csv(ROOT / name / stage / "pred.csv.gz")
                q = tab[tab.variant == "complete"][QCOLS].to_numpy()
                got = pred[[label + "_" + k + "_m" for k in QCOLS]].to_numpy()
                np.testing.assert_allclose(got, q, rtol=0, atol=2.0e-12)
                np.testing.assert_allclose(
                    pred[label + "_p_gt"], 1.0 - cdf(0.2, q), rtol=0, atol=2.0e-10
                )
                delta = max(delta, np.max(abs(got - q)))
            for bad in [0.0, np.nan, -2.0, np.inf]:
                try:
                    model.predict(frame.iloc[:3].assign(pf=bad))
                except ValueError:
                    pass
                else:
                    raise AssertionError("Non-positive or non-finite inputs must fail")
            q = frame.sample(n=15, random_state=71).assign(x50_m=1.0e6)
            alt = model.predict(q)
            pd.testing.assert_frame_equal(
                alt,
                model.predict(frame).iloc[q.index].reset_index(drop=True),
                atol=1e-12,
            )
            single = model.predict(frame.iloc[[0]], details=True)
            pd.testing.assert_frame_equal(single, pred.iloc[:1], atol=1e-12)
            elapsed = []
            for _ in range(repeats):
                tic = perf_counter()
                model.predict(frame)
                elapsed.append((perf_counter() - tic) * 1000)
            a0 = model.predict(frame.assign(e_gpa=28.79))
            assert (a0.check == "unseen_E").all()
            checks.append(
                {
                    "stage": stage,
                    "method": method,
                    "records": len(frame),
                    "load_ms": load * 1e3,
                    "median_ms": np.median(elapsed),
                    "p90_ms": np.quantile(elapsed, 0.9),
                    "repeats": repeats,
                    "delta": delta,
                    "pf_used": uses[method]["pf"],
                }
            )
            if stage == "fixed":
                csv(pred.iloc[v], ex / f"fixed20_{method}.csv")
            else:
                csv(
                    model.predict(frame.iloc[index()["fixed"][1][:3]]),
                    ex / f"example_{method}.csv",
                )
            print(
                stage,
                method,
                "max |difference|",
                delta,
                "median ms",
                np.median(elapsed),
            )
    csv(pd.DataFrame(checks), OUT / ("inference_core.csv" if core else "inference.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", action="store_true")
    export(core=parser.parse_args().core)
