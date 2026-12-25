"""Screen generalization rules on the 78 development groups only."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bench import base
from common import RES, arrays, features, load, report_cv
from local import anchors
from pso import pso_predict


def jobs(data):
    for s in sorted(data.source.unique()):
        v = np.where(data.source == s)[0]
        t = np.where(data.source != s)[0]
        yield (s, data.iloc[t], data.iloc[v], v)


def run(job):
    s, d, z, v = job
    x, y = arrays(d)
    q, _ = arrays(z)
    pred = {"mean": np.full(len(z), y.mean()), "median": np.full(len(z), np.median(y))}
    for name in ["RF", "XGB", "LightGBM", "CatBoost", "ExtraTrees", "SVR", "paper"]:
        for view in ["raw", "phys", "rock"] if name != "paper" else ["phys"]:
            model = base(name)
            model.fit(features(x, view), y)
            pred[name + "_" + view] = np.maximum(model.predict(features(q, view)), 0)
    for view in ["raw", "log", "phys", "lphys", "rock"]:
        fx = features(x, view)
        fz = features(q, view)
        for log in [True, False]:
            for a in [5, 50]:
                m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(
                    fx, np.log(y) if log else y
                )
                h = m.predict(fz)
                pred[f"ridge_{view}_{log}_{a}"] = np.exp(h) if log else np.maximum(h, 0)
    for mode in ["focus", "core", "neutral", "site"]:
        pred["local_" + mode] = pso_predict(d, q, anchors(mode)[0])[0]
    return s, v, pred


if __name__ == "__main__":
    d = load()
    y = arrays(d)[1]
    ps = {}
    with ProcessPoolExecutor(10) as pool:
        for s, v, out in pool.map(run, jobs(d)):
            for name, phat in out.items():
                if name not in ps:
                    ps[name] = np.full(len(d), np.nan)
                ps[name][v] = phat
    ps["tree_avg"] = np.mean(
        [
            v
            for k, v in ps.items()
            if k.startswith(("RF", "XGB", "LightGBM", "CatBoost", "ExtraTrees"))
        ],
        0,
    )
    ps["linear_avg"] = np.mean([v for k, v in ps.items() if k.startswith("ridge")], 0)
    print(report_cv(RES / "dev" / "prefix", y, ps).to_string(index=False))
