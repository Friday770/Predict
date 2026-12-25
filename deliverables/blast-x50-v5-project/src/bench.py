"""Development baselines and repeat-handling comparison using identical folds."""

from concurrent.futures import ProcessPoolExecutor
from time import monotonic

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from common import DEV_REPS, RES, arrays, cv, features, load, report_cv, scores


def base(name):
    prior = {
        "n_estimators": 500,
        "max_depth": 2,
        "learning_rate": 0.05,
        "min_child_weight": 1,
        "reg_lambda": 5,
        "reg_alpha": 0,
        "gamma": 0,
        "monotone_constraints": "(0,0,0,-1,1,0)",
        "random_state": 2026,
        "n_jobs": 1,
    }
    if name == "paper":
        return XGBRegressor(**prior)
    if name == "XGB":
        return XGBRegressor(random_state=2026, n_jobs=1)
    if name == "RF":
        return RandomForestRegressor(n_estimators=200, n_jobs=1, random_state=2026)
    if name == "ExtraTrees":
        return ExtraTreesRegressor(n_estimators=200, n_jobs=1, random_state=2026)
    if name == "LightGBM":
        return LGBMRegressor(
            n_estimators=120,
            min_child_samples=4,
            num_leaves=7,
            n_jobs=1,
            verbosity=-1,
            random_state=2026,
        )
    if name == "CatBoost":
        return CatBoostRegressor(
            depth=4,
            iterations=200,
            learning_rate=0.05,
            thread_count=1,
            allow_writing_files=False,
            verbose=False,
            random_seed=2026,
        )
    if name == "SVR":
        return make_pipeline(StandardScaler(), SVR(epsilon=0.03))
    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1))
    raise ValueError(name)


def run(arg):
    name, view, policy = arg
    d = load()
    x, y = arrays(d)
    fx = features(x, view)
    p = np.full((DEV_REPS, len(d)), np.nan)
    start = monotonic()
    for r, t, v in cv(len(d)):
        yy = y[t]
        xx = fx[t]
        if policy == "median":
            yy = d["median"].to_numpy()[t]
        if policy == "all":
            yy = np.concatenate(
                [np.fromstring(s, sep="|") for s in d.observations.to_numpy()[t]]
            )
            xx = np.repeat(xx, d.n.to_numpy()[t], axis=0)
        if policy == "jitter":
            rng = np.random.default_rng(5000 + r)
            noise = rng.uniform(-0.02, 0.02, (2, len(t), x.shape[1]))
            noise[:, :, -1] = 0
            xx = features(
                np.concatenate([x[t], (x[t] * (1 + noise)).reshape(-1, x.shape[1])]),
                view,
            )
            yy = np.tile(yy, 3)
        if name == "Mean":
            p[r, v] = yy.mean()
        else:
            m = base(name).fit(xx, yy)
            p[r, v] = np.maximum(0, m.predict(fx[v]))
    key = "-".join(arg)
    print(key, scores(y, p), round(monotonic() - start, 2), flush=True)
    return key, p


if __name__ == "__main__":
    args = [
        (m, v, "mean")
        for m in [
            "Mean",
            "Ridge",
            "RF",
            "ExtraTrees",
            "SVR",
            "CatBoost",
            "XGB",
            "LightGBM",
        ]
        for v in (["raw", "phys"] if m != "Mean" else ["raw"])
    ]
    args += [("paper", "phys", "mean")]
    args += [
        (m, "phys", p)
        for m in ["paper", "ExtraTrees", "CatBoost", "SVR"]
        for p in ["all", "jitter", "median"]
    ]
    with ProcessPoolExecutor(10) as pool:
        ps = dict(pool.map(run, args))
    print(
        report_cv(RES / "dev" / "baseline", arrays(load())[1], ps).to_string(
            index=False
        )
    )
