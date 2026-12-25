"""Fold-local transformations and TPE search for deterministic regressors."""

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import monotonic

import numpy as np
import optuna
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from common import RES, arrays, criterion, cv, features, load, report_cv, scores

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)
FAMILIES = ["xgb", "rf", "extra", "cat", "lgb", "svr", "knn"]


def transform(y, kind):
    if kind == "sqrt":
        return np.sqrt(y)
    if kind == "log":
        return np.log(y)
    return y


def restore(y, kind):
    if kind == "sqrt":
        return np.maximum(y, 0) ** 2
    if kind == "log":
        return np.exp(np.clip(y, -20, 5))
    return np.maximum(0, y)


def generate(tr, family):
    cat = tr.suggest_categorical
    fl = tr.suggest_float
    iv = tr.suggest_int
    views = ["raw", "phys", "plus", "geom", "compact", "reduced", "rock"]
    if family in ("svr", "knn"):
        views += ["log", "lphys", "lplus"]
    opt = {
        "view": cat("view", views),
        "target": cat("target", ["linear", "sqrt", "log"]),
        "policy": cat(
            "policy",
            ["mean", "median", "jitter"]
            if family == "knn"
            else ["mean", "median", "frequency", "half", "jitter"],
        ),
    }
    if family in ("xgb", "lgb", "cat"):
        opt.update(
            n_estimators=cat("n_estimators", [80, 150, 250, 400, 600]),
            learning_rate=fl("learning_rate", 0.012, 0.2, log=True),
            max_depth=iv("max_depth", 1, 5),
            reg_lambda=fl("reg_lambda", 0.05, 35, log=True),
        )
        if family != "cat":
            opt.update(
                reg_alpha=fl("reg_alpha", 1e-5, 0.15, log=True),
                min_child=iv("min_child", 1, 8),
                column=fl("column", 0.60, 1.0),
                prior=cat("prior", ["both", "u", "p", "none"]),
            )
        if family == "xgb":
            opt.update(subsample=fl("subsample", 0.62, 1.0))
        if family == "cat":
            opt.update(
                random_strength=fl("random_strength", 0.01, 4.0, log=True),
                bagging_temperature=fl("bagging_temperature", 0.0, 3.0),
            )
    elif family in ("rf", "extra"):
        opt.update(
            max_features=fl("max_features", 0.35, 1.0),
            min_samples_leaf=iv("min_samples_leaf", 1, 5),
            max_depth=iv("max_depth", 3, 14),
            bootstrap=cat("bootstrap", [False, True]),
            criterion=cat("loss", ["squared_error", "absolute_error"]),
        )
    elif family == "svr":
        opt.update(
            C=fl("C", 0.03, 40.0, log=True),
            epsilon=fl("epsilon", 0.002, 0.2, log=True),
            gamma=fl("gamma", 0.002, 1.2, log=True),
            kernel=cat("kernel", ["rbf", "laplace", "matern", "cauchy"]),
            e_scale=fl("e_scale", 0.5, 12.0, log=True),
            p_scale=fl("p_scale", 0.15, 1.6, log=True),
            geo_scale=fl("geo_scale", 0.25, 2.0, log=True),
        )
    elif family == "knn":
        opt.update(
            n_neighbors=iv("n_neighbors", 2, 13),
            weights=cat("weights", ["uniform", "distance"]),
            p=cat("p", [1, 2]),
            e_scale=fl("e_scale", 0.5, 22.0, log=True),
            p_scale=fl("p_scale", 0.1, 2.0, log=True),
            geo_scale=fl("geo_scale", 0.25, 2.0, log=True),
        )
    else:
        raise ValueError(family)
    return opt


def idx(view):
    # indices of pf, x_b, e_gpa in each feature map
    return {"phys": (3, 4, 5), "reduced": (2, 3, 4), "rock": (1, 2, 3)}.get(
        view.lstrip("l") if view != "log" else view, (4, 5, 6)
    )


def monotone(view, n, prior):
    p, u, _e = idx(view)
    v = [0] * n
    if prior in ["both", "p"]:
        v[p] = -1
    if prior in ["both", "u"]:
        v[u] = 1
    return v


def design(x, y, n, median, cfg, seed):
    pol = cfg["policy"]
    w = np.ones(len(y))
    if pol == "median":
        y = median
    if pol == "frequency":
        w = n.astype(float)
    if pol == "half":
        w = np.sqrt(n)
    if pol == "jitter":
        noise = np.random.default_rng(seed).uniform(-0.015, 0.015, (2, *x.shape))
        noise[:, :, -1] = 0
        x = np.concatenate([x, (x * (1 + noise)).reshape(-1, x.shape[1])])
        w = np.tile(w, 3) / 3
        y = np.tile(y, 3)
    return (
        features(x, cfg["view"]),
        transform(y, cfg["target"]),
        w / w.mean() if pol != "jitter" else w,
    )


class DistanceModel:
    def __init__(self, family, cfg):
        self.family = family
        self.cfg = cfg

    def _k(self, x):
        from scipy.spatial.distance import cdist

        r = cdist(x, self.ref) * np.sqrt(self.cfg["gamma"])
        typ = self.cfg["kernel"]
        if typ == "laplace":
            return np.exp(-r)
        if typ == "cauchy":
            return 1 / (1 + r * r)
        if typ == "matern":
            return (1.0 + r) * np.exp(-r)
        return np.exp(-r * r)

    def fit(self, x, y, weight):
        a = self.cfg
        self.center = x.mean(0)
        self.scale = x.std(0).clip(1e-7)
        p, _u, e = idx(a["view"])
        self.scale[:p] /= a["geo_scale"]
        self.scale[p] /= a["p_scale"]
        self.scale[e] /= a["e_scale"]
        self.ref = (x - self.center) / self.scale
        if self.family == "svr":
            self.model = SVR(
                kernel="precomputed", C=a["C"], epsilon=a["epsilon"], max_iter=200000
            )
            self.model.fit(self._k(self.ref), y, sample_weight=weight)
        else:
            self.model = KNeighborsRegressor(
                n_neighbors=a["n_neighbors"],
                weights=a["weights"],
                p=a["p"],
                algorithm="kd_tree",
                n_jobs=1,
            )
            self.model.fit(self.ref, y)
        return self

    def predict(self, x):
        z = (x - self.center) / self.scale
        return self.model.predict(self._k(z) if self.family == "svr" else z)


def fit(family, cfg, x, y, n, median, seed=11):
    design_x, yt, w = design(x, y, n, median, cfg, seed)
    cfg = cfg.copy()
    view = cfg.pop("view")
    cfg.pop("target")
    cfg.pop("policy")
    if family in ["xgb", "lgb"]:
        mono = monotone(view, design_x.shape[1], cfg.pop("prior"))
        leaf = cfg.pop("min_child")
        col = cfg.pop("column")
        if family == "xgb":
            from xgboost import XGBRegressor

            m = XGBRegressor(
                **cfg,
                min_child_weight=leaf,
                colsample_bytree=col,
                monotone_constraints=tuple(mono),
                n_jobs=1,
                random_state=seed,
            )
        else:
            from lightgbm import LGBMRegressor

            m = LGBMRegressor(
                **cfg,
                min_child_samples=leaf,
                colsample_bytree=col,
                monotone_constraints=mono,
                n_jobs=1,
                verbosity=-1,
                random_state=seed,
                force_col_wise=True,
            )
    elif family == "cat":
        from catboost import CatBoostRegressor

        m = CatBoostRegressor(
            iterations=cfg.pop("n_estimators"),
            depth=cfg.pop("max_depth"),
            l2_leaf_reg=cfg.pop("reg_lambda"),
            **cfg,
            bootstrap_type="Bayesian",
            allow_writing_files=False,
            verbose=False,
            random_seed=seed,
            thread_count=1,
        )
    elif family in ("rf", "extra"):
        cls = RandomForestRegressor if family == "rf" else ExtraTreesRegressor
        m = cls(n_estimators=100, n_jobs=1, random_state=seed, **cfg)
    elif family in ("knn", "svr"):
        return DistanceModel(family, {**cfg, "view": view}).fit(design_x, yt, w)
    else:
        raise ValueError(family)
    m.fit(design_x, yt, sample_weight=w)
    return m


def infer(m, cfg, x):
    return restore(m.predict(features(x, cfg["view"])), cfg["target"])


def evaluate(family, cfg, x, y, n, med, splits):
    p = np.full((1 + splits[-1][0], len(y)), np.nan)
    for i, (r, t, v) in enumerate(splits):
        m = fit(family, cfg, x[t], y[t], n[t], med[t], seed=660 + i)
        p[r, v] = infer(m, cfg, x[v])
    return p


def search(df, family, trials, seed, reps=2, cvseed=7103, verbose=False):
    x, y = arrays(df)
    n, med = df.n.to_numpy(), df["median"].to_numpy()
    splits = cv(len(y), reps, cvseed)
    sampler = optuna.samplers.TPESampler(
        seed=seed,
        multivariate=True,
        n_startup_trials=min(20, max(8, trials // 4)),
        n_ei_candidates=48,
    )
    s = optuna.create_study(sampler=sampler, direction="minimize")
    pars = []
    ys = []
    seen = {}
    if family == "xgb":
        s.enqueue_trial(
            {
                "view": "phys",
                "target": "linear",
                "policy": "mean",
                "n_estimators": 400,
                "learning_rate": 0.05,
                "max_depth": 2,
                "reg_lambda": 5.0,
                "reg_alpha": 0.00001,
                "min_child": 1,
                "column": 1.0,
                "prior": "both",
                "subsample": 1.0,
            }
        )

    def objective(tr):
        cfg = generate(tr, family)
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
            seen[key] = evaluate(family, cfg, x, y, n, med, splits)
        p = seen[key]
        pars.append(cfg)
        ys.append(p)
        score = criterion(y, p)
        if verbose and tr.number % 10 == 0:
            print(
                family,
                seed,
                tr.number,
                "score",
                round(score, 6),
                "best",
                round(min(score, s.best_value) if tr.number else score, 6),
            )
        return score

    s.optimize(objective, n_trials=trials)
    return pars, np.array(ys), np.array([q.value for q in s.trials])


def run(args):
    fam, it, seed, reps = args
    df = load()
    _x, y = arrays(df)
    st = monotonic()
    pars, p, z = search(df, fam, it, seed, reps, verbose=True)
    name = f"{fam}_{seed}"
    dest = RES / "dev" / "tpe" / name
    ps = {str(i): a for i, a in enumerate(p)}
    report_cv(dest, y, ps, pars)
    print(
        name,
        "done",
        round(monotonic() - st, 2),
        scores(y, p[z.argmin()]),
        pars[z.argmin()],
    )
    return name


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold-repeats", type=int, default=2)
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seeds", nargs="+", type=int, default=[137, 373])
    p.add_argument("--families", nargs="+", default=FAMILIES)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        fs = [
            pool.submit(run, (f, a.trials, s, a.fold_repeats))
            for s in a.seeds
            for f in a.families
        ]
        for fut in as_completed(fs):
            print("finished", fut.result())
