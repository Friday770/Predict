"""Fixed references used to distinguish preprocessing from model changes."""

import numpy as np

from src.material import predict as material
from src.weighted import CENTER, predict, training

PRIOR = (-0.10, 0.20)
METHODS = ["xgb", "material", "local", "svr", "extra", "e_mean", "partial", "matched"]


def six(x):
    s, h, b, t, p, u, e = x.T
    return np.column_stack([s, h, b * t, p, u, e])


def booster():
    from xgboost import XGBRegressor

    return XGBRegressor(
        n_estimators=500,
        max_depth=2,
        learning_rate=0.05,
        min_child_weight=1,
        reg_lambda=5,
        reg_alpha=0,
        gamma=0,
        monotone_constraints="(0,0,0,-1,1,0)",
        random_state=2026,
        n_jobs=1,
        device="cpu",
    )


def predict_first(x, y, n, w, v, g):
    support = training(x, y, n * w ** (1 / 0.65), CENTER, PRIOR)
    a = material(support, v, g, 0.65, 0.0)
    b = predict(support, v)
    equal = x[None, :, 6] == v[:, None, 6]
    mask = equal * w
    matched = mask * (x[None, :, 5] == v[:, None, 5])
    e_mean = np.divide(
        mask @ y,
        mask.sum(1),
        out=np.full(len(v), np.average(y, weights=w)),
        where=mask.sum(1) > 0,
    )
    exclusive = np.divide(
        matched @ y, matched.sum(1), out=e_mean.copy(), where=matched.sum(1) > 0
    )
    k = matched.sum(1)
    conservative = (k * exclusive + 2 * e_mean) / (k + 2)
    return a, b, e_mean, conservative


def fit_predict(x, y, n, w, v):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    tree = booster().fit(six(x), y, sample_weight=w)
    g = tree.predict(six(v)).astype(float)
    a, b, c, d = predict_first(x, y, n, w, v, g)
    levels = np.unique(x[:, 6])

    def design(z):
        return np.c_[
            z,
            z[:, 2] * z[:, 3],
            z[:, 0] * z[:, 1] * z[:, 4],
            (z[:, 6, None] == levels).astype(float),
        ]

    X = design(x)
    Q = design(v)
    scale = StandardScaler().fit(X)
    mod = SVR(C=0.32, epsilon=0.024, kernel="rbf", gamma=0.04)
    f = mod.fit(scale.transform(X), y, sample_weight=w).predict(scale.transform(Q))
    forest = ExtraTreesRegressor(
        n_estimators=128, max_features=1.0, random_state=70211, n_jobs=1
    )
    h = forest.fit(X, y, sample_weight=w).predict(Q)
    return np.column_stack([g, a, b, f, h, c, (2 * a + c) / 3, d])
