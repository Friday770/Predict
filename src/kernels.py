"""Multi-kernel ridge (Gaussian process mean) with regularized ARD."""

from concurrent.futures import ProcessPoolExecutor
from time import monotonic

import numpy as np
import optuna
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from common import DEV_REPS, RES, arrays, criterion, cv, load, report_cv, scores
from tuning import restore, transform


def build(x):
    s, h, b, t, _p, _u, _e = x.T
    return np.column_stack([x, t * b, h * b, t / h, s * b])


def kernel(z, o, e, f, a):
    # positive semidefinite stationary covariance, plus a component shared at fixed E
    d = cdist(z, o, "sqeuclidean")
    kind = a["kernel"]
    if kind == "rbf":
        k = np.exp(-0.5 * d)
    elif kind == "matern":
        r = np.sqrt(d * 3)
        k = (1 + r) * np.exp(-r)
    elif kind == "exponential":
        k = np.exp(-np.sqrt(d))
    else:
        k = 1 / (1 + d)
    eq = e[:, None] == f[None, :]
    return (
        k
        + eq * (a["same"] + a["interaction"] * k)
        + a["linear"] * (z @ o.T) / z.shape[1]
    )


def encode(x, a, scale=None):
    f = build(x)
    if a["view"] == "log":
        f = np.log(f)
    elif a["view"] == "sqrt":
        f = np.sqrt(f)
    if scale is None:
        scale = (f.mean(0), np.where(f.std(0) < 1e-6, 1.0, f.std(0)))
    z = ((f - scale[0]) / scale[1]).clip(-6, 6) * np.asarray(a["w"])
    return z, scale


def fitgp(x, y, n, a):
    z, scale = encode(x, a)
    y = transform(y, a["target"])
    bias = y.mean()
    e = x[:, -1]
    k = kernel(z, z, e, e, a) + np.diag(a["alpha"] / (n ** a["frequency"]))
    coeff = solve(k, y - bias, assume_a="pos", check_finite=False)
    return {"z": z, "scale": scale, "e": e, "params": a, "coeff": coeff, "bias": bias}


def infergp(m, x):
    a = m["params"]
    z, _ = encode(x, a, m["scale"])
    k = kernel(z, m["z"], x[:, -1], m["e"], a)
    return restore(k @ m["coeff"] + m["bias"], a["target"])


def hparams(tr, aug):
    cat = tr.suggest_categorical

    def fl(name, lo, hi):
        return tr.suggest_float(name, lo, hi, log=True)

    p = {
        "view": cat("view", ["raw", "log", "sqrt"]),
        "target": cat("target", ["linear", "sqrt", "log"]),
        "kernel": cat("kernel", ["rbf", "matern", "exponential", "cauchy"]),
        "same": fl("same", 0.002, 6),
        "interaction": fl("interaction", 0.001, 5),
        "linear": fl("linear", 1e-4, 1.0),
        "alpha": fl("alpha", 0.003, 3.0),
        "frequency": cat("frequency", [0.0, 0.5, 1.0]),
    }
    p["w"] = [
        fl("f" + str(j), 0.015, 5.0 if j != 6 else 18.0)
        if j < (11 if aug else 8)
        else 0.0
        for j in range(11)
    ]
    return p


def search_gp(d, trials, seed, reps, aug, cvseed=7103):
    x, y = arrays(d)
    n = d.n.to_numpy()
    folds = cv(len(y), reps, cvseed)
    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(
            seed=seed, multivariate=True, n_startup_trials=36, n_ei_candidates=50
        )
    )
    predictions = []
    pars = []

    def objective(tr):
        params = hparams(tr, aug)
        p = np.full((reps, len(y)), np.nan)
        for r, t, v in folds:
            p[r, v] = infergp(fitgp(x[t], y[t], n[t], params), x[v])
        pars.append(params)
        predictions.append(p)
        return criterion(y, p)

    study.optimize(objective, n_trials=trials)
    return pars, np.array(predictions), np.array([t.value for t in study.trials])


def run(arg):
    seed, aug = arg
    d = load()
    _, y = arrays(d)
    st = monotonic()
    pars, p, z = search_gp(d, 600, seed, DEV_REPS, aug)
    name = f"gp{int(aug)}_{seed}"
    dest = RES / "dev" / "gp" / name
    report_cv(dest, y, {str(i): a for i, a in enumerate(p)}, pars)
    print(name, round(monotonic() - st, 2), scores(y, p[z.argmin()]), pars[z.argmin()])


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        list(
            pool.map(run, [(i, b) for i in [43, 131, 901, 2027] for b in [False, True]])
        )
