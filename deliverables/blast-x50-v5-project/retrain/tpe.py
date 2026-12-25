"""Withhold each outer fold from all TPE calls. Store trajectories and raw OOF errors."""

import argparse
import hashlib
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import optuna
import xgboost as xgb

from retrain.base import HERE, RESULTS, arr, plans, read, write
from retrain.batch_data import LEVELS, trials
from retrain.clean import reduce
from retrain.crossfit import REPS, inner_plan
from retrain.offset import FAMILIES, features, kernel, prior, restore
from retrain.strata import adjust

DEST = RESULTS / "tpe"
BUDGET = 80
SEED = 55411
SPACE = {
    "max_depth": [1, 2, 3, 4],
    "learning_rate": [0.025, 0.05, 0.10, 0.20],
    "min_child_weight": [1, 2, 4, 8],
    "reg_lambda": [1, 3, 5, 10, 20],
    "reg_alpha": [0.0, 0.003, 0.01, 0.03],
    "gamma": [0.0, 0.0001, 0.001, 0.003],
    "n_estimators": [50, 100, 200, 300, 500],
}
CONTROL = {
    "max_depth": 2,
    "learning_rate": 0.05,
    "min_child_weight": 1,
    "reg_lambda": 5,
    "reg_alpha": 0.0,
    "gamma": 0.0,
    "n_estimators": 500,
}
MODELS = ["best", "top8", "start", "balanced", "interior"]
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
optuna.logging.set_verbosity(optuna.logging.ERROR)


def signature():
    h = hashlib.sha256()
    for file in [
        "tpe",
        "offset",
        "methods",
        "base",
        "strata",
        "crossfit",
        "clean",
        "batch_data",
    ]:
        h.update((HERE / (file + ".py")).read_bytes())
    h.update(xgb.__version__.encode())
    h.update(optuna.__version__.encode())
    return h.hexdigest()


def params(config):
    a = {k: config[k] for k in SPACE if k != "n_estimators"}
    if config["family"] == "paper":
        a["monotone_constraints"] = "(0,0,0,-1,1,0)"
    return dict(
        objective="reg:squarederror",
        tree_method="hist",
        seed=2026,
        nthread=1,
        device="cpu",
        **a,
    )


class Model:
    def __init__(self, x, y, n, q):
        self.data = {}
        self.files = {}
        self.train = {}
        self.info = {}
        for family in FAMILIES:
            if family not in ["paper", "extra"]:
                t = kernel(x, n, x, family)
                v = kernel(x, n, q, family) if len(q) else None
            for k, z in y.items():
                key = k, family
                if family in ("paper", "extra"):
                    offset = None
                    response = z
                else:
                    delta = np.log(z) - prior(x)
                    response = delta - t @ delta
                    offset = prior(q) + v @ delta if len(q) else None
                self.info[key] = (response, offset)
                self.train[key] = xgb.DMatrix(
                    features(x, family), label=response, nthread=1
                )
            if len(q):
                self.data[family] = xgb.DMatrix(features(q, family), nthread=1)

    def fit(self, par):
        key = par["label"], par["family"]
        booster = xgb.train(
            params(par), self.train[key], num_boost_round=par["n_estimators"]
        )
        return booster

    def predict(self, par):
        key = par["label"], par["family"]
        booster = self.fit(par)
        y = booster.predict(self.data[key[1]]).astype(float)
        return restore(y, self.info[key][1])


def process(x, y, n, typ):
    if typ:
        return {"robust9": y}
    return {
        "bounded": reduce(x, y, n, "bounded"),
        "slope_lite": adjust(x, y, n)["slope_lite"],
    }


def plans_inner(x, key, batch):
    if batch is None:
        yield from inner_plan(x[:, 6], key)
    else:
        for k in np.unique(batch):
            yield 0, np.flatnonzero(batch != k), np.flatnonzero(batch == k)


def task_file(i):
    return DEST / "cache" / f"{i:03}.npz"


def study(i, key, t, v, x, y, n, q, batch, inner_base, outer_base, identity):
    path = task_file(i)
    if path.exists():
        with np.load(path) as z:
            if (
                str(z["signature"]) == identity
                and np.array_equal(t, z["train"])
                and np.array_equal(v, z["test"])
            ):
                return i, 0
    labels = ["bounded", "slope_lite"] if batch is None else ["robust9"]
    sets = []
    reps = REPS if batch is None else 1
    count = np.zeros((reps, len(t)), int)
    for r, a, b in plans_inner(x, key, batch):
        assert len(set(a) & set(b)) == 0 and len(a) + len(b) == len(t)
        models = Model(x[a], process(x[a], y[a], n[a], batch is not None), n[a], x[b])
        sets.append((r, b, models))
        count[r, b] += 1
    assert np.all(count == 1)
    configs = []
    raw = []
    cache = {}
    values = []

    def loss(p):
        return 0.8 * np.sqrt(np.mean((p - y) ** 2)) + 0.2 * np.abs(p - y).mean()

    opt = optuna.create_study(
        sampler=optuna.samplers.TPESampler(
            seed=SEED, multivariate=True, n_startup_trials=18
        ),
        direction="minimize",
    )
    for k in labels:
        for family in FAMILIES:
            opt.enqueue_trial({"label": k, "family": family, **CONTROL})

    def evaluate(trial):
        par = {
            "label": trial.suggest_categorical("label", labels),
            "family": trial.suggest_categorical("family", FAMILIES),
        }
        for k, choices in SPACE.items():
            par[k] = trial.suggest_categorical(k, choices)
        unique = tuple(par.values())
        if unique in cache:
            return cache[unique]
        inner = np.zeros_like(count, dtype=float)
        for r, vv, est in sets:
            inner[r, vv] = est.predict(par)
        objective = loss(inner)
        configs.append(par)
        raw.append(inner)
        values.append(objective)
        cache[unique] = objective
        return objective

    while len(values) < BUDGET and len(opt.trials) < BUDGET * 2:
        opt.optimize(evaluate, n_trials=BUDGET - len(values), show_progress_bar=False)
    order = np.argsort(values, kind="stable")[:8]
    default = np.arange(len(labels) * len(FAMILIES))
    top = np.mean(np.array(raw)[order], axis=0)
    width = np.linspace(0, 1, 101)
    penalties = np.array(
        [loss(w * top + (1 - w) * inner_base) + 0.005 * w**2 for w in width]
    )
    fraction = width[np.argmin(penalties)]
    pred = np.empty((len(v), len(MODELS)))
    fitted = {}
    if len(v):
        ext = Model(x, process(x, y, n, batch is not None), n, q)
        for j in np.union1d(order, default):
            fitted[j] = ext.predict(configs[j])
        avg = np.mean([fitted[j] for j in order], axis=0)
        pred[:, 0] = fitted[order[0]]
        pred[:, 1] = avg
        pred[:, 2] = np.mean([fitted[j] for j in default], axis=0)
        pred[:, 3] = 0.5 * (outer_base + avg)
        pred[:, 4] = fraction * avg + (1 - fraction) * outer_base
    args = np.array([list(c.values()) for c in configs], dtype=str)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        train=t,
        test=v,
        params=args,
        objective=values,
        order=order,
        inner_top=top,
        inner_best=raw[order[0]],
        fraction=fraction,
        pred=pred,
        signature=identity,
        tree_fits=len(values) * len(sets) + len(fitted),
        attempts=len(opt.trials),
    )
    tmp.replace(path)
    return i, len(values)


def run_job(job):
    return study(*job)


def jobs():
    from retrain.batch_mix import coefs
    from retrain.power import ANCHOR, weights

    _raw, d = read()
    x, y, n, _ = arr(d)
    sign = signature()
    for i, (kind, _, _, t, v) in enumerate(plans(d)):
        with np.load(RESULTS / "factors" / f"{i:03}.npz") as fac:
            inner = fac["inner"] @ weights(ANCHOR)
            outer = fac["outer"] @ weights(ANCHOR)
        yield i, kind, t, v, x[t], y[t], n[t], x[v], None, inner, outer, sign
    j = i + 1
    with np.load(RESULTS / "batch" / "folds.npz") as pack:
        a = pack["inner"]
        b = pack["outer"]
        versions = pack["labels"]
        assignment = pack["assignment"]

    def combine(parts):
        p = parts[:, [0, LEVELS.index("robust9")], :]
        return p.reshape(len(p), -1) @ coefs(
            np.array([0.7, 0.5, 0.0, 0.0, 0.2, 0.2, 0.0])
        )

    for k, trial in enumerate(trials(x, y, n)):
        np.testing.assert_array_equal(assignment[k], trial.assignment)
        np.testing.assert_allclose(versions[k], trial.labels, atol=1e-13, rtol=0)
        group = trial.assignment
        for fold in range(4 if trial.kind == "spread" and trial.repeat == 0 else 3):
            t = np.flatnonzero(group != fold)
            v = np.flatnonzero(group == fold)
            inner = combine(a[k, 3 - fold - group[t], t] if fold < 3 else b[k])[None]
            outer = combine(b[k, v]) if len(v) else np.array([])
            yield (
                j,
                trial.kind,
                t,
                v,
                x[t],
                trial.labels[t, LEVELS.index("robust9")],
                n[t],
                x[v],
                group[t],
                inner,
                outer,
                sign,
            )
            j += 1


def run(workers):
    (DEST / "cache").mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    inputs = list(jobs())
    print("tasks", len(inputs), "workers", workers, "budget", BUDGET)
    with ProcessPoolExecutor(workers) as pool:
        for step, (idx, done) in enumerate(pool.map(run_job, inputs)):
            assert idx == step
            if step % 20 == 0 or step + 1 == len(inputs):
                print(
                    step + 1,
                    "of",
                    len(inputs),
                    "last",
                    done,
                    "elapsed",
                    round(time.monotonic() - start, 2),
                )
    write(
        DEST / "run.json",
        {
            "tasks": len(inputs),
            "seconds": time.monotonic() - start,
            "workers": workers,
            "seed": SEED,
            "budget": BUDGET,
            "space": SPACE,
            "code": signature(),
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=28)
    run(ap.parse_args().workers)
