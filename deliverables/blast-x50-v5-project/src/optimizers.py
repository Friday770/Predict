"""Optimizer comparison on a discrete, fully tabulated inner-CV surface.

Only the objective of a requested index is supplied to each optimizer. Repeated
queries are cached. The full landscape is used afterwards for regret analysis.
"""

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import optuna
from scipy.stats import qmc

from paper_grid import CHUNK, CONFIGS, OUT, SPACE, collect_table, part_file

warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)
METHODS = ("random", "POA", "POA-diverse", "PSO", "TPE")
BUDGET = 240
RUNS = 12
SHAPE = np.array([len(choices) for choices in SPACE.values()])
# Initial combinations were not listed in the PDF. Explicit, common warm starts.
INITIAL = np.array(
    [
        [0, 0, 0, 0, 0, 0, 2],
        [1, 0, 1, 1, 0, 1, 3],
        [0, 2, 1, 0, 1, 0, 1],
        [1, 2, 2, 2, 1, 1, 2],
        [0, 3, 3, 3, 2, 2, 0],
        [1, 1, 0, 2, 0, 0, 3],
    ]
)


def encode(x):
    inds = np.clip((x * SHAPE).astype(int), 0, SHAPE - 1)
    return int(np.ravel_multi_index(inds, SHAPE))


def decode(k):
    return (np.array(np.unravel_index(k, SHAPE)) + 0.5) / SHAPE


class Oracle:
    def __init__(self, loss, seed):
        self.values = loss
        self.rng = np.random.default_rng(seed)
        self.seen = set()
        self.sequence = []
        self.stuck = 0
        self.calls = 0

    def new(self):
        while True:
            k = int(self.rng.integers(len(CONFIGS)))
            if k not in self.seen:
                return k

    def evaluate(self, k):
        self.calls += 1
        if k in self.seen:
            self.stuck += 1
        else:
            self.seen.add(k)
            self.sequence.append(k)
            self.stuck = 0
        return self.values[k]

    def move(self, x):
        x = x.clip(0, 1)
        k = encode(x)
        if self.stuck >= 200:
            k = self.new()
            x = decode(k)
        return x, self.evaluate(k)

    def done(self):
        return len(self.sequence) == BUDGET

    def init(self):
        start = [int(np.ravel_multi_index(row, SHAPE)) for row in INITIAL]
        for i in start:
            self.evaluate(i)
        for _ in range(6):
            self.evaluate(self.new())
        return np.stack([decode(k) for k in self.sequence]), np.array(
            [self.values[k] for k in self.sequence]
        )


def pelican(f, diverse=False):
    x, y = f.init()
    rnd = f.rng
    n, dim = x.shape
    # Alternative: replace repeated proposals with a low-discrepancy point
    # or a one-coordinate change from one of the current elites.
    if diverse:
        pool = iter(qmc.Sobol(dim, seed=int(rnd.integers(10**8))).random_base2(10))

    def step(j, cand):
        if diverse and encode(cand) in f.seen:
            for _ in range(6):
                trial = x[rnd.choice(y.argsort()[:3])].copy()
                ix = rnd.integers(dim)
                trial[ix] = (rnd.integers(SHAPE[ix]) + 0.5) / SHAPE[ix]
                if encode(trial) not in f.seen:
                    break
            else:
                trial = next(pool, rnd.random(dim))
            cand = trial
        trial, value = f.move(cand)
        if value < y[j]:
            x[j] = trial
            y[j] = value

    while not f.done():
        pid = rnd.integers(n)
        prey = x[pid].copy()
        v = y[pid]
        for j in range(n):
            xi = x[j]
            direction = prey - rnd.integers(1, 3) * xi if v < y[j] else xi - prey
            step(j, xi + rnd.random() * direction)
            if f.done():
                return
        for j in range(n):
            frac = (len(f.sequence) - n) / (BUDGET - n)
            step(j, x[j] + 0.2 * (1 - frac) * (2 * rnd.random(dim) - 1) * x[j])
            if f.done():
                return


def particle(f):
    x, y = f.init()
    rnd = f.rng
    best = x.copy()
    speed = (rnd.random(x.shape) - 0.5) * 0.18
    while not f.done():
        g = best[y.argmin()].copy()
        for i in range(len(x)):
            speed[i] = np.clip(
                0.72 * speed[i]
                + 1.49 * rnd.random(7) * (best[i] - x[i])
                + 1.49 * rnd.random(7) * (g - x[i]),
                -0.35,
                0.35,
            )
            x[i], v = f.move(x[i] + speed[i])
            if v < y[i]:
                y[i] = v
                best[i] = x[i]
            if f.done():
                return


def tpe(f, seed):
    f.init()
    sampler = optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=12, multivariate=True
    )
    study = optuna.create_study(sampler=sampler)
    names = list(SPACE)
    for k in f.sequence:
        study.enqueue_trial(dict(zip(names, decode(k))))
    for i in range(BUDGET):
        t = study.ask()
        pos = np.array([t.suggest_float(name, 0.0, 1.0) for name in names])
        k = encode(pos)
        if i >= 12 and k in f.seen:
            # Avoid consuming budget on duplicates. Sample an untested neighbour.
            for _ in range(20):
                u = pos.copy()
                j = f.rng.integers(7)
                u[j] = f.rng.random()
                if encode(u) not in f.seen:
                    break
            else:
                u = decode(f.new())
            study.tell(t, state=optuna.trial.TrialState.FAIL)
            study.enqueue_trial(dict(zip(names, u)))
            t = study.ask()
            k = encode(np.array([t.suggest_float(name, 0.0, 1.0) for name in names]))
        study.tell(t, float(f.evaluate(k)))
    assert f.done()


def optimize(method, loss, seed):
    f = Oracle(loss, seed)
    if method == "POA":
        pelican(f)
    elif method == "POA-diverse":
        pelican(f, True)
    elif method == "PSO":
        particle(f)
    elif method == "TPE":
        tpe(f, seed)
    elif method == "random":
        f.init()
        while not f.done():
            f.evaluate(f.new())
    else:
        raise ValueError(method)
    assert len(set(f.sequence)) == len(f.sequence) == BUDGET
    return np.asarray(f.sequence, dtype=np.int32)


def sweep(job):
    task, method, run = job
    target = OUT / "traces" / f"{task:02}_{method}_{run:02}.npy"
    if target.exists():
        return
    loss = np.load(OUT / "traces" / f"{task:02}_loss.npy")
    seq = optimize(method, loss, seed=20260 + run)
    tmp = target.with_suffix(".part.npy")
    np.save(tmp, seq)
    tmp.replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    opt = parser.parse_args()
    (OUT / "traces").mkdir(exist_ok=True)
    jobs = []
    for task in [25, *range(25)]:
        if not all(
            part_file(task, i).exists() for i in range(0, len(CONFIGS) // 4, CHUNK)
        ):
            continue
        f = OUT / "traces" / f"{task:02}_loss.npy"
        if not f.exists():
            np.save(f, collect_table(task)[:, 0])
        for method in METHODS:
            jobs.extend(
                [
                    (task, method, i)
                    for i in range(RUNS)
                    if not (OUT / "traces" / f"{task:02}_{method}_{i:02}.npy").exists()
                ]
            )
    print("New comparisons:", len(jobs))
    with ProcessPoolExecutor(opt.workers) as pool:
        fs = [pool.submit(sweep, j) for j in jobs]
        for i, f in enumerate(as_completed(fs)):
            f.result()
            if (i + 1) % 60 == 0:
                print(i + 1, "runs done")


if __name__ == "__main__":
    main()
