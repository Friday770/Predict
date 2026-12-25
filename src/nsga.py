"""Two-objective NSGA-II with Sobol start, bounded SBX and polynomial mutation."""

from bisect import bisect_right

import numpy as np
from scipy.stats import qmc

SIZE = 256
MAX_ROUNDS = 32
SEED = 90817
PENALTY = 0.012


def rank_crowding(values):
    """Non-dominated sorting in 2-D, grouping exact ties in the same layer."""
    n = len(values)
    order = np.lexsort((values[:, 1], values[:, 0]))
    ends = []
    ranks = np.empty(n, int)
    layers = []
    prev = None
    for i in order:
        a, b = values[i]
        if prev != (a, b):
            rank = bisect_right(ends, b)
            if rank == len(ends):
                ends.append(b)
                layers.append([])
            else:
                ends[rank] = b
            prev = (a, b)
        layers[rank].append(i)
        ranks[i] = rank
    distance = np.zeros(n)
    for layer in layers:
        distance[layer[0]] = distance[layer[-1]] = np.inf
        if len(layer) > 2:
            v = values[layer]
            denom = np.maximum(np.abs(v[-1] - v[0]), 1e-15)
            distance[layer[1:-1]] = (np.abs(v[2:] - v[:-2]) / denom).sum(1)
    return ranks, distance


def offspring(rng, pop, obj):
    size, dim = pop.shape
    rank, dist = rank_crowding(obj)
    a, b = rng.integers(size, size=(2, size))
    better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (dist[a] > dist[b]))
    chosen = np.where(better, a, b)
    x, y = pop[chosen].reshape(2, size // 2, dim)
    u = rng.random(x.shape)
    beta = np.where(u <= 0.5, 2 * u, 1 / (2 * (1 - u))) ** (1 / 11)
    beta = np.where(rng.random(x.shape) < 0.5, -beta, beta)
    beta = np.where(rng.random((len(x), 1)) < 0.9, beta, 1)
    mid, shift = (x + y) / 2, beta * (x - y) / 2
    child = np.concatenate([mid + shift, mid - shift]).clip(-1.0, 1.0)
    v = rng.random(child.shape)
    delta = np.where(v < 0.5, (2 * v) ** (1 / 16) - 1, 1 - (2 - 2 * v) ** (1 / 16))
    mutate = rng.random(child.shape) < 1 / dim
    return (child + np.where(mutate, 2 * delta, 0)).clip(-1, 1)


def evaluate(z, fn):
    err = fn(z)
    penalty = PENALTY * np.mean(z * z, axis=1)
    obj = err + penalty[:, None]
    assert np.isfinite(obj).all()
    return obj


def scalar(obj):
    return 0.8 * obj[:, 0] + 0.2 * obj[:, 1]


def optimize(dim, fn):
    rng = np.random.default_rng(SEED)
    pop = qmc.Sobol(dim, seed=SEED).random_base2(8) * 2 - 1
    assert len(pop) == SIZE
    pop[0] = 0.0
    obj = evaluate(pop, fn)
    init = pop.copy()
    initial_obj = obj.copy()
    log = []
    last = np.inf
    stall = 0
    for generation in range(MAX_ROUNDS + 1):
        if generation:
            child = offspring(rng, pop, obj)
            full = np.concatenate([pop, child])
            values = np.concatenate([obj, evaluate(child, fn)])
            rank, dist = rank_crowding(values)
            keep = np.lexsort((rng.random(len(full)), -dist, rank))[:SIZE]
            pop = full[keep]
            obj = values[keep]
        score = scalar(obj)
        now = score.min()
        if last - now > 1.0e-5:
            last = now
            stall = 0
        else:
            stall += 1
        rank, _ = rank_crowding(obj)
        log.append(
            [
                generation,
                now,
                obj[:, 0].min(),
                obj[:, 1].min(),
                (rank == 0).sum(),
                stall,
            ]
        )
        if generation >= 12 and stall >= 7:
            break
    sets = {
        "center": init[0:1],
        "sobol": init,
        "sobol16": init[np.argsort(scalar(initial_obj))[:16]],
        "nsga16": pop[np.argsort(score)[:16]],
        "pareto": np.unique(pop[rank == 0], axis=0),
    }
    return sets, np.array(log), initial_obj, obj, pop
