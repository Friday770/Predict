"""Training-fold graph filters and robust controls. Units are metres."""

import numpy as np

SCALE = np.array([0.20, 1.50, 8.0, 0.60, 0.20, 0.30])
MAIN = "bounded"
MAIN_POLICIES = [
    "observed",
    "median",
    "winsor",
    "residual",
    "bayes",
    "matched",
    "graph1",
    "bounded",
    "graph3",
    "graph9",
    "mean_e50",
    "weighted",
]
VERSIONS = ["observed", "graph1", "bounded", "graph3", "graph9"]
LEVEL = {"graph1": 1.0, "bounded": 3.0, "graph3": 3.0, "graph9": 9.0}


def links(x):
    dx = (x[:, None, :6] - x[None, :, :6]) / SCALE
    same = x[:, None, 6] == x[None, :, 6]
    return same / np.sqrt(1 + np.sum(dx * dx, axis=2))


def graph(x):
    a = links(x)
    a = a / (x[:, None, 6] == x[None, :, 6]).sum(axis=1, keepdims=True)
    return np.diag(a.sum(1)) - a


def clip(y, b, n):
    lim = 0.10 / np.sqrt(n)
    return y + np.clip(b - y, -lim, lim)


def reduce(x, y, n, version):
    if version == "observed":
        return y.copy()
    ans = np.linalg.solve(np.eye(len(y)) + LEVEL[version] * graph(x), y)
    return clip(y, ans, n) if version == "bounded" else ans


def variants(x, y, n, med):
    e = x[:, 6]
    same = e[:, None] == e[None, :]
    pair = same & (x[:, 5, None] == x[None, :, 5])
    count = same.sum(1)
    mean = same @ y / count
    var = same @ ((y - mean) ** 2) / np.maximum(count - 1, 1)
    # Repeatability benchmark as fixed experimental scale, no test values.
    noise = 0.05**2 / n
    prior_var = np.maximum(var - same @ noise / count, 0)
    shrink = np.minimum(0.9, noise / (noise + prior_var))
    shrink[count <= 2] = 0.0
    bounds = np.zeros_like(y)
    win = y.copy()
    for k in np.unique(e):
        part = e == k
        center = np.median(y[part])
        half = 2.5 * max(0.025, 1.4826 * np.median(abs(y[part] - center)))
        bounds[part] = half
        if part.sum() >= 4:
            win[part] = np.clip(y[part], center - half, center + half)
    w = links(x)
    np.fill_diagonal(w, 0)
    tot = w.sum(1)
    ref = np.divide(w @ y, tot, out=y.copy(), where=tot > 0)
    err = y - ref
    rr = np.sign(err) * np.maximum(abs(err) - 0.10, 0)
    rr[count < 4] = 0.0
    rel = 1 / (1 + (err / 0.12) ** 2)
    rel[count < 4] = 1.0
    raw = {
        "observed": y,
        "median": med,
        "winsor": win,
        "residual": clip(y, y - 0.5 * rr, n),
        "bayes": y + shrink * (mean - y),
        "matched": (y + pair @ y / pair.sum(1)) / 2,
        "mean_e50": (y + mean) / 2,
        "weighted": y,
    }
    lap = graph(x)
    for k in ["graph1", "graph3", "graph9"]:
        raw[k] = np.linalg.solve(np.eye(len(y)) + LEVEL[k] * lap, y)
    raw["bounded"] = clip(y, raw["graph3"], n)
    return {k: raw[k] for k in MAIN_POLICIES}, rel
