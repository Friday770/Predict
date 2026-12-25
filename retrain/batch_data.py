"""Three disjoint design batches. All response processing stays inside one batch."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from retrain.base import DATA, FIELDS, RESULTS, arr, balanced, csv, read, write
from retrain.clean import reduce
from retrain.strata import adjust

DEST = RESULTS / "batch"
DESIGNS = ("random", "spread", "range")
LEVELS = (
    "observed",
    "bounded",
    "graph3",
    "graph9",
    "winsor10",
    "robust3",
    "robust9",
    "slope_lite",
)
TARGETS = ["observed", "bounded", "graph3", "graph9", "winsor10", "robust3", "robust9"]
NROUND = 20
SEED = 252011


@dataclass
class Trial:
    kind: str
    repeat: int
    assignment: np.ndarray
    labels: np.ndarray


def batches(x, kind, r):
    e = x[:, 6]
    group = np.empty(len(x), int)
    if kind == "random":
        for k, (_, v) in enumerate(balanced(e, 3, 240901 + r)):
            group[v] = k
        return group
    if kind not in DESIGNS:
        raise ValueError(kind)
    rng = np.random.default_rng(SEED + r)
    z = x[:, 0] * x[:, 1] * x[:, 4]
    offset = 0
    for level in rng.permutation(np.unique(e)):
        idx = np.flatnonzero(e == level)
        # Tie breaking uses input measurements only.
        ix = idx[np.lexsort((*x[idx, :5].T, z[idx], x[idx, 5]))]
        n = len(ix)
        extra = (offset + np.arange(n % 3)) % 3
        counts = np.full(3, n // 3)
        counts[extra] += 1
        if kind == "spread":
            labels = [rng.permutation(3) for _ in range(n // 3)]
            labels.append(rng.permutation(extra))
            group[ix] = np.concatenate(labels)
        else:
            order = rng.permutation(3)
            group[ix] = np.repeat(order, counts[order])
        offset = (offset + n) % 3
    assert np.ptp(np.bincount(group)) <= 1
    return group


def transform(x, y, n):
    win = y.copy()
    for key in np.unique(x[:, 6]):
        ids = x[:, 6] == key
        m = np.median(y[ids])
        win[ids] = np.clip(y[ids], m - 0.10, m + 0.10)
    pack = {
        "observed": y.copy(),
        "winsor10": win,
        "slope_lite": adjust(x, y, n)["slope_lite"],
    }
    for name in ["bounded", "graph3", "graph9"]:
        pack[name] = reduce(x, y, n, name)
    for name in ["robust3", "robust9"]:
        pack[name] = reduce(x, win, n, "graph" + name[-1])
    return np.column_stack([pack[a] for a in LEVELS])


def trials(x, y, n):
    for kind in DESIGNS:
        for r in range(NROUND):
            ids = batches(x, kind, r)
            ys = np.zeros((len(x), len(LEVELS)))
            for k in range(3):
                a = ids == k
                ys[a] = transform(x[a], y[a], n[a])
            assert np.array_equal(ys[:, 0], y) and (ys > 0).all()
            yield Trial(kind, r, ids, ys)


def case_labels(d, trial, key):
    name = trial.kind
    g = trial.assignment
    tab = d[["group", "members", *FIELDS, "n"]].copy()
    tab["design"] = name
    tab["repeat"] = trial.repeat
    tab["batch"] = np.array(list("ABC"))[g]
    tab["batch_e_count"] = tab.groupby(["batch", "e_gpa"]).group.transform("size")
    tab["target_version"] = key
    tab["x50_observed_mean_m"] = trial.labels[:, 0]
    tab["x50_winsor10_m"] = trial.labels[:, LEVELS.index("winsor10")]
    tab["x50_adjusted_m"] = trial.labels[:, LEVELS.index(key)]
    tab["delta_m"] = tab.x50_adjusted_m - tab.x50_observed_mean_m
    return tab


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    _, d = read()
    x, y, n, _ = arr(d)
    cases = list(trials(x, y, n))
    logs = []
    parts = []
    for trial in cases:
        g = trial.assignment
        part = d[["group", "members", "e_gpa"]].copy()
        part["design"] = trial.kind
        part["repeat"] = trial.repeat
        part["batch"] = np.array(list("ABC"))[g]
        part["batch_e_count"] = part.groupby(["batch", "e_gpa"]).group.transform("size")
        part[list(LEVELS)] = trial.labels
        parts.append(part)
        for j, key in enumerate(LEVELS):
            delta = trial.labels[:, j] - y
            residual = part[key] - part.groupby("e_gpa")[key].transform("mean")
            logs.append(
                {
                    "design": trial.kind,
                    "repeat": trial.repeat,
                    "version": key,
                    "changed": int((abs(delta) > 1e-10).sum()),
                    "mean_abs_adjust_m": abs(delta).mean(),
                    "max_abs_adjust_m": abs(delta).max(),
                    "over_10cm": int((abs(delta) > 0.1 + 1e-10).sum()),
                    "within_e_sd_m": np.sqrt(
                        (residual**2).sum() / (len(d) - d.e_gpa.nunique())
                    ),
                }
            )
            if (
                trial.repeat == 0
                and key in ["robust3", "robust9"]
                and trial.kind in ["random", "spread"]
            ):
                csv(case_labels(d, trial, key), DATA / f"blast_{trial.kind}_{key}.csv")
    csv(pd.concat(parts, ignore_index=True), DEST / "assignments.csv.gz")
    log = pd.DataFrame(logs)
    log["sd_reduction"] = 1 - log.within_e_sd_m / log.within_e_sd_m.iloc[0]
    csv(log, DEST / "dispersion.csv")
    write(
        DEST / "info.json",
        {
            "designs": DESIGNS,
            "rounds_per_design": NROUND,
            "spread_seed": SEED,
            "random_seed": 240901,
            "levels": LEVELS,
            "n_cases": len(cases),
        },
    )
    print(
        log[(log.repeat == 0) & (log.design == "spread")]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
