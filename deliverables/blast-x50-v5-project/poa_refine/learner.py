"""POA-XGB with a bounded partial recovery of the within-batch deviation."""

import argparse
import os
from dataclasses import dataclass
from time import monotonic

import numpy as np
import pandas as pd

from poa_typical.base import (
    SEED,
    csv,
    data,
    digest,
    group,
    transform,
    typical,
    write,
)
from poa_typical.pelican import BUDGET, INITIAL, SPACE, search
from poa_typical.point import fit_point, matrix, run

from .base import MODELS, OUT, arrays, inner_sets, select, tasks
from .bounded import LIMITS, parts, response

POINT = OUT / "point"


@dataclass
class Design:
    label: np.ndarray
    offset: np.ndarray
    factor: np.ndarray | float = 1.0

    ops: tuple = ()

    def restore(self, p):
        val = np.maximum(0.0, self.offset + self.factor * p)
        if self.ops:
            from .final_model import project

            return project(val, self.ops)
        return val


def e_prior(x, h, q):
    same = q[:, None, 6] == x[None, :, 6]
    share = same.sum(1)
    w = np.divide(
        same,
        share[:, None],
        out=np.full(same.shape, 1 / len(x)),
        where=share[:, None] > 0,
    )

    def physics(a):
        return -0.04 * np.log(a[:, 4]) + 0.10 * np.log(a[:, 5])

    return (w @ h) * np.exp(np.clip(physics(q) - w @ physics(x), -0.25, 0.25))


def design(kind, arr, q):
    x, _y, _n, _a, h = arr
    if kind == "lightmat":
        offset, w = parts("capmat", arr, q)
        return Design(response(arr), offset, w)
    if kind in LIMITS:
        from .batch import operators

        offset, w = parts(kind, arr, q)
        ops = () if kind == "capped" else tuple(operators(q))
        return Design(response(arr), offset, w, ops)
    if kind == "mild":
        return Design(h, np.zeros(len(q)))
    if kind == "eprior":
        return Design(h - e_prior(x, h, x), e_prior(x, h, q))
    from .final_model import assemble

    return assemble(kind, arr, q)


def block(kind, arr, q):
    d = design(kind, arr, q)
    return d, matrix(transform(arr[0]), d.label), matrix(transform(q))


def estimate(b, p):
    d, train, query = b
    mod = fit_point(train, p)
    tree = mod.predict(query).astype(float)
    return mod, tree, d.restore(tree)


def tune(sets):
    def loss(p):
        n = np.zeros(3)
        sq = np.zeros(3)
        for r, _, _, v, b in sets:
            pred = estimate(b, p)[2]
            sq[r] += np.square(pred - v).sum()
            n[r] += len(v)
        return np.sqrt(sq / n)

    tr = search(loss)
    win = min(tr, key=lambda z: z["objective"])
    return tr, win, {k: win[k] for k in SPACE}


def work(args):
    key, kind, force = args
    dest = POINT / kind / key
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / "best.json"
    if not force and path.is_file():
        return key, kind, 0, "cached"
    start = monotonic()
    t, v = tasks()[key]
    x = data()[2]
    sets = [
        (
            r,
            k,
            b,
            response(arrays(b)) if kind == "lightmat" else typical(b),
            block(kind, arrays(a), x[b]),
        )
        for r, k, a, b in inner_sets(key)
    ]
    tr, win, p = tune(sets)
    frame = pd.DataFrame(tr)
    frame.insert(0, "step", np.arange(1, len(tr) + 1))
    frame["best"] = frame.objective.cummin()
    csv(frame, dest / "trace.csv")
    cross = []
    for r, k, b, truth, B in sets:
        _, tree, pred = estimate(B, p)
        cross.append(
            pd.DataFrame(
                {
                    "repeat": r,
                    "fold": k,
                    "group": b,
                    "reference": truth,
                    "prediction": pred,
                    "tree": tree,
                    "offset": B[0].offset,
                    "factor": B[0].factor,
                }
            )
        )
    df = pd.concat(cross, ignore_index=True)
    score = np.sqrt(
        ((df.reference - df.prediction) ** 2).groupby(df.repeat).mean()
    ).mean()
    assert abs(win["objective"] - score) < 1e-12
    csv(df, dest / "inner.csv.gz")
    tx = arrays(t)
    if kind in ("batch", "capmat", "caplocal"):
        # No mixing between the outer training and held-out query cohorts.
        from .batch import operators
        from .final_model import components, project

        offset, w = components(kind, tx, x) if kind == "batch" else parts(kind, tx, x)
        label = tx[4] if kind == "batch" else response(tx)
        test = (
            Design(label, offset, w),
            matrix(transform(x[t]), label),
            matrix(transform(x)),
        )
        mod, tree, pre = estimate(test, p)
        pred = pre.copy()
        for cohort in [t, v]:
            if len(cohort):
                pred[cohort] = project(pre[cohort], tuple(operators(x[cohort])))
    else:
        test = block(kind, tx, x)
        mod, tree, pred = estimate(test, p)
    csv(
        pd.DataFrame(
            {
                "group": np.arange(len(x)),
                "role": np.where(np.isin(np.arange(len(x)), t), "train", "test"),
                "prediction": pred,
                "tree": tree,
                "offset": test[0].offset,
                "factor": test[0].factor,
            }
        ),
        dest / "pred.csv",
    )
    if key in ["fixed", "full"]:
        stage = MODELS / key
        stage.mkdir(exist_ok=True, parents=True)
        mod.save_model(stage / (kind + ".ubj"))
    spent = monotonic() - start
    write(
        path,
        {
            "task": key,
            "suite": group(key),
            "kind": kind,
            **(
                {"inner_target": "light", "uses_batch": False}
                if kind == "lightmat"
                else {}
            ),
            "seed": SEED,
            "budget": BUDGET,
            "inner_group_ids": t,
            "params": p,
            "code": win["code"],
            "step": tr.index(win) + 1,
            "objective": score,
            "calls": tr[-1]["calls"],
            "trace_sha256": digest(dest / "trace.csv"),
            "seconds": spent,
        },
    )
    return key, kind, round(spent, 1), round(score, 6)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=24)
    cli.add_argument("--suites", nargs="+", default=["fixed", "full", "cv"])
    cli.add_argument("--kinds", nargs="+", default=["mild", "eprior"])
    cli.add_argument("--redo", action="store_true")
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int, default=None)
    o = cli.parse_args()
    space = POINT / f".space-{os.getpid()}.json"
    write(
        space,
        {
            "grid": SPACE,
            "seed": SEED,
            "budget": BUDGET,
            "initial": INITIAL,
            "population": 12,
        },
    )
    space.replace(POINT / "space.json")
    run(
        [
            (key, kind, o.redo)
            for key in select(o.suites)[o.start : o.stop]
            for kind in o.kinds
        ],
        work,
        o.workers,
    )


if __name__ == "__main__":
    main()
