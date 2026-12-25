"""Data-processing, weak prior and structural sensitivity on development folds."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from common import RES, arrays, report_cv, write_json
from research import collect, output, scenarios
from weighted import CENTER, predict, training


def task(job):
    key, d, z = job
    out = {}
    x, y = arrays(d)
    n = d.n.to_numpy()
    xz = arrays(z)[0]
    params = json.loads(
        (output("pilot", key, "dimensions") / "selected.json").read_text()
    )["stability_0.003"]["params"]
    base = np.asarray(params, float)

    def run(name, a=base, tx=x, ty=y, tn=n):
        out[name] = predict(training(tx, ty, tn, a), xz)

    run("fitted")
    run("fixed", CENTER)
    for r in [0.0, 0.5, 1.0]:
        p = base.copy()
        p[7] = r
        run("mean_" + str(r), a=p)
        run("median_" + str(r), a=p, ty=d["median"].to_numpy())
    p = base.copy()
    p[9] = 0
    run("no_trend", a=p)
    p = base.copy()
    p[4] = 0
    run("no_geometry", a=p)
    p = base.copy()
    p[0] = 1.0e4
    run("no_xb_distance", a=p)
    p = base.copy()
    p[1] = 1.0e4
    run("no_pf_distance", a=p)
    run("unit_mass_if_same", tn=np.where(d.spread.to_numpy() > 0, n, 1))
    raw_ys = np.concatenate([np.fromstring(s, sep="|") for s in d.observations])
    run("all_rows", tx=np.repeat(x, n, axis=0), ty=raw_ys, tn=np.ones(len(raw_ys)))
    for i in [0.005, 0.01, 0.02]:
        a = np.random.default_rng(208).uniform(-i, i, (4, *x.shape))
        a[:, :, 6] = 0.0
        run(
            "perturb_" + str(i),
            tx=np.concatenate([x, (x * (1 + a)).reshape(-1, 7)]),
            ty=np.tile(y, 5),
            tn=np.tile(n, 5),
        )
    for p, u in product([0.0, -0.1, -0.2, -0.4], [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]):
        prior = x[:, 4] ** p * x[:, 5] ** u
        tgt = xz[:, 4] ** p * xz[:, 5] ** u
        out[f"prior_{p}_{u}"] = predict(training(x, y / prior, n, base), xz) * tgt
    dest = output("pilot", key, "sensitivity")
    dest.mkdir(exist_ok=True, parents=True)
    write_json(dest / "test.json", {"group": z.group.to_numpy(), "pred": out})


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(task, scenarios("pilot")))
    d, ps = collect("pilot", ["sensitivity"])
    tab = report_cv(RES / "pilot" / "sensitivity", arrays(d)[1], ps)
    print(tab.to_string(index=False))
