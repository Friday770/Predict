"""Evaluation of one frozen recipe. Never choose a new seed or estimator by test performance."""

import argparse
from time import monotonic

import numpy as np
import pandas as pd
import torch
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import KFold

from bench import base
from common import RES, arrays, features, load, scores, write_json
from fit import device_setup
from prepare import DATA, FIELDS
from recipe import fixed, learn, verify_inputs
from weighted import CENTER, predict, training

EVAL = RES / "evaluation"


def near_graph(d):
    x = arrays(d)[0]
    gap = np.max(np.abs(np.log(x[:, None, :] / x[None, :, :])), axis=-1)
    adj = gap <= np.log(1.05) + 1e-12
    count, comp = connected_components(adj, directed=False)
    assert count == 84 and np.triu(adj, 1).sum() == 14
    i, j = np.where(np.triu(adj, 1))
    y = d.x50_m.to_numpy()
    pd.DataFrame(
        {
            "a_group": i,
            "a_id": d.members.to_numpy()[i],
            "b_group": j,
            "b_id": d.members.to_numpy()[j],
            "max_relative_input_gap": np.expm1(gap[i, j]),
            "delta_x50_m": np.abs(y[i] - y[j]),
            "component": comp[i],
        }
    ).to_csv(DATA / "near_pairs.csv", index=False)
    return comp


def splits(d, name):
    n = len(d)
    ids = np.arange(n)
    src = d.source.to_numpy()
    if name == "nested":
        for r in range(5):
            f = d["outer_" + str(r)].to_numpy()
            for k in range(5):
                yield r, k, ids[f != k], ids[f == k]
    elif name == "near":
        comp = near_graph(d)
        for r in range(5):
            for k, (a, b) in enumerate(
                KFold(n_splits=5, shuffle=True, random_state=42101 + r).split(
                    np.unique(comp)
                )
            ):
                t = ids[np.isin(comp, a)]
                v = ids[np.isin(comp, b)]
                assert not set(comp[t]).intersection(comp[v])
                yield r, k, t, v
    elif name == "prefix":
        for c in sorted(d.source.unique()):
            yield 0, c, ids[src != c], ids[src == c]
    elif name == "loo":
        for i in ids:
            yield 0, i, ids[ids != i], np.array([i])
    elif name == "resampling":
        for seed in range(91000, 91200):
            rng = np.random.default_rng(seed)
            take = []
            for cluster in sorted(d.cluster.unique()):
                idx = ids[d.cluster.to_numpy() == cluster]
                n_val = int((d.split.to_numpy()[idx] == "test").sum())
                take.extend(rng.choice(idx, n_val, replace=False))
            v = np.sort(take)
            t = np.setdiff1d(ids, v)
            assert len(v) == 20 and len(t) == 78
            yield seed, 0, t, v
    else:
        raise ValueError(name)


def generate(name, device):
    d = load(False)
    dest = EVAL / name
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    annotations = []
    segments = []
    st = monotonic()
    for i, (r, k, t, v) in enumerate(splits(d, name)):
        assert len(t) + len(v) == len(d) and set(t).isdisjoint(v)
        a = d.iloc[t]
        b = d.iloc[v]
        x, y = arrays(a)
        xv = b[FIELDS].to_numpy(float)
        model, _inner, trace = learn(a, device)
        h = predict(model, xv)
        ref = base("paper").fit(features(x, "phys"), y)
        other = ref.predict(features(xv, "phys"))
        tab = b[["group", "members", "source", "n", "cluster", "x50_m"]].copy()
        tab["repeat"] = r
        tab["fold"] = k
        tab["new_e"] = ~np.isin(xv[:, 6], x[:, 6])
        tab["predicted_m"] = h
        tab["paper_m"] = other
        tab["error_m"] = h - tab.x50_m
        tab["absolute_error_m"] = tab.error_m.abs()
        if name == "nested":
            tab["fixed_m"] = fixed(a, xv)
            tab["no_prior_m"] = fixed(a, xv, (0.0, 0.0))
            tab["no_trend_m"] = predict(
                {
                    **model,
                    "q": np.column_stack(
                        [model["q"][:, :9], np.zeros(len(model["q"]))]
                    ),
                },
                xv,
            )
            for freq in [0.0, 1.0]:
                params = CENTER.copy()
                params[7] = freq
                tab["freq" + str(int(freq)) + "_m"] = predict(
                    training(x, y, a.n.to_numpy(), params, model["prior"]), xv
                )
            tab["median_m"] = predict({**model, "y": a["median"].to_numpy()}, xv)
        rows.append(tab)
        ann = {
            "repeat": r,
            "fold": k,
            "n_train": len(a),
            "n_eval": len(b),
            "rho": float(model["q"][:, 7].mean()),
            "inner_objective": float(trace[-1].mean()),
            "test_groups": "|".join(map(str, b.group.to_list())),
            "train_groups": "|".join(map(str, a.group.to_list())),
        }
        if len(b) > 1:
            ann.update(scores(tab.x50_m.to_numpy(), h))
            ann.update(
                {
                    "paper_" + key: value
                    for key, value in scores(tab.x50_m.to_numpy(), other).items()
                }
            )
        annotations.append(ann)
        segments.append(trace.mean(1))
        if (i + 1) % 25 == 0:
            print(name, i + 1, "elapsed", round(monotonic() - st, 1), "s")
    frame = pd.concat(rows, ignore_index=True).sort_values(["repeat", "group"])
    assert not frame.duplicated(["repeat", "group"]).any()
    frame.to_csv(dest / "predictions.csv", index=False, float_format="%.14g")
    pd.DataFrame(annotations).to_csv(dest / "folds.csv", index=False)
    np.save(dest / "convergence.npy", np.stack(segments))
    summary = {}
    if name != "resampling":
        for _, a in frame.groupby("repeat"):
            assert np.array_equal(a.group, d.group)
        for col in [
            v
            for v in frame
            if v.endswith("_m") and v not in ["x50_m", "error_m", "absolute_error_m"]
        ]:
            summary[col] = scores(frame.x50_m.to_numpy(), frame[col].to_numpy())
    else:
        folds = pd.DataFrame(annotations)
        for m in ["", "paper_"]:
            for metric in ["rmse", "mae", "r2"]:
                q = folds[m + metric]
                summary[m + metric] = {
                    "mean": q.mean(),
                    "sd": q.std(),
                    "p10": q.quantile(0.1),
                    "median": q.median(),
                    "p90": q.quantile(0.9),
                }
    write_json(dest / "metrics.json", summary)
    print(name, summary, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suites", nargs="+", default=["nested", "prefix", "near", "loo", "resampling"]
    )
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    verify_inputs()
    device = device_setup(args.cpu)
    for s in args.suites:
        generate(s, device)
    if device == "cuda":
        print("peak MiB", torch.cuda.max_memory_allocated() // 2**20)
