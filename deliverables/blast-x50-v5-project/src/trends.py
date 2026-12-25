"""Compare local-linear and local-constant estimators on development data."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import RES, arrays, report_cv, write_json
from local import anchors
from pso import make_pairs
from research import collect, output, scenarios


def similarity(tx, qx, q):
    x = np.r_[tx, qx]
    a = make_pairs(x, np.arange(len(tx)), len(tx) + np.arange(len(qx)))
    g = 10 ** (-3.4 + 6.0 * q[:10])
    d = a @ np.r_[g * (1 - q[10]), g * q[10], 10 ** (-3 + 6 * q[11])]
    return -(0.25 + 3.75 * q[12]) * np.log1p(d) - 10 ** (-4 + 4 * q[13]) * d


def trend_features(x, design):
    s, h, b, t, p, u, _e = x.T
    f = {
        "xp": [u, p],
        "basic": [s, h, b, t, p, u],
        "ph": [h * p],
        "phs": [h * p * s],
        "phb": [h * p * b**3],
        "scale": [h * p * s * b**3],
        "cross": [s, h, b, t, p, u, h * p, t * b],
        "geo": [s, h, b, t],
        "h": [h],
        "p": [p],
        "u": [u],
        "t": [t * b],
        "extended": [h * p * s * b**3, h * p, u, b * t],
        "mix": [h * p * s, u],
        "interaction": [h * p, p],
        "phu": [h * p, u],
    }[design]
    return np.column_stack(f)


def trend_predict(tx, ty, n, qx, q, design, alpha, transform, weights=None):
    if weights is None:
        l = similarity(tx, qx, q) + np.log(n) * q[14]
        weights = np.exp(l - l.max(1, keepdims=True))
        weights /= weights.sum(1, keepdims=True)
    if transform == "raw":
        vals = ty
    else:
        vals = np.log(ty)
    x = trend_features(tx, design)
    z = trend_features(qx, design)
    if transform == "log":
        x = np.log(x)
        z = np.log(z)
    sd = np.maximum(x.std(0), 1e-6)
    x = x / sd
    z = z / sd
    mx = weights @ x
    my = weights @ vals
    xx = x[None, :, :] - mx[:, None, :]
    b = xx.transpose(0, 2, 1) * weights[:, None, :]
    cov = b @ xx
    c = b @ vals
    coeff = np.linalg.solve(cov + alpha * np.eye(x.shape[1]), c[..., None])[..., 0]
    cor = np.sum(coeff * (z - mx), axis=1)
    if transform == "raw":
        return np.maximum(my + np.clip(cor, -0.15, 0.15), 0.005)
    return np.exp(my + np.clip(cor, -0.47, 0.47))


def job(args):
    key, d, z = args
    dest = output("pilot", key, "trends")
    dest.mkdir(exist_ok=True, parents=True)
    x, y = arrays(d)
    test = arrays(z)[0]
    n = d.n.to_numpy()
    q = anchors("focus")[0]
    l = similarity(x, test, q) + np.log(n) * q[14]
    w = np.exp(l - l.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    results = {}
    for design in [
        "basic",
        "xp",
        "ph",
        "phs",
        "phb",
        "scale",
        "cross",
        "geo",
        "h",
        "p",
        "u",
        "t",
        "extended",
        "mix",
        "interaction",
        "phu",
    ]:
        for alpha in [0.02, 0.10, 0.5, 2.0]:
            for form in ["log", "raw", "semilog"]:
                results[f"{design}_{alpha}_{form}"] = trend_predict(
                    x, y, n, test, q, design, alpha, form, w
                )
    write_json(dest / "test.json", {"group": z.group.to_numpy(), "pred": results})


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as pool:
        list(pool.map(job, scenarios("pilot")))
    d, ps = collect("pilot", ["trends"])
    print(
        report_cv(RES / "pilot" / "trends", arrays(d)[1], ps)
        .head(18)
        .to_string(index=False)
    )
