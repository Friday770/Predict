"""Family priors for the calibration sensitivity experiment."""

import numpy as np

from .adapt import KEYS, configs

# fixed, rounded coefficients used for sensitivity analysis
MONO = [
    0,
    0,
    0.10,
    0.15,
    1,
    1,
    0,
    0.5,
    0.9,
    0.02,
    0.25,
    -0.4,
    0.1,
    0,
    0.5,
    1,
    0.25,
    0,
    0.05,
    0.4,
    0.50,
    4,
    1,
]
FLEX = [
    400,
    5,
    0.2,
    0.1,
    0.2,
    0.1,
    1.5,
    0.5,
    1,
    0.075,
    0.275,
    -0.4,
    -0.1,
    0.1,
    0.75,
    1.2,
    0,
    1.2,
    0.001,
    0.6,
    0.4,
    3,
    1,
]
SIMPLE = [
    400,
    5,
    0.5,
    0.1,
    0.1,
    0.1,
    1.5,
    0.5,
    1.0,
    0.05,
    0.25,
    0,
    0,
    0,
    0.75,
    1,
    0,
    1,
    0.001,
    0.6,
    0.3,
    3,
    1,
]
DIRECTIONS = ["mono", "flex", "simple"]
FIELDS = KEYS


def rounded(name):
    return np.array({"mono": MONO, "flex": FLEX, "simple": SIMPLE}[name], float)


def grid(mode, order=13, seed=654210):
    broad = {"mono": "mono", "flex": "free", "simple": "radius"}[mode]
    pars = configs(order, broad, seed)
    centre = rounded(mode)
    # Half wide, half close to a simple trend. Only use fold-specific labels.
    take = np.arange(len(pars)) % 2 == 1
    for j, key in enumerate(KEYS):
        if key in ["xb", "pf", "s", "h", "b", "t", "ridge"]:
            pars[take, j] = np.sqrt(pars[take, j] * centre[j])
        elif key == "label":
            opts = [3, 4, 3, 4, 3, 4] if mode == "mono" else [2, 3, 2, 3, 2, 3]
            pars[take, j] = np.take(opts, pars[take, j].astype(int))
        else:
            pars[take, j] = 0.5 * pars[take, j] + 0.5 * centre[j]
    pars[:, 22] = 1.0
    pars[0] = centre
    return pars
