"""Frozen point-prediction recipe. No model choice is made on evaluation cases."""

import hashlib
from pathlib import Path

import numpy as np

from common import arrays
from prepare import DATA, FIELDS, HASH, RAW
from swarm import train_swarm
from weighted import CENTER, NAMES, predict, training

SPLIT_HASH = "6d95487341da7879f6c2355e8f0ee44dc521186475951186279a9c1c1b373de6"
PRIOR = (-0.1, 0.2)
PARAMETERS = {
    "axes": (7,),
    "prior": PRIOR,
    "penalty": 0.003,
    "steps": 24,
    "size": 24,
    "n_swarm": 16,
    "reps": 5,
    "seed": 16453,
    "cvseed": 7103,
    "method": "regularized",
}


def verify_inputs():
    assert hashlib.sha256(RAW.read_bytes()).hexdigest() == HASH
    assert hashlib.sha256((DATA / "splits.csv").read_bytes()).hexdigest() == SPLIT_HASH


def learn(d, device="cuda"):
    """Return the fitted training support, inner predictions and convergence log."""
    assert d.group.is_unique
    x, y = arrays(d)
    q, inner, hist = train_swarm(d, device=device, **PARAMETERS)
    assert np.all(np.diff(hist, axis=0) <= 1.0e-8)
    assert np.all(q[:, 7] >= 0) and np.all(q[:, 7] <= 1)
    m = training(x, y, d.n.to_numpy(), q, PRIOR)
    m.update(fields=np.array(FIELDS), groups=d.group.to_numpy(), names=np.array(NAMES))
    return m, inner, hist


def save_checked(path, model):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, **model)
    with np.load(path, allow_pickle=False) as pack:
        assert list(pack["fields"]) == FIELDS
        np.testing.assert_array_equal(
            predict(pack, model["x"]), predict(model, model["x"])
        )


def fixed(d, v, prior=PRIOR):
    x, y = arrays(d)
    return predict(training(x, y, d.n.to_numpy(), CENTER, prior), v)
