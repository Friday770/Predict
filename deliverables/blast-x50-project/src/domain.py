"""Small log-linear ensemble for moduli unsupported by local training data."""

import numpy as np

from .smooth import transition

PRIORS = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, -0.1, 0.2, 0],
        [0, 0, 0, 0, -0.5, 0.3, 0.25],
        [1 / 6, 1 / 6, 0.5, 0, -0.8 + 1 / 6, 0, 0],
        [0, 0, 0, 0, -0.8, 0.2, 0.5],
    ]
)
RIDGES = np.array([0.25, 1.0, 4.0, 16.0, 64.0, 256.0, np.inf])


def power_model(query, params):
    """Evaluate the selected global power laws, in metres, on the original inputs."""
    coef = np.asarray(params["coef"], float)
    limited = np.asarray(params["limited"], bool)
    pred = np.exp(np.log(query) @ coef[:, 1:].T + coef[None, :, 0])
    pred[:, limited] = np.minimum(pred[:, limited], query[:, 5, None])
    return pred.mean(1)


def switch(levels, query, params, known, smooth=False):
    mask = np.isin(query[:, 6], levels)
    p = np.empty(len(mask))
    if mask.any():
        p[mask] = known(query[mask])
    if not mask.all():
        p[~mask] = power_model(query[~mask], params)
    if smooth:
        p = transition(levels, query, p, known)
    return p
