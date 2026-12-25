"""Rock calibration head. Prediction uses only the training support and XGBoost."""

from .rock import base_local, support


def decode(z):
    return 3 * 4 ** z[..., 0], 1 - abs(z[..., 1]), (1 + z[..., 2]) / 3


def apply_params(g, local, count, mean, hps, z):
    alpha, beta, gamma = [a[..., None] for a in decode(z)]
    w = count / (count + alpha)
    baseline = local + gamma * (g - local)
    return baseline + w * (mean + beta * (hps - mean) - baseline)


def prediction(model, x, tree, z):
    core = base_local(model, x)
    y, eff = support(model, x)
    return apply_params(tree, core, eff, y[:, 0], y[:, 2], z).mean(0)
