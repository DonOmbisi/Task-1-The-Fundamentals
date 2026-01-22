import numpy as np


def mse_loss(y_pred, y_true):
    """
    Mean Squared Error Loss
    """
    return np.mean((y_pred - y_true) ** 2)


def mse_backward(y_pred, y_true):
    """
    Gradient of MSE loss w.r.t predictions
    """
    n = y_true.shape[0]
    return 2 * (y_pred - y_true) / n
