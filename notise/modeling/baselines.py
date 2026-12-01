import numpy as np

from notise.metrics import prediction_gain_db

def lagged(x: np.ndarray, order: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(x) - order - horizon + 1
    X = np.stack([x[i : i + n] for i in range(order)], axis=1)
    y = x[order - 1 + horizon : order - 1 + horizon + n]
    return X, y

def fit_linear(x: np.ndarray, order: int, horizon: int) -> np.ndarray:
    X, y = lagged(x, order, horizon)
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return w

def linear_gain_db(x: np.ndarray, order: int, horizon: int) -> float:
    half = len(x) // 2
    w = fit_linear(x[:half], order, horizon)
    X, y = lagged(x[half:], order, horizon)
    return prediction_gain_db(y, X @ w)
