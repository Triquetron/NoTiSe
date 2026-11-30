import numpy as np

def prediction_gain_db(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # 10 * log10(signal variance / mean squared prediction error)
    signal_var = np.var(y_true)
    mse = np.mean((y_true - y_pred) ** 2)
    return float(10 * np.log10(signal_var / mse))
