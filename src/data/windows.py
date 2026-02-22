from __future__ import annotations

import numpy as np


def make_windows(
    data_array: np.ndarray,
    lookback: int,
    horizon: int = 1,
    target_col_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if data_array.ndim != 2:
        raise ValueError("data_array must be 2D with shape (timesteps, n_features).")
    if lookback <= 0:
        raise ValueError("lookback must be > 0.")
    if horizon <= 0:
        raise ValueError("horizon must be > 0.")
    if target_col_idx < 0 or target_col_idx >= data_array.shape[1]:
        raise ValueError("target_col_idx out of range.")

    n_timesteps, n_features = data_array.shape
    max_end = n_timesteps - horizon + 1
    if max_end <= lookback:
        X_empty = np.empty((0, lookback, n_features), dtype=float)
        y_empty = np.empty((0, horizon), dtype=float)
        return X_empty, y_empty

    X, y = [], []
    for end in range(lookback, max_end):
        start = end - lookback
        X.append(data_array[start:end, :])
        y.append(data_array[end : end + horizon, target_col_idx])

    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)

