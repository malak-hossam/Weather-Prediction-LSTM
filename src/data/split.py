from __future__ import annotations

from typing import TypeVar

import numpy as np

T = TypeVar("T")


def time_split(data: T, train_ratio: float = 0.75) -> tuple[T, T, int]:
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be between 0 and 1.")

    total_len = len(data)  # type: ignore[arg-type]
    if total_len < 2:
        raise ValueError("Data must contain at least 2 rows.")

    train_size = int(total_len * train_ratio)
    if train_size <= 0 or train_size >= total_len:
        raise ValueError("train_ratio produced an invalid split.")

    return data[:train_size], data[train_size:], train_size  # type: ignore[index]


def train_val_split_windows(
    X: np.ndarray,
    y: np.ndarray,
    val_ratio: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio must be between 0 and 1.")
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of samples.")
    if len(X) < 10:
        raise ValueError("Need at least 10 window samples to create train/validation split.")

    val_size = max(1, int(len(X) * val_ratio))
    if val_size >= len(X):
        raise ValueError("Validation size is too large for available samples.")

    split_idx = len(X) - val_size
    return X[:split_idx], X[split_idx:], y[:split_idx], y[split_idx:]

