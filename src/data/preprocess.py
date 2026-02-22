from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def prepare_timeseries_frame(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    feature_cols: list[str],
    missing_value_strategy: str = "ffill_bfill",
) -> pd.DataFrame:
    required_cols = set([date_col, target_col, *feature_cols])
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if target_col not in feature_cols:
        raise ValueError("target_col must be included in feature_cols.")

    frame = df.copy()
    frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    if frame[date_col].isna().any():
        raise ValueError("Found invalid date values during parsing.")

    frame = frame.sort_values(date_col).set_index(date_col)
    frame = frame[feature_cols].astype(float)

    if frame.isna().any().any():
        if missing_value_strategy == "ffill_bfill":
            frame = frame.ffill().bfill()
        else:
            raise ValueError("NaN values found and no valid missing value strategy configured.")

    if frame.isna().any().any():
        raise ValueError("NaN values remain after preprocessing.")

    return frame


def build_scaler(scaler_name: str) -> StandardScaler | MinMaxScaler:
    scaler_name = scaler_name.lower()
    if scaler_name == "standard":
        return StandardScaler()
    if scaler_name == "minmax":
        return MinMaxScaler()
    raise ValueError(f"Unsupported scaler '{scaler_name}'. Use 'standard' or 'minmax'.")


def fit_scaler(
    train_values: np.ndarray,
    feature_cols: list[str],
    target_col: str,
    scaler_name: str = "standard",
) -> dict[str, Any]:
    scaler = build_scaler(scaler_name)
    scaler.fit(train_values)
    target_idx = feature_cols.index(target_col)
    return {
        "scaler": scaler,
        "scaler_name": scaler_name,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "target_idx": target_idx,
    }


def transform_values(values: np.ndarray, scaler_bundle: dict[str, Any]) -> np.ndarray:
    scaler = scaler_bundle["scaler"]
    return scaler.transform(values)


def inverse_transform_target(
    y_scaled: np.ndarray,
    scaler_bundle: dict[str, Any],
) -> np.ndarray:
    if y_scaled.ndim == 1:
        y_scaled = y_scaled.reshape(-1, 1)

    scaler = scaler_bundle["scaler"]
    target_idx = int(scaler_bundle["target_idx"])
    n_features = len(scaler_bundle["feature_cols"])

    # Create placeholder feature arrays to apply inverse transform safely.
    reconstructed = np.zeros((y_scaled.shape[0] * y_scaled.shape[1], n_features), dtype=float)
    reconstructed[:, target_idx] = y_scaled.reshape(-1)
    inversed = scaler.inverse_transform(reconstructed)[:, target_idx]
    return inversed.reshape(y_scaled.shape[0], y_scaled.shape[1])

