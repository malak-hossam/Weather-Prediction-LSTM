from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.load_data import load_concatenated_data
from src.data.preprocess import inverse_transform_target, prepare_timeseries_frame, transform_values
from src.data.split import time_split
from src.data.windows import make_windows
from src.utils.config import load_merged_config
from src.utils.logging import get_logger
from src.utils.paths import ensure_run_dirs, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference for weather LSTM model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved .keras model.")
    parser.add_argument(
        "--mode",
        type=str,
        default="test_range",
        choices=["test_range", "rolling"],
        help="Inference mode: test_range (notebook-like) or rolling (future steps).",
    )
    parser.add_argument("--steps", type=int, default=7, help="Number of future steps for rolling mode.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run id override.")
    parser.add_argument("--output-csv", type=str, default=None, help="Optional custom CSV output path.")
    return parser.parse_args()


def _predict_test_range(
    model,
    scaled_values: np.ndarray,
    train_size: int,
    lookback: int,
    horizon: int,
    target_idx: int,
    scaler_bundle: dict,
    full_index: pd.Index,
) -> pd.DataFrame:
    start_idx = train_size - lookback
    if start_idx < 0:
        raise ValueError("train_size must be >= lookback.")
    test_slice = scaled_values[start_idx:]
    X_test, y_test = make_windows(test_slice, lookback=lookback, horizon=horizon, target_col_idx=target_idx)
    if len(X_test) == 0:
        raise ValueError("No test-range windows available for inference.")

    y_pred_scaled = model.predict(X_test, verbose=0)
    y_pred = inverse_transform_target(y_pred_scaled, scaler_bundle)
    y_true = inverse_transform_target(y_test, scaler_bundle)

    dates = full_index[train_size : train_size + len(y_true)]
    out_df = pd.DataFrame(index=dates)
    if horizon == 1:
        out_df["prediction"] = y_pred[:, 0]
        out_df["actual"] = y_true[:, 0]
    else:
        for step in range(horizon):
            out_df[f"prediction_t+{step + 1}"] = y_pred[:, step]
            out_df[f"actual_t+{step + 1}"] = y_true[:, step]
    return out_df


def _predict_rolling(
    model,
    scaled_values: np.ndarray,
    lookback: int,
    target_idx: int,
    steps: int,
    scaler_bundle: dict,
    last_date: pd.Timestamp,
) -> pd.DataFrame:
    if steps <= 0:
        raise ValueError("steps must be > 0.")
    if len(scaled_values) < lookback:
        raise ValueError("Not enough rows for lookback window in rolling mode.")

    window = scaled_values[-lookback:].copy()
    preds_scaled = []

    for _ in range(steps):
        model_input = np.expand_dims(window, axis=0)
        step_pred_scaled = model.predict(model_input, verbose=0)[0, 0]
        preds_scaled.append([step_pred_scaled])

        # Roll forward by replacing only the target with predicted value.
        next_row = window[-1].copy()
        next_row[target_idx] = step_pred_scaled
        window = np.vstack([window[1:], next_row])

    preds = inverse_transform_target(np.asarray(preds_scaled), scaler_bundle).reshape(-1)
    future_dates = [last_date + timedelta(days=i) for i in range(1, steps + 1)]
    return pd.DataFrame({"date": future_dates, "prediction": preds}).set_index("date")


def main() -> None:
    import tensorflow as tf

    args = parse_args()
    cfg = load_merged_config(args.config)
    logger = get_logger("predict")

    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    outputs_cfg = cfg["outputs"]

    checkpoint = resolve_path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    run_id = args.run_id or checkpoint.parent.name
    run_dirs = ensure_run_dirs(outputs_cfg["root_dir"], run_id)

    scaler_path = checkpoint.parent / "scaler.joblib"
    if not scaler_path.exists():
        raise FileNotFoundError(f"Expected scaler next to checkpoint: {scaler_path}")
    scaler_bundle = joblib.load(scaler_path)
    target_idx = int(scaler_bundle["target_idx"])

    df_raw = load_concatenated_data(
        raw_dir=data_cfg["raw_dir"],
        train_file=data_cfg["train_file"],
        test_file=data_cfg["test_file"],
    )
    df = prepare_timeseries_frame(
        df=df_raw,
        date_col=data_cfg["date_col"],
        target_col=data_cfg["target_col"],
        feature_cols=scaler_bundle["feature_cols"],
        missing_value_strategy=data_cfg.get("missing_value_strategy", "ffill_bfill"),
    )
    scaled_values = transform_values(df.values, scaler_bundle)
    _, _, train_size = time_split(df, train_ratio=float(train_cfg["train_ratio"]))

    model = tf.keras.models.load_model(checkpoint)
    lookback = int(train_cfg["lookback"])
    horizon = int(train_cfg["horizon"])

    if args.mode == "test_range":
        pred_df = _predict_test_range(
            model=model,
            scaled_values=scaled_values,
            train_size=train_size,
            lookback=lookback,
            horizon=horizon,
            target_idx=target_idx,
            scaler_bundle=scaler_bundle,
            full_index=df.index,
        )
        default_csv = run_dirs["predictions"] / "preds_vs_actuals_infer.csv"
        plot_path = run_dirs["plots"] / "pred_vs_actual_infer.png"

        fig, ax = plt.subplots(figsize=(16, 6))
        if horizon == 1:
            ax.plot(pred_df.index, pred_df["prediction"], label="Predictions")
            ax.plot(pred_df.index, pred_df["actual"], label="Actuals")
        else:
            ax.plot(pred_df.index, pred_df["prediction_t+1"], label="Predictions (t+1)")
            ax.plot(pred_df.index, pred_df["actual_t+1"], label="Actuals (t+1)")
        ax.set_title("Predictions vs Actuals")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path, dpi=int(outputs_cfg.get("plot_dpi", 120)))
        plt.close(fig)
        logger.info("Saved plot: %s", plot_path)
    else:
        pred_df = _predict_rolling(
            model=model,
            scaled_values=scaled_values,
            lookback=lookback,
            target_idx=target_idx,
            steps=int(args.steps),
            scaler_bundle=scaler_bundle,
            last_date=pd.Timestamp(df.index[-1]),
        )
        default_csv = run_dirs["predictions"] / f"rolling_{args.steps}_steps.csv"

    output_csv = resolve_path(args.output_csv) if args.output_csv else default_csv
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(output_csv, index_label="date")
    logger.info("Saved predictions CSV: %s", output_csv)


if __name__ == "__main__":
    main()
