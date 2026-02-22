from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from src.data.load_data import load_concatenated_data
from src.data.preprocess import inverse_transform_target, prepare_timeseries_frame, transform_values
from src.data.split import time_split
from src.data.windows import make_windows
from src.models.metrics import mae, rmse
from src.utils.config import load_merged_config
from src.utils.logging import get_logger
from src.utils.paths import ensure_run_dirs, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained LSTM model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved .keras model.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run id override.")
    return parser.parse_args()


def _build_eval_windows(
    scaled_values,
    train_size: int,
    lookback: int,
    horizon: int,
    target_idx: int,
):
    start_idx = train_size - lookback
    if start_idx < 0:
        raise ValueError("train_size must be >= lookback for test window generation.")
    eval_slice = scaled_values[start_idx:]
    X_eval, y_eval = make_windows(eval_slice, lookback=lookback, horizon=horizon, target_col_idx=target_idx)
    return X_eval, y_eval


def main() -> None:
    import tensorflow as tf

    args = parse_args()
    cfg = load_merged_config(args.config)

    logger = get_logger("evaluate")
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

    _, _, train_size = time_split(df, train_ratio=float(train_cfg["train_ratio"]))
    scaled_values = transform_values(df.values, scaler_bundle)

    lookback = int(train_cfg["lookback"])
    horizon = int(train_cfg["horizon"])
    target_idx = int(scaler_bundle["target_idx"])
    X_eval, y_eval = _build_eval_windows(
        scaled_values=scaled_values,
        train_size=train_size,
        lookback=lookback,
        horizon=horizon,
        target_idx=target_idx,
    )
    if len(X_eval) == 0:
        raise ValueError("No evaluation windows generated. Check lookback/horizon/train_ratio.")

    model = tf.keras.models.load_model(checkpoint)
    y_pred_scaled = model.predict(X_eval, verbose=0)

    y_pred = inverse_transform_target(y_pred_scaled, scaler_bundle)
    y_true = inverse_transform_target(y_eval, scaler_bundle)

    mae_value = mae(y_true, y_pred)
    rmse_value = rmse(y_true, y_pred)

    eval_payload = {
        "run_id": run_id,
        "checkpoint": str(checkpoint),
        "mae": mae_value,
        "rmse": rmse_value,
        "num_samples": int(len(y_true)),
    }
    eval_path = run_dirs["metrics"] / "eval.json"
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    dates = df.index[train_size : train_size + len(y_true)]
    out_df = pd.DataFrame(index=dates)
    if horizon == 1:
        out_df["prediction"] = y_pred[:, 0]
        out_df["actual"] = y_true[:, 0]
    else:
        for step in range(horizon):
            out_df[f"prediction_t+{step + 1}"] = y_pred[:, step]
            out_df[f"actual_t+{step + 1}"] = y_true[:, step]

    preds_path = run_dirs["predictions"] / "preds_vs_actuals.csv"
    out_df.to_csv(preds_path, index_label="date")

    fig, ax = plt.subplots(figsize=(16, 6))
    if horizon == 1:
        ax.plot(out_df.index, out_df["prediction"], label="Predictions")
        ax.plot(out_df.index, out_df["actual"], label="Actuals")
    else:
        ax.plot(out_df.index, out_df["prediction_t+1"], label="Predictions (t+1)")
        ax.plot(out_df.index, out_df["actual_t+1"], label="Actuals (t+1)")
    ax.set_title("Predictions vs Actuals")
    ax.set_xlabel("Date")
    ax.set_ylabel(data_cfg["target_col"])
    ax.legend()
    fig.tight_layout()

    plot_path = run_dirs["plots"] / "pred_vs_actual.png"
    fig.savefig(plot_path, dpi=int(outputs_cfg.get("plot_dpi", 120)))
    plt.close(fig)

    logger.info("Evaluation MAE: %.4f", mae_value)
    logger.info("Evaluation RMSE: %.4f", rmse_value)
    logger.info("Saved eval metrics: %s", eval_path)
    logger.info("Saved predictions CSV: %s", preds_path)
    logger.info("Saved plot: %s", plot_path)


if __name__ == "__main__":
    main()
