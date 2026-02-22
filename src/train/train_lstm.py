from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from src.data.load_data import load_concatenated_data
from src.data.preprocess import fit_scaler, prepare_timeseries_frame, transform_values
from src.data.split import time_split, train_val_split_windows
from src.data.windows import make_windows
from src.models.lstm_model import build_lstm_model
from src.utils.config import load_merged_config, save_yaml
from src.utils.logging import get_logger
from src.utils.paths import ensure_run_dirs, make_run_id, resolve_path
from src.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LSTM model for weather forecasting.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run id override.")
    return parser.parse_args()


def main() -> None:
    import tensorflow as tf

    args = parse_args()
    cfg = load_merged_config(args.config)

    logger = get_logger("train_lstm")

    runtime_cfg = cfg["runtime"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    outputs_cfg = cfg["outputs"]
    experiment_name = cfg["experiment"]["name"]

    seed_everything(seed=int(runtime_cfg["seed"]), deterministic=bool(runtime_cfg["deterministic"]))

    run_id = args.run_id or make_run_id(experiment_name)
    run_dirs = ensure_run_dirs(outputs_cfg["root_dir"], run_id)
    logger.info("Run ID: %s", run_id)

    df_raw = load_concatenated_data(
        raw_dir=data_cfg["raw_dir"],
        train_file=data_cfg["train_file"],
        test_file=data_cfg["test_file"],
    )
    df = prepare_timeseries_frame(
        df=df_raw,
        date_col=data_cfg["date_col"],
        target_col=data_cfg["target_col"],
        feature_cols=data_cfg["feature_cols"],
        missing_value_strategy=data_cfg.get("missing_value_strategy", "ffill_bfill"),
    )

    train_df, _, train_size = time_split(df, train_ratio=float(train_cfg["train_ratio"]))
    logger.info("Loaded %d rows. Train rows: %d", len(df), train_size)

    scaler_bundle = fit_scaler(
        train_values=train_df.values,
        feature_cols=data_cfg["feature_cols"],
        target_col=data_cfg["target_col"],
        scaler_name=data_cfg["scaler"],
    )
    scaled_all_values = transform_values(df.values, scaler_bundle)

    lookback = int(train_cfg["lookback"])
    horizon = int(train_cfg["horizon"])
    target_idx = int(scaler_bundle["target_idx"])

    scaled_train_values = scaled_all_values[:train_size]
    X_train_all, y_train_all = make_windows(
        scaled_train_values, lookback=lookback, horizon=horizon, target_col_idx=target_idx
    )
    if len(X_train_all) == 0:
        raise ValueError("No training windows were generated. Check lookback/horizon and dataset size.")

    X_train, X_val, y_train, y_val = train_val_split_windows(
        X_train_all, y_train_all, val_ratio=float(train_cfg["val_ratio"])
    )
    logger.info("Train windows: %d, Validation windows: %d", len(X_train), len(X_val))

    model = build_lstm_model(
        lookback=lookback,
        n_features=X_train.shape[-1],
        output_dim=horizon,
        dropout=float(train_cfg["dropout"]),
        learning_rate=float(train_cfg["learning_rate"]),
    )

    model_path = run_dirs["models"] / "best.keras"
    callbacks: list = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=int(train_cfg["early_stopping_patience"]),
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    reduce_lr_cfg = train_cfg.get("reduce_lr", {})
    if bool(reduce_lr_cfg.get("enabled", False)):
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                mode="min",
                factor=float(reduce_lr_cfg.get("factor", 0.5)),
                patience=int(reduce_lr_cfg.get("patience", 3)),
                min_lr=float(reduce_lr_cfg.get("min_lr", 1e-6)),
                verbose=1,
            )
        )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=int(train_cfg["epochs"]),
        batch_size=int(train_cfg["batch_size"]),
        verbose=int(runtime_cfg.get("verbose", 1)),
        callbacks=callbacks,
        shuffle=False,
    )

    scaler_path = run_dirs["models"] / "scaler.joblib"
    joblib.dump(scaler_bundle, scaler_path)

    history_path = run_dirs["metrics"] / "history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history.history, f, indent=2)

    cfg_snapshot = dict(cfg)
    cfg_snapshot["run"] = {"run_id": run_id}
    save_yaml(cfg_snapshot, run_dirs["models"] / "config.yaml")

    logger.info("Saved best model: %s", model_path)
    logger.info("Saved scaler: %s", scaler_path)
    logger.info("Saved training history: %s", history_path)


if __name__ == "__main__":
    main()
