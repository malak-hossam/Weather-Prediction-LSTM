# System Design

## Objective

Forecast next-day Delhi mean temperature (`meantemp`) from historical daily climate observations with an LSTM-based sequence model.

## Data Flow

1. Load raw CSV files from `data/raw/`:
   - `DailyDelhiClimateTrain.csv`
   - `DailyDelhiClimateTest.csv`
2. Concatenate train + test data to replicate the notebook baseline flow.
3. Parse `date`, sort chronologically, set datetime index.
4. Select configured features (`feature_cols`) and target (`target_col`).
5. Handle missing values (forward-fill + backward-fill as a safe default).

## Leakage Prevention

- Time split is done before scaler fit.
- `train_ratio` (default `0.75`) selects earliest rows as train.
- Scaler (`StandardScaler` or `MinMaxScaler`) is fit only on train rows.
- The fitted scaler is reused for evaluation/inference.

## Windowing

- `lookback` controls input sequence length (default `30` days).
- `horizon` controls forecast horizon (default `1` day ahead).
- Output shapes:
  - `X`: `(samples, lookback, n_features)`
  - `y`: `(samples, horizon)`

## Training Pipeline

1. Build windows from train split.
2. Time-based train/validation split on windows (last `val_ratio` as validation).
3. Train stacked LSTM model with callbacks:
   - `ModelCheckpoint` (best `val_loss`)
   - `EarlyStopping` (restore best weights)
   - `ReduceLROnPlateau` (optional)
4. Persist:
   - `outputs/models/<run_id>/best.keras`
   - `outputs/models/<run_id>/scaler.joblib`
   - `outputs/models/<run_id>/config.yaml`
   - `outputs/metrics/<run_id>/history.json`

## Evaluation Pipeline

1. Load checkpoint + saved scaler.
2. Recreate evaluation windows from test range with lookback overlap.
3. Predict in scaled space, then inverse-transform target predictions.
4. Compute MAE and RMSE in temperature units.
5. Save:
   - `outputs/metrics/<run_id>/eval.json`
   - `outputs/predictions/<run_id>/preds_vs_actuals.csv`
   - `outputs/plots/<run_id>/pred_vs_actual.png`

## Inference Pipeline

- `test_range` mode: notebook-like predictions over known test period (with optional plot).
- `rolling` mode: iterative N-step forecast from latest lookback window.
  - Multivariate rolling keeps non-target features constant at last observed values.

## Design Trade-offs

- LSTM is straightforward and notebook-aligned but not state-of-the-art for all time series.
- Concatenating official train/test files preserves benchmark comparability but assumes both are available for local execution.
- Determinism is best effort; some TensorFlow ops/platforms may still vary.

