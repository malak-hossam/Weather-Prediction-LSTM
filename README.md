# Weather Prediction LSTM

This repository converts a Kaggle notebook workflow into a modular, reproducible ML system with training, evaluation, and inference pipelines.

## Overview

- Forecast target: `meantemp` (daily mean temperature).
- Dataset: [Daily Climate Time Series Data (Kaggle)](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data)
- Core model: stacked `tf.keras` LSTM + Dense layers.
- Pipelines:
  - Univariate (`meantemp` only) to match the notebook behavior.
  - Multivariate (`meantemp`, `humidity`, `wind_speed`, `meanpressure`) via config.

## Highlights

- Reproducible config-driven experiments (`YAML`).
- Leakage-aware scaling (fit on train split only).
- Time-aware splitting and window generation.
- Saved artifacts: model, scaler, config snapshot, metrics, plots, prediction CSV.
- CI smoke tests and Docker support.

## Architecture

```mermaid
flowchart TD
    A[data/raw/*.csv] --> B[Load + Validate]
    B --> C[Preprocess date index + feature selection]
    C --> D[Time Split 75/25]
    D --> E[Fit Scaler on Train]
    E --> F[Transform Full Series]
    F --> G[Windowing lookback=30]
    G --> H[LSTM Training]
    H --> I[best.keras + scaler.joblib + history.json]
    I --> J[Evaluation]
    I --> K[Inference]
    J --> L[MAE RMSE + pred_vs_actual.png + CSV]
    K --> M[test_range or rolling forecasts]
```

## Dataset Setup

Do not commit dataset files. Place them locally at:

- `data/raw/DailyDelhiClimateTrain.csv`
- `data/raw/DailyDelhiClimateTest.csv`

If files are missing, scripts fail with a clear `FileNotFoundError`.

## Quickstart

1. Create a Python 3.11+ environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train univariate model:

```bash
python -m src.train.train_lstm --config src/config/univariate_lstm.yaml
```

4. Evaluate with trained checkpoint:

```bash
python -m src.eval.evaluate --config src/config/univariate_lstm.yaml --checkpoint outputs/models/<run_id>/best.keras
```

5. Predict:

```bash
python -m src.infer.predict --config src/config/univariate_lstm.yaml --checkpoint outputs/models/<run_id>/best.keras --mode test_range
python -m src.infer.predict --config src/config/univariate_lstm.yaml --checkpoint outputs/models/<run_id>/best.keras --mode rolling --steps 14
```

## Configuration

Configs:

- `src/config/default.yaml`
- `src/config/univariate_lstm.yaml`
- `src/config/multivariate_lstm.yaml`

Key parameters:

- `data.target_col`
- `data.feature_cols`
- `training.lookback`
- `training.horizon`
- `training.train_ratio`
- `training.dropout`
- `runtime.seed`

## Repo Structure

```text
.
├─ docs/
├─ src/
│  ├─ config/
│  ├─ data/
│  ├─ models/
│  ├─ train/
│  ├─ eval/
│  ├─ infer/
│  └─ utils/
├─ scripts/
├─ outputs/
├─ tests/
├─ Dockerfile
└─ .github/workflows/ci.yml
```

## Roadmap

1. Add walk-forward backtesting.
2. Add hyperparameter sweeps and experiment tracking.
3. Add drift monitoring and retraining trigger policy.

