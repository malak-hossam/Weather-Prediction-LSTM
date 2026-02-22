# Model Card

## Model Summary

- Family: Recurrent Neural Network (LSTM)
- Framework: TensorFlow / `tf.keras`
- Type: Sequence-to-vector (supports configurable horizon)
- Objective: Forecast `meantemp` from historical lookback windows

## Architecture

- `Input(shape=(lookback, n_features))`
- `LSTM(50, return_sequences=True)`
- `LSTM(30, return_sequences=False)`
- `Dense(60)`
- `Dense(30)`
- `Dense(output_dim)` where `output_dim = horizon`

Optional `Dropout` layers can be enabled through config.

## Training Setup

- Loss: MSE
- Metric: MAE
- Optimizer: Adam
- Split strategy: chronological (`train_ratio`, default `0.75`)
- Validation: last `val_ratio` portion of train windows

## Intended Use

- Daily temperature forecasting baseline for experimentation and education.
- Candidate baseline for MLOps/demo pipelines.

## Out-of-Scope Use

- Safety-critical meteorological decision systems.
- High-frequency weather nowcasting.
- Regions or climates not represented in this dataset.

## Limitations

- Model does not explicitly encode seasonality/holiday effects.
- Rolling multivariate forecasts require assumptions on unknown future covariates.
- Performance is sensitive to lookback length, scaling choice, and data drift.

## Evaluation Metrics

- Primary: MAE (in temperature units)
- Secondary: RMSE (in temperature units)

## Monitoring Recommendations

- Track data drift per feature distribution.
- Monitor MAE/RMSE over rolling windows.
- Retrain on updated data periodically.

