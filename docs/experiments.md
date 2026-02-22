# Experiments Log

Use this file to track reproducible experiments.

| Date | Run ID | Config | Seed | Lookback | Horizon | Features | Epochs | Best Val Loss | MAE | RMSE | Notes |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| YYYY-MM-DD | example_run | `src/config/univariate_lstm.yaml` | 42 | 30 | 1 | `meantemp` | 40 | TBD | TBD | TBD | Baseline |

## Suggested Comparisons

1. Univariate vs multivariate.
2. StandardScaler vs MinMaxScaler.
3. Lookback sensitivity (`14`, `30`, `60`).
4. Dropout ablation (`0.0` vs `0.2`).

