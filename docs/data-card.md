# Data Card

## Dataset

- Name: Daily Climate Time Series Data
- Source: Kaggle
- URL: https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data
- Files used:
  - `DailyDelhiClimateTrain.csv`
  - `DailyDelhiClimateTest.csv`

## Domain

Daily climate observations for Delhi, India.

## Columns

- `date`: observation date
- `meantemp`: daily mean temperature (target)
- `humidity`: daily humidity
- `wind_speed`: daily wind speed
- `meanpressure`: daily mean pressure

## Coverage

- Combined date range (train + test): `2013-01-01` to `2017-04-24`
- Combined sample count from notebook reference: `1576` rows

## Intended Usage

- Supervised time series forecasting with lagged sequence windows.
- Baseline univariate forecasting (`meantemp`) and optional multivariate forecasting.

## Data Quality Notes

- Notebook reference indicates no missing values.
- Pipeline still validates and handles missing values defensively.
- Date parsing errors are treated as fatal.

## Limitations

- Single-city dataset limits geographic generalization.
- Historical period is limited; climate trend shifts may affect performance.
- External drivers (seasonality signals, events, pollution, etc.) are not explicitly modeled.

## Privacy and Licensing

- Public dataset intended for educational/research usage on Kaggle.
- Verify license and terms of use directly on dataset page before production deployment.

