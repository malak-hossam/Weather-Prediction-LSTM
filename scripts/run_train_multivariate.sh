#!/usr/bin/env bash
set -euo pipefail

python -m src.train.train_lstm --config src/config/multivariate_lstm.yaml

