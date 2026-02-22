#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT_PATH="${1:?Usage: ./scripts/run_predict.sh outputs/models/<run_id>/best.keras [mode] [steps] [config]}"
MODE="${2:-test_range}"
STEPS="${3:-7}"
CONFIG_PATH="${4:-src/config/univariate_lstm.yaml}"

python -m src.infer.predict --config "${CONFIG_PATH}" --checkpoint "${CHECKPOINT_PATH}" --mode "${MODE}" --steps "${STEPS}"

