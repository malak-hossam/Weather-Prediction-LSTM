#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT_PATH="${1:?Usage: ./scripts/run_evaluate.sh outputs/models/<run_id>/best.keras}"
CONFIG_PATH="${2:-src/config/univariate_lstm.yaml}"

python -m src.eval.evaluate --config "${CONFIG_PATH}" --checkpoint "${CHECKPOINT_PATH}"

