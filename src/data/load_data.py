from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.paths import resolve_path


def _ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required dataset file: {path}. "
            "Place CSVs in data/raw/DailyDelhiClimateTrain.csv and data/raw/DailyDelhiClimateTest.csv."
        )


def load_train_test_csvs(
    raw_dir: str | Path,
    train_file: str = "DailyDelhiClimateTrain.csv",
    test_file: str = "DailyDelhiClimateTest.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_path = resolve_path(raw_dir)
    train_path = raw_path / train_file
    test_path = raw_path / test_file

    _ensure_exists(train_path)
    _ensure_exists(test_path)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def load_concatenated_data(
    raw_dir: str | Path,
    train_file: str = "DailyDelhiClimateTrain.csv",
    test_file: str = "DailyDelhiClimateTest.csv",
) -> pd.DataFrame:
    train_df, test_df = load_train_test_csvs(raw_dir=raw_dir, train_file=train_file, test_file=test_file)
    return pd.concat([train_df, test_df], axis=0, ignore_index=True)

