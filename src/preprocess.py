"""Load the MNIST digit CSVs shipped as separate train and test files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TRAIN_PATH = RAW_DIR / "mnist_train.csv"
TEST_PATH = RAW_DIR / "mnist_test.csv"
TARGET_COLUMN = "label"


def load_split(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load one MNIST CSV and return its pixel features and digit labels."""
    if not path.exists():
        raise FileNotFoundError(f"Could not find the dataset at {path}")

    data = pd.read_csv(path)
    X = data.drop(columns=TARGET_COLUMN)
    y = data[TARGET_COLUMN]
    return X, y


def load_train_test() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load the pre-split train and test sets."""
    X_train, y_train = load_split(TRAIN_PATH)
    X_test, y_test = load_split(TEST_PATH)
    return X_train, y_train, X_test, y_test
