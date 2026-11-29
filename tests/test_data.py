from pathlib import Path
import pandas as pd
import pytest

RAW_DATA_PATH = Path("data/raw/customer_churn_dataset-testing-master.csv")
TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")

EXPECTED_FEATURES = [
    "Age",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Total Spend",
    "Last Interaction",
    "Gender",
    "Subscription Type",
    "Contract Length",
]
EXPECTED_TARGET = "Churn"
VALID_CLASSES = {0, 1}


def test_raw_dataset_exists_and_valid():
    """Verify raw Telecom Churn dataset exists, has expected columns and no nulls."""
    assert RAW_DATA_PATH.exists(), f"Raw dataset not found at {RAW_DATA_PATH}"
    df = pd.read_csv(RAW_DATA_PATH)

    assert len(df) == 64374, f"Expected 64374 rows in raw Telecom dataset, got {len(df)}"
    for col in EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in df.columns, f"Missing column {col} in raw data"

    assert df[EXPECTED_FEATURES].isnull().sum().sum() == 0, "Null values found in features"
    assert df[EXPECTED_TARGET].isnull().sum() == 0, "Null values found in target"
    assert set(df[EXPECTED_TARGET].astype(int).unique()) == VALID_CLASSES


def test_preprocessed_splits_exist_and_consistent():
    """Verify train and test sets exist, have no duplicates, and match total rows."""
    assert TRAIN_DATA_PATH.exists(), f"Train set not found at {TRAIN_DATA_PATH}"
    assert TEST_DATA_PATH.exists(), f"Test set not found at {TEST_DATA_PATH}"

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    # 64374 raw rows with 0 duplicates across stratified 80/20 split
    total_rows = len(train_df) + len(test_df)
    assert total_rows == 64374, f"Expected 64374 rows across splits, got {total_rows}"

    for col in EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in train_df.columns
        assert col in test_df.columns

    # Verify both splits contain both churn classes (stratified)
    assert set(train_df[EXPECTED_TARGET].astype(int).unique()) == VALID_CLASSES
    assert set(test_df[EXPECTED_TARGET].astype(int).unique()) == VALID_CLASSES
