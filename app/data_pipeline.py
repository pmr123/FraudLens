"""
Data loading and basic preprocessing for fraud detection datasets.

For now this focuses on the Kaggle/ULB credit card fraud dataset
(`creditcard.csv`) and prepares a train/test split ready for modelling.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import RAW_DATA_DIR, model_config


def load_credit_card_data() -> pd.DataFrame:
    """
    Load the credit card fraud dataset from the raw data directory.

    Expects a file named as configured in `model_config.credit_card_csv`
    placed in `data/raw/`.
    """
    csv_path = RAW_DATA_DIR / model_config.credit_card_csv
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Expected dataset at {csv_path}, but it was not found. "
            "Please download `creditcard.csv` from Kaggle and place it there."
        )
    df = pd.read_csv(csv_path)
    return df


def train_test_split_credit_card(
    test_size: float | None = None, random_state: int | None = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Load the credit card dataset and return a train/test split.

    Parameters
    ----------
    test_size:
        Fraction of the dataset to use for testing. If None, uses
        `model_config.test_size`.
    random_state:
        Random seed for reproducibility. If None, uses
        `model_config.random_state`.
    """
    df = load_credit_card_data()

    # Features are all columns except the 'Class' label
    X = df.drop(columns=["Class"])
    y = df["Class"]

    test_size = test_size if test_size is not None else model_config.test_size
    random_state = (
        random_state if random_state is not None else model_config.random_state
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test


def get_test_data_for_demo() -> pd.DataFrame:
    """
    Get test set data for demo purposes (Streamlit app).
    
    This ensures we don't use training data in the demo, avoiding data leakage.
    Returns only the test set features (without labels).
    """
    _, X_test, _, _ = train_test_split_credit_card()
    return X_test


def get_test_data_with_labels_for_demo() -> Tuple[pd.DataFrame, pd.Series]:
    """
    Get test set data with labels for demo purposes (Streamlit app).
    
    This is useful for stratified sampling to ensure fraud cases are included.
    Returns test set features and labels.
    """
    _, X_test, _, y_test = train_test_split_credit_card()
    return X_test, y_test
