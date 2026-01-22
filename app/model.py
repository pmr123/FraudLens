"""
Model training and inference utilities for fraud detection.

This module provides:
- Model loading with automatic threshold application
- Transaction scoring with optimal threshold
- Risk bucket classification
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from .config import MODELS_DIR, model_config, calibration_config
from .calibration import (
    is_calibration_enabled,
    load_calibrated_model,
    load_calibration_info,
)


def load_trained_model(
    path: Path | None = None, use_calibrated: bool | None = None
) -> XGBClassifier | CalibratedClassifierCV:
    """
    Load a trained fraud detection model from disk.

    Parameters
    ----------
    path:
        Custom path to model file. If None, uses default from `model_config`.
    use_calibrated:
        If True, loads calibrated model. If False, loads base model.
        If None, uses calibration_config.enabled.

    Returns
    -------
    XGBClassifier or CalibratedClassifierCV:
        The loaded model (calibrated or base).

    Raises
    ------
    FileNotFoundError:
        If model file doesn't exist.
    """
    if use_calibrated is None:
        use_calibrated = is_calibration_enabled()
    
    if use_calibrated:
        try:
            return load_calibrated_model()
        except FileNotFoundError:
            # Fall back to base model if calibrated not available
            pass
    
    if path is None:
        path = MODELS_DIR / model_config.model_filename
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at {path}. "
            "Train a model first using `python -m scripts.train_model`."
        )
    model: XGBClassifier = joblib.load(path)
    return model


def load_optimal_threshold() -> float:
    """
    Load the optimal threshold from disk.

    Returns
    -------
    float:
        The optimal threshold value. Defaults to 0.5 if not found.

    Raises
    ------
    FileNotFoundError:
        If threshold file doesn't exist (should train model first).
    """
    threshold_path = MODELS_DIR / "optimal_threshold.json"
    if not threshold_path.exists():
        raise FileNotFoundError(
            f"Threshold file not found at {threshold_path}. "
            "Train a model first using `python -m scripts.train_model`."
        )
    with open(threshold_path, "r") as f:
        threshold_data = json.load(f)
    return float(threshold_data["threshold"])


def score_transactions(
    model: XGBClassifier | CalibratedClassifierCV,
    X: np.ndarray,
    use_optimal_threshold: bool = True,
) -> np.ndarray:
    """
    Compute fraud probabilities for a batch of transactions.

    Parameters
    ----------
    model:
        A trained XGBClassifier or CalibratedClassifierCV.
    X:
        2D array-like of shape (n_samples, n_features).
    use_optimal_threshold:
        If True, uses the optimal threshold saved during training.
        If False, returns raw probabilities.

    Returns
    -------
    np.ndarray:
        Fraud probabilities (if use_optimal_threshold=False) or
        binary predictions (if use_optimal_threshold=True).
    """
    probabilities = model.predict_proba(X)[:, 1]
    
    if use_optimal_threshold:
        try:
            threshold = load_optimal_threshold()
            return (probabilities >= threshold).astype(int)
        except FileNotFoundError:
            # Fall back to default threshold if optimal not found
            return (probabilities >= 0.5).astype(int)
    
    return probabilities


def get_fraud_probabilities(
    model: XGBClassifier | CalibratedClassifierCV, X: np.ndarray
) -> np.ndarray:
    """
    Get fraud probabilities (calibrated if model is calibrated, otherwise raw).

    Parameters
    ----------
    model:
        A trained XGBClassifier or CalibratedClassifierCV.
    X:
        2D array-like of shape (n_samples, n_features).

    Returns
    -------
    np.ndarray:
        Fraud probabilities (0-1), calibrated if model supports it.
    """
    return model.predict_proba(X)[:, 1]


def classify_risk_bucket(
    fraud_probability: float | np.ndarray,
) -> str | np.ndarray:
    """
    Classify transaction(s) into risk buckets.

    Parameters
    ----------
    fraud_probability:
        Single probability or array of probabilities.

    Returns
    -------
    str or np.ndarray:
        Risk bucket: "LOW", "MEDIUM", or "HIGH"
    """
    if isinstance(fraud_probability, (float, np.floating)):
        if fraud_probability < 0.2:
            return "LOW"
        elif fraud_probability < 0.8:
            return "MEDIUM"
        else:
            return "HIGH"
    else:
        # Array case
        buckets = np.empty_like(fraud_probability, dtype=object)
        buckets[fraud_probability < 0.2] = "LOW"
        buckets[(fraud_probability >= 0.2) & (fraud_probability < 0.8)] = "MEDIUM"
        buckets[fraud_probability >= 0.8] = "HIGH"
        return buckets


def should_defer_to_human(fraud_probability: float | np.ndarray) -> bool | np.ndarray:
    """
    Determine if a transaction should be deferred to human review.
    
    MEDIUM risk transactions (0.2 <= probability < 0.8) are deferred to human.
    LOW risk (< 0.2) are auto-approved.
    HIGH risk (>= 0.8) can be auto-blocked or require urgent review.
    
    Parameters
    ----------
    fraud_probability:
        Single probability or array of probabilities.
    
    Returns
    -------
    bool or np.ndarray:
        True if transaction should be deferred to human, False otherwise.
    """
    if isinstance(fraud_probability, (float, np.floating)):
        return 0.2 <= fraud_probability < 0.8
    else:
        # Array case
        return (fraud_probability >= 0.2) & (fraud_probability < 0.8)


def get_review_priority(fraud_probability: float | np.ndarray) -> str | np.ndarray:
    """
    Get the review priority for a transaction.
    
    Parameters
    ----------
    fraud_probability:
        Single probability or array of probabilities.
    
    Returns
    -------
    str or np.ndarray:
        Review priority: "LOW", "MEDIUM", or "HIGH"
        - LOW: Auto-approve (fraud_probability < 0.2)
        - MEDIUM: Standard human review (0.2 <= fraud_probability < 0.8)
        - HIGH: Urgent review or auto-block (fraud_probability >= 0.8)
    """
    # Review priority matches risk bucket classification
    return classify_risk_bucket(fraud_probability)
