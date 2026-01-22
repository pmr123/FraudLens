"""
Confidence calibration utilities for fraud detection model.

This module provides:
- Platt scaling (logistic regression calibration)
- Isotonic regression calibration
- Calibration curve visualization
- Model calibration wrapper
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from .config import MODELS_DIR


def calibrate_probabilities_platt(
    uncalibrated_probs: np.ndarray, y_true: np.ndarray
) -> np.ndarray:
    """
    Calibrate probabilities using Platt scaling (logistic regression).
    
    Parameters
    ----------
    uncalibrated_probs:
        Uncalibrated probabilities from the model.
    y_true:
        True binary labels.
    
    Returns
    -------
    np.ndarray:
        Calibrated probabilities.
    """
    # Platt scaling: fit logistic regression to map uncalibrated probs to calibrated
    lr = LogisticRegression()
    # Reshape for sklearn
    X_cal = uncalibrated_probs.reshape(-1, 1)
    lr.fit(X_cal, y_true)
    calibrated = lr.predict_proba(X_cal)[:, 1]
    return calibrated


def calibrate_probabilities_isotonic(
    uncalibrated_probs: np.ndarray, y_true: np.ndarray
) -> np.ndarray:
    """
    Calibrate probabilities using isotonic regression.
    
    Parameters
    ----------
    uncalibrated_probs:
        Uncalibrated probabilities from the model.
    y_true:
        True binary labels.
    
    Returns
    -------
    np.ndarray:
        Calibrated probabilities.
    """
    iso_reg = IsotonicRegression(out_of_bounds="clip")
    calibrated = iso_reg.fit_transform(uncalibrated_probs, y_true)
    return calibrated


def get_calibrated_model(
    base_model: XGBClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    method: Literal["platt", "isotonic"] = "isotonic",
    cv_folds: int = 5,
) -> CalibratedClassifierCV:
    """
    Create a calibrated version of the base model.
    
    Parameters
    ----------
    base_model:
        The base XGBoost model to calibrate.
    X_train:
        Training features.
    y_train:
        Training labels.
    method:
        Calibration method: "platt" (logistic regression) or "isotonic".
    cv_folds:
        Number of cross-validation folds for calibration.
    
    Returns
    -------
    CalibratedClassifierCV:
        Calibrated model that can be used like the base model.
    """
    calibrated = CalibratedClassifierCV(
        base_model,
        method=method,
        cv=cv_folds,
    )
    calibrated.fit(X_train, y_train)
    return calibrated


def compute_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute calibration curve data for visualization.
    
    Parameters
    ----------
    y_true:
        True binary labels.
    y_prob:
        Predicted probabilities.
    n_bins:
        Number of bins for calibration curve.
    
    Returns
    -------
    tuple:
        (fraction_of_positives, mean_predicted_value) for each bin.
    """
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="uniform"
    )
    return fraction_of_positives, mean_predicted_value


def evaluate_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """
    Evaluate calibration quality using Brier score and ECE (Expected Calibration Error).
    
    Parameters
    ----------
    y_true:
        True binary labels.
    y_prob:
        Predicted probabilities.
    n_bins:
        Number of bins for ECE calculation.
    
    Returns
    -------
    dict:
        Dictionary with calibration metrics:
        - brier_score: Lower is better (0 = perfect)
        - ece: Expected Calibration Error (lower is better)
        - calibration_curve: (fraction_of_positives, mean_predicted_value)
    """
    from sklearn.metrics import brier_score_loss
    
    brier = brier_score_loss(y_true, y_prob)
    
    # Compute ECE (Expected Calibration Error)
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="uniform"
    )
    ece = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
    
    return {
        "brier_score": brier,
        "ece": ece,
        "calibration_curve": (fraction_of_positives, mean_predicted_value),
        "n_bins": n_bins,
    }


def save_calibrated_model(
    calibrated_model: CalibratedClassifierCV,
    path: Path | None = None,
) -> None:
    """
    Save calibrated model to disk.
    
    Parameters
    ----------
    calibrated_model:
        The calibrated model to save.
    path:
        Path to save the model. If None, uses default from config.
    """
    if path is None:
        path = MODELS_DIR / "fraud_xgb_calibrated.joblib"
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated_model, path)


def load_calibrated_model(path: Path | None = None) -> CalibratedClassifierCV:
    """
    Load calibrated model from disk.
    
    Parameters
    ----------
    path:
        Path to load the model from. If None, uses default from config.
    
    Returns
    -------
    CalibratedClassifierCV:
        The loaded calibrated model.
    
    Raises
    ------
    FileNotFoundError:
        If calibrated model file doesn't exist.
    """
    if path is None:
        path = MODELS_DIR / "fraud_xgb_calibrated.joblib"
    
    if not path.exists():
        raise FileNotFoundError(
            f"Calibrated model file not found at {path}. "
            "Train and calibrate a model first using `python -m scripts.train_model`."
        )
    
    return joblib.load(path)


def save_calibration_info(
    calibration_metrics: dict,
    method: str,
    path: Path | None = None,
) -> None:
    """
    Save calibration metadata to JSON file.
    
    Parameters
    ----------
    calibration_metrics:
        Dictionary with calibration evaluation metrics.
    method:
        Calibration method used ("platt" or "isotonic").
    path:
        Path to save the info. If None, uses default.
    """
    if path is None:
        path = MODELS_DIR / "calibration_info.json"
    
    # Convert numpy arrays to lists for JSON serialization
    info = {
        "method": method,
        "brier_score": float(calibration_metrics["brier_score"]),
        "ece": float(calibration_metrics["ece"]),
        "n_bins": calibration_metrics["n_bins"],
    }
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(info, f, indent=2)


def load_calibration_info(path: Path | None = None) -> dict:
    """
    Load calibration metadata from JSON file.
    
    Parameters
    ----------
    path:
        Path to load the info from. If None, uses default.
    
    Returns
    -------
    dict:
        Dictionary with calibration metadata.
    
    Raises
    ------
    FileNotFoundError:
        If calibration info file doesn't exist.
    """
    if path is None:
        path = MODELS_DIR / "calibration_info.json"
    
    if not path.exists():
        raise FileNotFoundError(
            f"Calibration info file not found at {path}. "
            "Calibrate a model first."
        )
    
    with open(path, "r") as f:
        return json.load(f)


def is_calibration_enabled() -> bool:
    """
    Check if calibration is enabled in config.
    
    Returns
    -------
    bool:
        True if calibration is enabled, False otherwise.
    """
    from .config import calibration_config
    return calibration_config.enabled
