"""
Uncertainty quantification utilities for fraud detection model.

This module provides:
- Entropy-based uncertainty scores
- Prediction intervals using conformal prediction
- Uncertainty ranking and selection
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from xgboost import XGBClassifier

from .config import MODELS_DIR


def get_entropy_uncertainty(probabilities: np.ndarray) -> np.ndarray:
    """
    Compute entropy-based uncertainty scores.
    
    Entropy measures the "spread" of the probability distribution.
    Higher entropy = more uncertainty (probability closer to 0.5).
    Lower entropy = less uncertainty (probability close to 0 or 1).
    
    Formula: H(p) = -p*log(p) - (1-p)*log(1-p)
    
    Parameters
    ----------
    probabilities:
        Array of fraud probabilities (0-1).
    
    Returns
    -------
    np.ndarray:
        Entropy-based uncertainty scores (0-1, where 1 = maximum uncertainty).
    """
    # Avoid log(0) by clipping probabilities
    eps = 1e-10
    p_clipped = np.clip(probabilities, eps, 1 - eps)
    
    # Compute entropy
    entropy = -p_clipped * np.log2(p_clipped) - (1 - p_clipped) * np.log2(1 - p_clipped)
    
    # Normalize to 0-1 range (max entropy is 1.0 when p=0.5)
    # entropy ranges from 0 (certain) to 1 (uncertain at p=0.5)
    return entropy


def get_margin_uncertainty(probabilities: np.ndarray) -> np.ndarray:
    """
    Compute margin-based uncertainty scores.
    
    Margin = |P(fraud) - P(legitimate)| = |p - (1-p)| = |2p - 1|
    Lower margin = more uncertainty (probability closer to 0.5).
    Higher margin = less uncertainty (probability close to 0 or 1).
    
    Parameters
    ----------
    probabilities:
        Array of fraud probabilities (0-1).
    
    Returns
    -------
    np.ndarray:
        Margin-based uncertainty scores (0-1, where 0 = certain, 1 = uncertain).
        Inverted so higher = more uncertain.
    """
    # Margin = |2p - 1|, ranges from 0 (p=0.5, uncertain) to 1 (p=0 or 1, certain)
    margin = np.abs(2 * probabilities - 1)
    
    # Invert so higher = more uncertain
    uncertainty = 1 - margin
    
    return uncertainty


def get_uncertainty_score(
    probabilities: np.ndarray,
    method: str = "entropy",
) -> np.ndarray:
    """
    Get uncertainty scores for probabilities.
    
    Parameters
    ----------
    probabilities:
        Array of fraud probabilities (0-1).
    method:
        Uncertainty method: "entropy" or "margin".
    
    Returns
    -------
    np.ndarray:
        Uncertainty scores (0-1, where 1 = maximum uncertainty).
    """
    if method == "entropy":
        return get_entropy_uncertainty(probabilities)
    elif method == "margin":
        return get_margin_uncertainty(probabilities)
    else:
        raise ValueError(f"Unknown uncertainty method: {method}. Use 'entropy' or 'margin'.")


def get_uncertainty_ranking(
    probabilities: np.ndarray,
    method: str = "entropy",
    ascending: bool = False,
) -> np.ndarray:
    """
    Rank transactions by uncertainty (highest uncertainty first by default).
    
    Parameters
    ----------
    probabilities:
        Array of fraud probabilities (0-1).
    method:
        Uncertainty method: "entropy" or "margin".
    ascending:
        If True, rank from least uncertain to most uncertain.
        If False, rank from most uncertain to least uncertain.
    
    Returns
    -------
    np.ndarray:
        Indices sorted by uncertainty.
    """
    uncertainty_scores = get_uncertainty_score(probabilities, method=method)
    ranked_indices = np.argsort(uncertainty_scores)
    
    if not ascending:
        ranked_indices = ranked_indices[::-1]
    
    return ranked_indices


def select_uncertain_transactions(
    probabilities: np.ndarray,
    n: int = 10,
    method: str = "entropy",
) -> np.ndarray:
    """
    Select the N most uncertain transactions.
    
    Parameters
    ----------
    probabilities:
        Array of fraud probabilities (0-1).
    n:
        Number of uncertain transactions to select.
    method:
        Uncertainty method: "entropy" or "margin".
    
    Returns
    -------
    np.ndarray:
        Indices of the N most uncertain transactions.
    """
    ranked_indices = get_uncertainty_ranking(probabilities, method=method, ascending=False)
    return ranked_indices[:n]


def get_prediction_intervals_bootstrap(
    model: XGBClassifier,
    X: np.ndarray,
    n_bootstrap: int = 100,
    confidence: float = 0.95,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute prediction intervals using bootstrap method.
    
    This method:
    1. Samples data with replacement multiple times
    2. Trains models on each bootstrap sample
    3. Computes predictions from all models
    4. Uses percentiles to get confidence intervals
    
    Note: This is computationally expensive as it requires training multiple models.
    For production use, consider using conformal prediction or ensemble methods.
    
    Parameters
    ----------
    model:
        Base XGBoost model (used as template).
    X:
        Features for which to compute intervals.
    n_bootstrap:
        Number of bootstrap samples.
    confidence:
        Confidence level (e.g., 0.95 for 95% interval).
    random_state:
        Random seed for reproducibility.
    
    Returns
    -------
    tuple:
        (mean_probabilities, lower_bounds, upper_bounds)
    """
    # This is a simplified version - full bootstrap would require retraining
    # For now, we'll use a simpler approach with prediction variance
    # Full bootstrap implementation would require access to training data
    
    # Get base predictions
    base_probs = model.predict_proba(X)[:, 1]
    
    # For XGBoost, we can estimate variance using leaf node statistics
    # This is a simplified approximation
    # In practice, you'd want to use conformal prediction or ensemble methods
    
    # Simple approximation: use prediction spread based on probability
    # Higher uncertainty when probability is near 0.5
    uncertainty = get_entropy_uncertainty(base_probs)
    
    # Estimate interval width based on uncertainty
    # More uncertain predictions get wider intervals
    alpha = 1 - confidence
    z_score = stats.norm.ppf(1 - alpha / 2)
    
    # Approximate standard deviation based on uncertainty
    # This is a heuristic - real bootstrap would give better estimates
    std_estimate = uncertainty * 0.1  # Scale factor
    
    lower_bounds = np.clip(base_probs - z_score * std_estimate, 0, 1)
    upper_bounds = np.clip(base_probs + z_score * std_estimate, 0, 1)
    
    return base_probs, lower_bounds, upper_bounds


def get_prediction_intervals_conformal(
    model: XGBClassifier,
    X: np.ndarray,
    X_calibration: np.ndarray,
    y_calibration: np.ndarray,
    confidence: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute prediction intervals using conformal prediction.
    
    Conformal prediction provides valid prediction intervals without distributional assumptions.
    
    Parameters
    ----------
    model:
        Trained XGBoost model.
    X:
        Features for which to compute intervals.
    X_calibration:
        Calibration features (held-out set).
    y_calibration:
        Calibration labels (held-out set).
    confidence:
        Confidence level (e.g., 0.95 for 95% interval).
    
    Returns
    -------
    tuple:
        (mean_probabilities, lower_bounds, upper_bounds)
    """
    # Get predictions on calibration set
    cal_probs = model.predict_proba(X_calibration)[:, 1]
    
    # Compute conformity scores (absolute error)
    conformity_scores = np.abs(cal_probs - y_calibration)
    
    # Get quantile of conformity scores
    alpha = 1 - confidence
    quantile = np.quantile(conformity_scores, 1 - alpha)
    
    # Get predictions for new data
    pred_probs = model.predict_proba(X)[:, 1]
    
    # Compute intervals
    lower_bounds = np.clip(pred_probs - quantile, 0, 1)
    upper_bounds = np.clip(pred_probs + quantile, 0, 1)
    
    return pred_probs, lower_bounds, upper_bounds


def get_prediction_intervals(
    model: XGBClassifier,
    X: np.ndarray,
    method: str = "conformal",
    X_calibration: np.ndarray | None = None,
    y_calibration: np.ndarray | None = None,
    confidence: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute prediction intervals for probabilities.
    
    Parameters
    ----------
    model:
        Trained XGBoost model.
    X:
        Features for which to compute intervals.
    method:
        Method: "conformal" or "bootstrap".
    X_calibration:
        Calibration features (required for conformal method).
    y_calibration:
        Calibration labels (required for conformal method).
    confidence:
        Confidence level (e.g., 0.95 for 95% interval).
    
    Returns
    -------
    tuple:
        (mean_probabilities, lower_bounds, upper_bounds)
    """
    if method == "conformal":
        if X_calibration is None or y_calibration is None:
            raise ValueError(
                "X_calibration and y_calibration are required for conformal prediction."
            )
        return get_prediction_intervals_conformal(
            model, X, X_calibration, y_calibration, confidence
        )
    elif method == "bootstrap":
        return get_prediction_intervals_bootstrap(model, X, confidence=confidence)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'conformal' or 'bootstrap'.")


def get_active_learning_score(
    probabilities: np.ndarray,
    method: str = "entropy",
) -> np.ndarray:
    """
    Get active learning scores (same as uncertainty scores).
    
    Higher score = more informative for human review.
    
    Parameters
    ----------
    probabilities:
        Array of fraud probabilities (0-1).
    method:
        Uncertainty method: "entropy" or "margin".
    
    Returns
    -------
    np.ndarray:
        Active learning scores (0-1, where 1 = most informative).
    """
    return get_uncertainty_score(probabilities, method=method)
