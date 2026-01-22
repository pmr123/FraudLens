"""
SHAP-based explainability utilities for fraud detection model.

This module provides functions to:
- Compute SHAP values for transactions
- Extract top contributing features
- Generate visualizations for model interpretability
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

# Cache for SHAP explainer and values
_shap_explainer: Any | None = None
_shap_values_cache: dict[str, np.ndarray] = {}
_explainer_kind: str | None = None


def _predict_proba_positive_class(model: XGBClassifier) -> Callable[[np.ndarray], np.ndarray]:
    """
    Return a function that maps X -> P(class=1) for use with SHAP's model-agnostic explainers.
    """
    def _fn(x: np.ndarray) -> np.ndarray:
        proba = model.predict_proba(x)
        return proba[:, 1]

    return _fn


def get_shap_explainer(
    model: XGBClassifier, X_background: np.ndarray | pd.DataFrame | None = None
) -> Any:
    """
    Get or create a SHAP TreeExplainer for the XGBoost model.

    Parameters
    ----------
    model:
        Trained XGBoost model.
    X_background:
        Background dataset for SHAP. If None, uses a sample from X_background
        or creates a default background. For TreeExplainer, can be None.

    Returns
    -------
    Any:
        SHAP explainer instance (TreeExplainer preferred; KernelExplainer fallback).
    """
    global _shap_explainer, _explainer_kind

    # Use cached explainer if available and model hasn't changed
    if _shap_explainer is not None:
        return _shap_explainer

    # TreeExplainer works directly with tree models, no background needed
    # but we can provide a small sample for better feature importance
    if X_background is not None:
        if isinstance(X_background, pd.DataFrame):
            X_background = X_background.values
        # Use a sample for faster computation
        if len(X_background) > 100:
            np.random.seed(42)
            sample_indices = np.random.choice(len(X_background), size=100, replace=False)
            X_background = X_background[sample_indices]

    # Preferred: TreeExplainer (fast for XGBoost).
    # Fallback: KernelExplainer (model-agnostic) for environments where
    # SHAP<->XGBoost config parsing fails (observed with some version pairings).
    try:
        _shap_explainer = shap.TreeExplainer(model, X_background)
        _explainer_kind = "tree"
        return _shap_explainer
    except ValueError as e:
        # Example failure: ValueError converting XGBoost base_score string like "[1.7e-3]" to float.
        # KernelExplainer avoids parsing booster internals and uses model predictions directly.
        if X_background is None:
            raise
        bg = X_background
        if isinstance(bg, pd.DataFrame):
            bg = bg.values
        bg = np.asarray(bg, dtype=np.float32)
        predict_fn = _predict_proba_positive_class(model)
        _shap_explainer = shap.KernelExplainer(predict_fn, bg)
        _explainer_kind = "kernel"
        return _shap_explainer


def compute_shap_values(
    model: XGBClassifier,
    X: np.ndarray | pd.DataFrame,
    X_background: np.ndarray | pd.DataFrame | None = None,
    cache_key: str | None = None,
) -> tuple[np.ndarray, float]:
    """
    Compute SHAP values for given transactions.

    Parameters
    ----------
    model:
        Trained XGBoost model.
    X:
        Transactions to explain (n_samples, n_features).
    X_background:
        Background dataset for SHAP. If None, uses model defaults.
    cache_key:
        Optional cache key to store/retrieve SHAP values. If provided and
        values are cached, returns cached values instead of recomputing.

    Returns
    -------
    tuple[np.ndarray, float]:
        SHAP values of shape (n_samples, n_features) and base value (expected value).
    """
    global _shap_values_cache

    # Convert DataFrame to numpy if needed
    if isinstance(X, pd.DataFrame):
        X = X.values

    # If no background provided, use a small sample of X as background.
    # WARNING: This is not ideal - the background should be a representative dataset
    # (e.g., test dataset) rather than the transaction being explained.
    # This fallback is mainly for KernelExplainer compatibility.
    bg = X_background
    if bg is None:
        # Fallback: use a sample of X (the transaction being explained)
        # This will cause base_value to equal the transaction's probability (not ideal)
        bg = X[: min(200, len(X))] if isinstance(X, np.ndarray) else X.iloc[: min(200, len(X))]

    # Get explainer (needed for base_value even if using cache)
    explainer = get_shap_explainer(model, bg)

    # Get base value (doesn't depend on X, only on explainer)
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = base_value[1] if len(base_value) > 1 else base_value[0]
    base_value = float(base_value)

    # Check cache for SHAP values
    if cache_key is not None and cache_key in _shap_values_cache:
        return _shap_values_cache[cache_key], base_value

    # Compute SHAP values
    if _explainer_kind == "kernel":
        # KernelExplainer returns a list for multi-output; here we explain P(class=1) so it's a single output.
        shap_values = explainer.shap_values(X, nsamples=200)
    else:
        shap_values = explainer.shap_values(X)

    # For binary classification, XGBoost returns shape (n_samples, n_features)
    # but sometimes it's (n_samples, n_features, n_classes)
    if len(shap_values.shape) == 3:
        # Use the positive class (fraud) SHAP values
        shap_values = shap_values[:, :, 1]

    # Cache if key provided (cache only shap_values, base_value is constant per explainer)
    if cache_key is not None:
        _shap_values_cache[cache_key] = shap_values

    return shap_values, base_value


def get_top_features(
    shap_values: np.ndarray,
    feature_names: List[str] | None = None,
    transaction_idx: int = 0,
    top_k: int = 10,
    absolute: bool = True,
) -> List[Tuple[str, float]]:
    """
    Get top contributing features for a transaction.

    Parameters
    ----------
    shap_values:
        SHAP values array (n_samples, n_features) or (n_features,) for single transaction.
    feature_names:
        List of feature names. If None, uses generic names (V1, V2, etc.).
    transaction_idx:
        Index of transaction in shap_values (if shap_values is 2D).
    top_k:
        Number of top features to return.
    absolute:
        If True, uses absolute SHAP values (magnitude of contribution).
        If False, uses raw SHAP values (direction matters).

    Returns
    -------
    List[Tuple[str, float]]:
        List of (feature_name, shap_value) tuples, sorted by contribution.
    """
    # Handle single transaction case
    if len(shap_values.shape) == 1:
        values = shap_values
    else:
        values = shap_values[transaction_idx]

    # Keep original values for return
    original_values = values.copy()

    # Filter out zero values first
    non_zero_mask = values != 0
    non_zero_indices = np.where(non_zero_mask)[0]
    
    if len(non_zero_indices) == 0:
        # All values are zero, return empty list
        return []

    # Use absolute values for sorting if requested
    if absolute:
        sort_values = np.abs(values[non_zero_indices])
    else:
        sort_values = values[non_zero_indices]

    # Get top k indices (from non-zero indices) based on sort values
    top_local_indices = np.argsort(sort_values)[::-1][:top_k]
    top_indices = non_zero_indices[top_local_indices]

    # Generate feature names if not provided
    if feature_names is None:
        feature_names = [f"V{i+1}" for i in range(len(values))]
        # Add common feature names
        if len(feature_names) >= 30:
            feature_names[28] = "Amount"
            feature_names[29] = "Time"

    # Return top features with original (signed) values
    result = [(feature_names[i], float(original_values[i])) for i in top_indices]
    return result


def get_feature_importance_summary(
    shap_values: np.ndarray,
    feature_names: List[str] | None = None,
) -> List[Tuple[str, float]]:
    """
    Get global feature importance summary (mean absolute SHAP values).

    Parameters
    ----------
    shap_values:
        SHAP values array (n_samples, n_features).
    feature_names:
        List of feature names. If None, uses generic names.

    Returns
    -------
    List[Tuple[str, float]]:
        List of (feature_name, mean_absolute_shap) tuples, sorted by importance.
    """
    # Compute mean absolute SHAP values
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

    # Generate feature names if not provided
    if feature_names is None:
        feature_names = [f"V{i+1}" for i in range(len(mean_abs_shap))]
        if len(feature_names) >= 30:
            feature_names[28] = "Amount"
            feature_names[29] = "Time"

    # Sort by importance
    sorted_indices = np.argsort(mean_abs_shap)[::-1]
    result = [
        (feature_names[i], float(mean_abs_shap[i])) for i in sorted_indices
    ]

    return result


def explain_transaction(
    model: XGBClassifier,
    transaction: np.ndarray | pd.DataFrame | pd.Series,
    feature_names: List[str] | None = None,
    X_background: np.ndarray | pd.DataFrame | None = None,
    top_k: int = 10,
) -> Dict:
    """
    Explain a single transaction using SHAP.

    Parameters
    ----------
    model:
        Trained XGBoost model.
    transaction:
        Single transaction to explain (n_features,) or (1, n_features).
    feature_names:
        List of feature names.
    X_background:
        Background dataset for SHAP.
    top_k:
        Number of top features to return.

    Returns
    -------
    Dict:
        Dictionary containing:
        - 'shap_values': SHAP values array
        - 'top_features': List of top contributing features
        - 'prediction': Model prediction (0 or 1)
        - 'probability': Fraud probability
    """
    # Convert to numpy array
    if isinstance(transaction, pd.Series):
        transaction = transaction.values.reshape(1, -1)
    elif isinstance(transaction, pd.DataFrame):
        transaction = transaction.values
    elif len(transaction.shape) == 1:
        transaction = transaction.reshape(1, -1)

    # Get prediction
    probability = model.predict_proba(transaction)[0, 1]
    prediction = (probability >= 0.5).astype(int)  # Using default threshold for explanation

    # Compute SHAP values
    # X_background should be provided - if None, we'll use a sample from transaction
    # but this is not ideal (see compute_shap_values for fallback behavior)
    shap_values, base_value = compute_shap_values(model, transaction, X_background)

    # Get top features
    top_features = get_top_features(
        shap_values, feature_names, transaction_idx=0, top_k=top_k
    )

    return {
        "shap_values": shap_values[0],  # Single transaction
        "top_features": top_features,
        "prediction": int(prediction),
        "probability": float(probability),
        "base_value": base_value,
    }


def clear_shap_cache() -> None:
    """Clear cached SHAP explainer and values."""
    global _shap_explainer, _shap_values_cache
    _shap_explainer = None
    _shap_values_cache = {}
