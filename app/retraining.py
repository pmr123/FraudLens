"""
Model retraining utilities using human feedback.

This module provides:
- Functions to prepare training data from human feedback
- Weighting strategies for feedback samples
- Model retraining with feedback integration
- Model versioning and comparison
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from .config import MODELS_DIR, model_config
from .human_feedback import get_active_learning_reviews, init_feedback_database


def prepare_feedback_training_data(
    min_reviews: int = 10,
    include_all_reviews: bool = False,
    only_disagreements: bool = False,
    only_al_reviews: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Prepare training data from human feedback reviews.
    
    Parameters
    ----------
    min_reviews:
        Minimum number of reviews required to prepare training data.
    include_all_reviews:
        If True, include all reviews. If False, only include disagreements.
    only_disagreements:
        If True, only include reviews where human disagreed with model.
    only_al_reviews:
        If True, only include reviews selected by active learning.
    
    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
        - X: Feature matrix
        - y: Labels (human decisions)
        - weights: Sample weights
        - metadata: Dictionary with statistics about the prepared data
    """
    init_feedback_database()
    
    import sqlite3
    from .config import DATA_DIR
    
    FEEDBACK_DB_PATH = DATA_DIR / "human_feedback.db"
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    
    # Build query based on filters
    where_clauses = []
    if only_disagreements:
        where_clauses.append("model_prediction != human_decision")
    if only_al_reviews:
        where_clauses.append("selected_by_active_learning = 1")
    
    where_clause = " AND ".join(where_clauses) if where_clauses else "1=1"
    
    query = f"""
        SELECT 
            transaction_features,
            human_decision,
            model_probability,
            uncertainty_score,
            selected_by_active_learning,
            timestamp
        FROM reviews
        WHERE {where_clause}
        ORDER BY timestamp DESC
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    if len(df) < min_reviews:
        raise ValueError(
            f"Insufficient reviews: {len(df)} < {min_reviews}. "
            "Need more human feedback before retraining."
        )
    
    # Parse transaction features from JSON
    X_list = []
    y_list = []
    weights_list = []
    metadata = {
        "total_reviews": len(df),
        "al_reviews": int(df["selected_by_active_learning"].sum()) if "selected_by_active_learning" in df.columns else 0,
        "disagreements": 0,
        "avg_uncertainty": 0.0,
    }
    
    for _, row in df.iterrows():
        try:
            features_dict = json.loads(row["transaction_features"])
            # Convert to array (assuming standard feature order)
            # We need to know the feature names - use the ones from the dataset
            from .data_pipeline import load_credit_card_data
            
            # Get feature names from a sample transaction
            sample_df = load_credit_card_data()
            feature_names = [col for col in sample_df.columns if col != "Class"]
            
            # Build feature vector in correct order
            feature_vector = [features_dict.get(name, 0.0) for name in feature_names]
            X_list.append(feature_vector)
            
            # Use human decision as label
            y_list.append(int(row["human_decision"]))
            
            # Calculate weight (will be computed based on strategy)
            weights_list.append(1.0)  # Default weight, will be updated
            
            # Track disagreements
            if "model_prediction" in row and row.get("model_prediction") != row["human_decision"]:
                metadata["disagreements"] += 1
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Warning: Skipping review due to parsing error: {e}")
            continue
    
    if len(X_list) == 0:
        raise ValueError("No valid reviews found after parsing.")
    
    X = np.array(X_list)
    y = np.array(y_list)
    weights = np.array(weights_list)
    
    # Calculate metadata
    if "uncertainty_score" in df.columns:
        metadata["avg_uncertainty"] = float(df["uncertainty_score"].mean()) if df["uncertainty_score"].notna().any() else 0.0
    
    metadata["fraud_rate"] = float(y.mean())
    metadata["n_samples"] = len(X)
    
    return X, y, weights, metadata


def calculate_sample_weights(
    feedback_df: pd.DataFrame,
    strategy: Literal["equal", "uncertainty", "al_priority", "time_decay", "combined"] = "combined",
    uncertainty_weight: float = 2.0,
    al_weight: float = 1.5,
    time_decay_days: float = 30.0,
) -> np.ndarray:
    """
    Calculate sample weights for feedback data based on strategy.
    
    Parameters
    ----------
    feedback_df:
        DataFrame with feedback reviews (must include columns for weighting).
    strategy:
        Weighting strategy:
        - "equal": All samples have equal weight
        - "uncertainty": Weight by uncertainty score (higher = more important)
        - "al_priority": Higher weight for AL-selected reviews
        - "time_decay": Recent reviews weighted more
        - "combined": Combines uncertainty, AL, and time decay
    uncertainty_weight:
        Multiplier for uncertainty-based weighting.
    al_weight:
        Multiplier for AL-selected reviews.
    time_decay_days:
        Half-life in days for time decay weighting.
    
    Returns
    -------
    np.ndarray:
        Sample weights.
    """
    n_samples = len(feedback_df)
    weights = np.ones(n_samples)
    
    if strategy == "equal":
        return weights
    
    # Uncertainty weighting
    if strategy in ["uncertainty", "combined"]:
        if "uncertainty_score" in feedback_df.columns:
            uncertainty_scores = feedback_df["uncertainty_score"].fillna(0.5).values
            # Normalize to 0-1, then scale
            if uncertainty_scores.max() > uncertainty_scores.min():
                uncertainty_norm = (uncertainty_scores - uncertainty_scores.min()) / (
                    uncertainty_scores.max() - uncertainty_scores.min()
                )
            else:
                uncertainty_norm = uncertainty_scores
            weights *= 1.0 + uncertainty_weight * uncertainty_norm
    
    # AL priority weighting
    if strategy in ["al_priority", "combined"]:
        if "selected_by_active_learning" in feedback_df.columns:
            al_mask = feedback_df["selected_by_active_learning"].fillna(0).astype(bool).values
            weights[al_mask] *= al_weight
    
    # Time decay weighting
    if strategy in ["time_decay", "combined"]:
        if "timestamp" in feedback_df.columns:
            try:
                timestamps = pd.to_datetime(feedback_df["timestamp"])
                now = pd.Timestamp.now()
                days_ago = (now - timestamps).dt.total_seconds() / (24 * 3600)
                # Exponential decay: weight = exp(-days / half_life)
                time_weights = np.exp(-days_ago / time_decay_days)
                weights *= time_weights
            except Exception:
                pass  # If timestamp parsing fails, skip time weighting
    
    # Normalize weights to have mean = 1.0
    if weights.mean() > 0:
        weights = weights / weights.mean()
    
    return weights


def prepare_weighted_feedback_data(
    min_reviews: int = 10,
    only_disagreements: bool = False,
    only_al_reviews: bool = False,
    weighting_strategy: Literal["equal", "uncertainty", "al_priority", "time_decay", "combined"] = "combined",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Prepare weighted training data from human feedback.
    
    This is a convenience function that combines data preparation and weighting.
    
    Parameters
    ----------
    min_reviews:
        Minimum number of reviews required.
    only_disagreements:
        If True, only include disagreements.
    only_al_reviews:
        If True, only include AL-selected reviews.
    weighting_strategy:
        Strategy for calculating sample weights.
    
    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
        - X: Feature matrix
        - y: Labels (human decisions)
        - weights: Sample weights
        - metadata: Statistics dictionary
    """
    init_feedback_database()
    
    import sqlite3
    from .config import DATA_DIR
    
    FEEDBACK_DB_PATH = DATA_DIR / "human_feedback.db"
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    
    # Build query
    where_clauses = []
    if only_disagreements:
        where_clauses.append("model_prediction != human_decision")
    if only_al_reviews:
        where_clauses.append("selected_by_active_learning = 1")
    
    where_clause = " AND ".join(where_clauses) if where_clauses else "1=1"
    
    query = f"""
        SELECT 
            transaction_features,
            human_decision,
            model_probability,
            uncertainty_score,
            selected_by_active_learning,
            timestamp,
            model_prediction
        FROM reviews
        WHERE {where_clause}
        ORDER BY timestamp DESC
    """
    
    feedback_df = pd.read_sql_query(query, conn)
    conn.close()
    
    if len(feedback_df) < min_reviews:
        raise ValueError(
            f"Insufficient reviews: {len(feedback_df)} < {min_reviews}. "
            "Need more human feedback before retraining."
        )
    
    # Parse features
    from .data_pipeline import load_credit_card_data
    
    sample_df = load_credit_card_data()
    feature_names = [col for col in sample_df.columns if col != "Class"]
    
    X_list = []
    y_list = []
    
    for _, row in feedback_df.iterrows():
        try:
            features_dict = json.loads(row["transaction_features"])
            feature_vector = [features_dict.get(name, 0.0) for name in feature_names]
            X_list.append(feature_vector)
            y_list.append(int(row["human_decision"]))
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Warning: Skipping review due to parsing error: {e}")
            continue
    
    if len(X_list) == 0:
        raise ValueError("No valid reviews found after parsing.")
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    # Calculate weights
    weights = calculate_sample_weights(feedback_df.iloc[:len(X)], strategy=weighting_strategy)
    
    # Metadata
    metadata = {
        "total_reviews": len(feedback_df),
        "n_samples": len(X),
        "al_reviews": int(feedback_df["selected_by_active_learning"].sum()) if "selected_by_active_learning" in feedback_df.columns else 0,
        "disagreements": int((feedback_df["model_prediction"] != feedback_df["human_decision"]).sum()) if "model_prediction" in feedback_df.columns else 0,
        "avg_uncertainty": float(feedback_df["uncertainty_score"].mean()) if "uncertainty_score" in feedback_df.columns and feedback_df["uncertainty_score"].notna().any() else 0.0,
        "fraud_rate": float(y.mean()),
        "weighting_strategy": weighting_strategy,
        "mean_weight": float(weights.mean()),
        "weight_std": float(weights.std()),
    }
    
    return X, y, weights, metadata


def retrain_model_with_feedback(
    base_model: XGBClassifier | CalibratedClassifierCV,
    X_feedback: np.ndarray,
    y_feedback: np.ndarray,
    weights: np.ndarray | None = None,
    X_train_original: np.ndarray | None = None,
    y_train_original: np.ndarray | None = None,
    retrain_mode: Literal["incremental", "full"] = "incremental",
    n_estimators: int = 50,
    learning_rate: float = 0.1,
) -> XGBClassifier:
    """
    Retrain model using human feedback.
    
    Parameters
    ----------
    base_model:
        The base model to retrain from.
    X_feedback:
        Feature matrix from feedback data.
    y_feedback:
        Labels from feedback (human decisions).
    weights:
        Sample weights for feedback data.
    X_train_original:
        Original training data (for full retrain).
    y_train_original:
        Original training labels (for full retrain).
    retrain_mode:
        - "incremental": Add feedback data to existing model (boosting)
        - "full": Retrain from scratch with original + feedback data
    n_estimators:
        Number of additional estimators for incremental retrain.
    learning_rate:
        Learning rate for retraining.
    
    Returns
    -------
    XGBClassifier:
        Retrained model.
    """
    # Extract base XGBoost model if calibrated
    if isinstance(base_model, CalibratedClassifierCV):
        base_xgb = base_model.base_estimator
    else:
        base_xgb = base_model
    
    if retrain_mode == "incremental":
        # Incremental retraining: add more trees to existing model
        # Get model parameters
        model_params = base_xgb.get_params()
        
        # Create new model with same parameters
        new_model = XGBClassifier(**model_params)
        
        # Set the existing trees
        new_model._Booster = base_xgb.get_booster()
        new_model.n_estimators = base_xgb.n_estimators + n_estimators
        
        # Fit additional trees on feedback data
        new_model.fit(
            X_feedback,
            y_feedback,
            sample_weight=weights,
            xgb_model=base_xgb.get_booster(),
        )
        
        return new_model
    
    else:  # full retrain
        # Combine original and feedback data
        if X_train_original is None or y_train_original is None:
            raise ValueError("Original training data required for full retrain mode.")
        
        X_combined = np.vstack([X_train_original, X_feedback])
        y_combined = np.concatenate([y_train_original, y_feedback])
        
        # Create weights for combined data
        if weights is not None:
            # Original data gets weight 1.0, feedback gets provided weights
            weights_original = np.ones(len(X_train_original))
            weights_combined = np.concatenate([weights_original, weights])
        else:
            weights_combined = None
        
        # Get model parameters
        model_params = base_xgb.get_params()
        
        # Create and train new model
        new_model = XGBClassifier(**model_params)
        new_model.fit(
            X_combined,
            y_combined,
            sample_weight=weights_combined,
        )
        
        return new_model


def evaluate_retrained_model(
    model: XGBClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float | None = None,
) -> Dict:
    """
    Evaluate retrained model and return metrics.
    
    Parameters
    ----------
    model:
        Retrained model to evaluate.
    X_test:
        Test feature matrix.
    y_test:
        Test labels.
    threshold:
        Classification threshold. If None, uses optimal threshold.
    
    Returns
    -------
    Dict:
        Dictionary with evaluation metrics.
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Find optimal threshold if not provided
    if threshold is None:
        precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
    
    y_pred = (y_proba >= threshold).astype(int)
    
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(
            2 * precision_score(y_test, y_pred) * recall_score(y_test, y_pred)
            / (precision_score(y_test, y_pred) + recall_score(y_test, y_pred) + 1e-10)
        ),
        "threshold": float(threshold),
    }
    
    return metrics


def save_retrained_model(
    model: XGBClassifier,
    version: str | None = None,
    metrics: Dict | None = None,
) -> Path:
    """
    Save retrained model with versioning.
    
    Parameters
    ----------
    model:
        Retrained model to save.
    version:
        Model version string. If None, generates timestamp-based version.
    metrics:
        Dictionary with model metrics to save alongside model.
    
    Returns
    -------
    Path:
        Path to saved model file.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    if version is None:
        version = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    model_filename = f"fraud_xgb_v{version}.joblib"
    model_path = MODELS_DIR / model_filename
    
    joblib.dump(model, model_path)
    
    # Save metrics if provided
    if metrics is not None:
        metrics_path = MODELS_DIR / f"fraud_xgb_v{version}_metrics.json"
        import json
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
    
    return model_path
