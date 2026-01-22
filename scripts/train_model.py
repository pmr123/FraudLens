"""
Unified script to train the fraud detection model and find optimal threshold.

This script:
1. Trains an XGBoost model on the credit card fraud dataset
2. Finds the optimal threshold (targeting recall ≥ 90%, precision ≥ 50%)
3. Saves both the model and threshold for automatic use in future runs

Usage (from project root, with venv activated):
    python -m scripts.train_model

Make sure `data/raw/creditcard.csv` exists before running.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    classification_report,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from app.calibration import (
    evaluate_calibration,
    get_calibrated_model,
    is_calibration_enabled,
    save_calibrated_model,
    save_calibration_info,
)
from app.config import MODELS_DIR, calibration_config, model_config
from app.data_pipeline import train_test_split_credit_card


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    min_recall: float = 0.85,
    min_precision: float = 0.85,
) -> dict:
    """
    Find optimal threshold that meets both recall and precision requirements.

    Returns a dictionary with threshold and metrics.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

    # Find thresholds that meet minimum recall requirement
    valid_indices = np.where(recall >= min_recall)[0]

    if len(valid_indices) == 0:
        print(f"Warning: Could not achieve {min_recall*100}% recall.")
        best_idx = np.argmax(recall)
        optimal_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    else:
        # Among valid thresholds, find ones that also meet precision requirement
        precision_valid = precision[valid_indices]
        recall_valid = recall[valid_indices]

        # Find indices that meet both requirements
        both_valid = np.where(precision_valid >= min_precision)[0]

        if len(both_valid) > 0:
            # Among those meeting both, pick highest precision
            best_sub_idx = both_valid[np.argmax(precision_valid[both_valid])]
            best_idx = valid_indices[best_sub_idx]
            optimal_threshold = (
                thresholds[best_idx] if best_idx < len(thresholds) else 0.5
            )
        else:
            # If no threshold meets both, prioritize recall and pick best precision
            best_sub_idx = np.argmax(precision_valid)
            best_idx = valid_indices[best_sub_idx]
            optimal_threshold = (
                thresholds[best_idx] if best_idx < len(thresholds) else 0.5
            )
            print(
                f"Warning: Could not achieve {min_precision*100}% precision. "
                f"Best available: {precision[best_idx]:.4f}"
            )

    optimal_precision = precision[best_idx]
    optimal_recall = recall[best_idx]
    optimal_f1 = (
        2 * optimal_precision * optimal_recall / (optimal_precision + optimal_recall)
        if (optimal_precision + optimal_recall) > 0
        else 0.0
    )

    return {
        "threshold": float(optimal_threshold),
        "precision": float(optimal_precision),
        "recall": float(optimal_recall),
        "f1": float(optimal_f1),
    }


def main() -> None:
    """Train model and find optimal threshold."""
    print("=" * 60)
    print("Training Fraud Detection Model")
    print("=" * 60)

    # Load data
    X_train, X_test, y_train, y_test = train_test_split_credit_card()

    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    print(f"Fraud rate in training: {y_train.mean():.4f} ({y_train.sum()} cases)")
    print(f"Fraud rate in test: {y_test.mean():.4f} ({y_test.sum()} cases)")

    # Train model
    print("\n" + "-" * 60)
    print("Training XGBoost Model...")
    print("-" * 60)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        n_jobs=-1,
        scale_pos_weight=model_config.scale_pos_weight,
        random_state=model_config.random_state,
        tree_method="hist",
    )

    model.fit(X_train, y_train)
    print(" Model training complete")

    # Evaluate on test set
    y_proba = model.predict_proba(X_test)[:, 1]
    test_roc_auc = roc_auc_score(y_test, y_proba)
    print(f" Test set ROC-AUC: {test_roc_auc:.4f}")

    # Default threshold (0.5) performance
    y_pred_default = (y_proba >= 0.5).astype(int)
    default_precision = precision_score(y_test, y_pred_default)
    default_recall = recall_score(y_test, y_pred_default)
    default_f1 = (
        2 * default_precision * default_recall / (default_precision + default_recall)
        if (default_precision + default_recall) > 0
        else 0.0
    )

    print("\n" + "-" * 60)
    print("Default Threshold (0.5) Performance:")
    print(f"  Precision: {default_precision:.4f} ({default_precision*100:.2f}%)")
    print(f"  Recall:    {default_recall:.4f} ({default_recall*100:.2f}%)")
    print(f"  F1-Score:  {default_f1:.4f}")

    # Find optimal threshold
    print("\n" + "-" * 60)
    print("Finding Optimal Threshold...")
    print("Target: Recall ≥ 85%, Precision ≥ 85%")
    print("-" * 60)

    threshold_metrics = find_optimal_threshold(
        y_test, y_proba, min_recall=0.85, min_precision=0.85
    )

    optimal_threshold = threshold_metrics["threshold"]
    print(f"\n Optimal threshold found: {optimal_threshold:.6f}")
    print(f"  Precision: {threshold_metrics['precision']:.4f} ({threshold_metrics['precision']*100:.2f}%)")
    print(f"  Recall:    {threshold_metrics['recall']:.4f} ({threshold_metrics['recall']*100:.2f}%)")
    print(f"  F1-Score:  {threshold_metrics['f1']:.4f}")

    # Evaluate with optimal threshold
    y_pred_optimal = (y_proba >= optimal_threshold).astype(int)

    print("\n" + "-" * 60)
    print("Classification Report with Optimal Threshold:")
    print("-" * 60)
    print(classification_report(y_test, y_pred_optimal))

    # Save model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / model_config.model_filename
    import joblib

    joblib.dump(model, model_path)
    print(f"\n Saved model to {model_path}")

    # Calibration (if enabled)
    calibrated_model = None
    if is_calibration_enabled():
        print("\n" + "-" * 60)
        print("Calibrating Model Probabilities...")
        print(f"Method: {calibration_config.method}")
        print(f"CV Folds: {calibration_config.cv_folds}")
        print("-" * 60)
        
        calibrated_model = get_calibrated_model(
            model,
            X_train,
            y_train,
            method=calibration_config.method,
            cv_folds=calibration_config.cv_folds,
        )
        
        # Evaluate calibration on test set
        y_proba_calibrated = calibrated_model.predict_proba(X_test)[:, 1]
        y_proba_uncalibrated = y_proba
        
        # Evaluate both
        cal_metrics_cal = evaluate_calibration(y_test, y_proba_calibrated, n_bins=calibration_config.n_bins)
        cal_metrics_uncal = evaluate_calibration(y_test, y_proba_uncalibrated, n_bins=calibration_config.n_bins)
        
        print(f"\nCalibration Metrics (Test Set):")
        print(f"  Uncalibrated Brier Score: {cal_metrics_uncal['brier_score']:.6f}")
        print(f"  Calibrated Brier Score:   {cal_metrics_cal['brier_score']:.6f}")
        print(f"  Uncalibrated ECE: {cal_metrics_uncal['ece']:.6f}")
        print(f"  Calibrated ECE:   {cal_metrics_cal['ece']:.6f}")
        
        # Save calibrated model
        save_calibrated_model(calibrated_model)
        print(f"\n Saved calibrated model")
        
        # Save calibration info
        save_calibration_info(cal_metrics_cal, calibration_config.method)
        print(f" Saved calibration metadata")
        
        # Recompute optimal threshold with calibrated probabilities
        print("\n" + "-" * 60)
        print("Finding Optimal Threshold (Calibrated Probabilities)...")
        print("-" * 60)
        
        threshold_metrics_cal = find_optimal_threshold(
            y_test, y_proba_calibrated, min_recall=0.85, min_precision=0.85
        )
        
        print(f" Optimal threshold (calibrated): {threshold_metrics_cal['threshold']:.6f}")
        print(f"  Precision: {threshold_metrics_cal['precision']:.4f}")
        print(f"  Recall:    {threshold_metrics_cal['recall']:.4f}")
        print(f"  F1-Score:  {threshold_metrics_cal['f1']:.4f}")

    # Save threshold and metrics
    threshold_path = MODELS_DIR / "optimal_threshold.json"
    threshold_data = {
        "threshold": optimal_threshold,
        "metrics": threshold_metrics,
        "default_threshold_metrics": {
            "threshold": 0.5,
            "precision": float(default_precision),
            "recall": float(default_recall),
            "f1": float(default_f1),
        },
        "roc_auc": float(test_roc_auc),
    }
    
    # Add calibrated threshold if available
    if calibrated_model is not None:
        threshold_data["calibrated_threshold"] = threshold_metrics_cal["threshold"]
        threshold_data["calibrated_metrics"] = threshold_metrics_cal
    
    with open(threshold_path, "w") as f:
        json.dump(threshold_data, f, indent=2)
    print(f"\n Saved threshold and metrics to {threshold_path}")

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Model saved: {model_path}")
    print(f"Optimal threshold: {optimal_threshold:.6f}")
    print(f"  - Precision: {threshold_metrics['precision']:.4f}")
    print(f"  - Recall:    {threshold_metrics['recall']:.4f}")
    print(f"  - F1-Score:  {threshold_metrics['f1']:.4f}")
    if calibrated_model is not None:
        print(f"\nCalibrated model saved")
        print(f"Calibrated threshold: {threshold_metrics_cal['threshold']:.6f}")
        print(f"  - Precision: {threshold_metrics_cal['precision']:.4f}")
        print(f"  - Recall:    {threshold_metrics_cal['recall']:.4f}")
        print(f"  - F1-Score:  {threshold_metrics_cal['f1']:.4f}")
    print(f"\nThe threshold will be automatically applied in future model predictions.")


if __name__ == "__main__":
    main()
