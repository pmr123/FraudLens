"""
Script to retrain the fraud detection model using human feedback.

This script:
1. Loads the base trained model
2. Loads human feedback from the database
3. Prepares weighted training data from feedback
4. Retrains the model (incremental or full)
5. Evaluates and compares with base model
6. Saves the new model version

Usage (from project root, with venv activated):
    python -m scripts.retrain_with_feedback [--mode incremental|full] [--min-reviews N] [--strategy equal|uncertainty|al_priority|time_decay|combined]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

from app.calibration import is_calibration_enabled, load_calibrated_model
from app.config import MODELS_DIR, model_config
from app.data_pipeline import train_test_split_credit_card
from app.model import load_trained_model
from app.retraining import (
    evaluate_retrained_model,
    prepare_weighted_feedback_data,
    retrain_model_with_feedback,
    save_retrained_model,
)


def main() -> None:
    """Retrain model with human feedback."""
    parser = argparse.ArgumentParser(description="Retrain fraud detection model with human feedback")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["incremental", "full"],
        default="incremental",
        help="Retraining mode: incremental (add trees) or full (retrain from scratch)",
    )
    parser.add_argument(
        "--min-reviews",
        type=int,
        default=10,
        help="Minimum number of reviews required",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["equal", "uncertainty", "al_priority", "time_decay", "combined"],
        default="combined",
        help="Weighting strategy for feedback samples",
    )
    parser.add_argument(
        "--only-disagreements",
        action="store_true",
        help="Only use reviews where human disagreed with model",
    )
    parser.add_argument(
        "--only-al",
        action="store_true",
        help="Only use reviews selected by active learning",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=50,
        help="Number of additional estimators for incremental retraining",
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Retraining Model with Human Feedback")
    print("=" * 60)
    
    # Load base model
    print("\n" + "-" * 60)
    print("Loading Base Model...")
    print("-" * 60)
    
    try:
        base_model = load_trained_model()
        print("✓ Base model loaded")
    except FileNotFoundError:
        print("ERROR: Base model not found. Please train a model first using:")
        print("  python -m scripts.train_model")
        return
    
    # Extract base XGBoost model if calibrated
    if isinstance(base_model, CalibratedClassifierCV):
        base_xgb = base_model.base_estimator
        print("  (Using calibrated model's base estimator)")
    else:
        base_xgb = base_model
    
    # Load test data for evaluation
    print("\n" + "-" * 60)
    print("Loading Test Data...")
    print("-" * 60)
    _, X_test, _, y_test = train_test_split_credit_card()
    print(f"✓ Test set size: {len(X_test)}")
    
    # Evaluate base model
    print("\n" + "-" * 60)
    print("Evaluating Base Model...")
    print("-" * 60)
    from app.model import load_optimal_threshold
    
    try:
        base_threshold = load_optimal_threshold()
    except FileNotFoundError:
        base_threshold = 0.5
    
    base_metrics = evaluate_retrained_model(base_xgb, X_test, y_test, threshold=base_threshold)
    print(f"  ROC-AUC:  {base_metrics['roc_auc']:.4f}")
    print(f"  Precision: {base_metrics['precision']:.4f} ({base_metrics['precision']*100:.2f}%)")
    print(f"  Recall:    {base_metrics['recall']:.4f} ({base_metrics['recall']*100:.2f}%)")
    print(f"  F1-Score:  {base_metrics['f1']:.4f}")
    
    # Prepare feedback data
    print("\n" + "-" * 60)
    print("Preparing Feedback Training Data...")
    print("-" * 60)
    print(f"  Mode: {args.mode}")
    print(f"  Strategy: {args.strategy}")
    print(f"  Only disagreements: {args.only_disagreements}")
    print(f"  Only AL reviews: {args.only_al}")
    
    try:
        X_feedback, y_feedback, weights, metadata = prepare_weighted_feedback_data(
            min_reviews=args.min_reviews,
            only_disagreements=args.only_disagreements,
            only_al_reviews=args.only_al,
            weighting_strategy=args.strategy,
        )
        
        print(f"✓ Prepared {metadata['n_samples']} feedback samples")
        print(f"  - AL reviews: {metadata['al_reviews']}")
        print(f"  - Disagreements: {metadata['disagreements']}")
        print(f"  - Avg uncertainty: {metadata['avg_uncertainty']:.4f}")
        print(f"  - Fraud rate: {metadata['fraud_rate']:.4f}")
        print(f"  - Mean weight: {metadata['mean_weight']:.4f}")
        print(f"  - Weight std: {metadata['weight_std']:.4f}")
        
    except ValueError as e:
        print(f"ERROR: {e}")
        return
    
    # Retrain model
    print("\n" + "-" * 60)
    print("Retraining Model...")
    print("-" * 60)
    
    if args.mode == "full":
        # Need original training data for full retrain
        print("  Loading original training data...")
        X_train, _, y_train, _ = train_test_split_credit_card()
        print(f"  Original training set: {len(X_train)} samples")
        
        retrained_model = retrain_model_with_feedback(
            base_model=base_xgb,
            X_feedback=X_feedback,
            y_feedback=y_feedback,
            weights=weights,
            X_train_original=X_train,
            y_train_original=y_train,
            retrain_mode="full",
        )
    else:
        retrained_model = retrain_model_with_feedback(
            base_model=base_xgb,
            X_feedback=X_feedback,
            y_feedback=y_feedback,
            weights=weights,
            retrain_mode="incremental",
            n_estimators=args.n_estimators,
        )
    
    print("✓ Model retraining complete")
    
    # Evaluate retrained model
    print("\n" + "-" * 60)
    print("Evaluating Retrained Model...")
    print("-" * 60)
    
    retrained_metrics = evaluate_retrained_model(
        retrained_model, X_test, y_test, threshold=base_threshold
    )
    
    print(f"  ROC-AUC:  {retrained_metrics['roc_auc']:.4f}")
    print(f"  Precision: {retrained_metrics['precision']:.4f} ({retrained_metrics['precision']*100:.2f}%)")
    print(f"  Recall:    {retrained_metrics['recall']:.4f} ({retrained_metrics['recall']*100:.2f}%)")
    print(f"  F1-Score:  {retrained_metrics['f1']:.4f}")
    
    # Compare with base model
    print("\n" + "-" * 60)
    print("Comparison: Retrained vs Base Model")
    print("-" * 60)
    
    metrics_to_compare = ["roc_auc", "precision", "recall", "f1"]
    for metric in metrics_to_compare:
        base_val = base_metrics[metric]
        retrained_val = retrained_metrics[metric]
        diff = retrained_val - base_val
        change = "↑" if diff > 0 else "↓" if diff < 0 else "="
        print(f"  {metric:12s}: {base_val:.4f} → {retrained_val:.4f} ({change} {diff:+.4f})")
    
    # Save retrained model
    print("\n" + "-" * 60)
    print("Saving Retrained Model...")
    print("-" * 60)
    
    model_path = save_retrained_model(
        retrained_model,
        metrics={
            **retrained_metrics,
            "base_metrics": base_metrics,
            "feedback_metadata": metadata,
            "retrain_mode": args.mode,
            "weighting_strategy": args.strategy,
        },
    )
    
    print(f"✓ Model saved to {model_path}")
    print(f"✓ Metrics saved to {model_path.parent / model_path.stem.replace('.joblib', '_metrics.json')}")
    
    print("\n" + "=" * 60)
    print("Retraining Complete!")
    print("=" * 60)
    print(f"\nTo use the retrained model, update model loading to use:")
    print(f"  {model_path.name}")


if __name__ == "__main__":
    main()
