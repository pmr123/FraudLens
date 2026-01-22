"""
Active Learning tab for Streamlit UI.

This module contains the render function for the Active Learning tab.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app.model import (
    classify_risk_bucket,
    get_fraud_probabilities,
    score_transactions,
)
from app.active_learning import (
    get_active_learning_queue,
    is_active_learning_enabled,
)
from app.human_feedback import save_review
from app.uncertainty import get_uncertainty_score
from app.config import active_learning_config, uncertainty_config
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV


def render_active_learning_tab(model: XGBClassifier | CalibratedClassifierCV) -> None:
    """Render the Active Learning tab for selecting uncertain transactions."""
    st.header("Active Learning Queue")
    st.write(
        "Transactions prioritized by uncertainty for human review. "
        "These are the most informative cases that will help improve the model."
    )
    
    # Check if active learning is enabled
    if not is_active_learning_enabled():
        st.info("Active Learning is currently disabled. Enable it in the configuration.")
        return
    
    # Load test data if available
    if "test_data" not in st.session_state:
        st.info("Please load test data in the 'Transaction Analysis' tab first.")
        return
    
    test_data = st.session_state["test_data"]
    test_probabilities = st.session_state.get("test_probabilities")
    test_predictions = st.session_state.get("test_predictions")
    
    if test_probabilities is None:
        # Compute probabilities if not available
        test_probabilities = get_fraud_probabilities(model, test_data.values)
        st.session_state["test_probabilities"] = test_probabilities
    
    if test_predictions is None:
        # Compute predictions if not available
        test_predictions = score_transactions(model, test_data.values)
        st.session_state["test_predictions"] = test_predictions
    
    # Get already reviewed transaction indices (to exclude)
    from app.human_feedback import get_review_statistics
    try:
        stats = get_review_statistics()
        # We can't easily get the exact indices, so we'll just show all
        exclude_indices = None
    except Exception:
        exclude_indices = None
    
    # Configuration
    st.subheader("Configuration")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        n_select = st.number_input(
            "Number of transactions to select",
            min_value=5,
            max_value=100,
            value=active_learning_config.n_select,
            step=5,
        )
    
    with col2:
        method = st.selectbox(
            "Selection method",
            ["entropy", "margin", "diverse"],
            index=0 if active_learning_config.method == "entropy" else (1 if active_learning_config.method == "margin" else 2),
        )
    
    with col3:
        show_stats = st.checkbox("Show statistics", value=True)
    
    # Get active learning queue
    if st.button("Generate Active Learning Queue", type="primary"):
        with st.spinner("Selecting most uncertain transactions..."):
            al_queue = get_active_learning_queue(
                test_data,
                test_probabilities,
                n=n_select,
                method=method,
                exclude_indices=exclude_indices,
            )
            st.session_state["al_queue"] = al_queue
            st.session_state["al_queue_method"] = method
    
    # Display queue if available
    if "al_queue" in st.session_state:
        al_queue = st.session_state["al_queue"]
        method = st.session_state.get("al_queue_method", "entropy")
        
        if len(al_queue) == 0:
            st.warning("No transactions selected. All may have been reviewed already.")
            return
        
        st.subheader(f"Active Learning Queue ({len(al_queue)} transactions)")
        
        # Statistics
        if show_stats:
            st.write("**Queue Statistics:**")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean Uncertainty", f"{al_queue['uncertainty_score'].mean():.4f}")
            with col2:
                st.metric("Mean Probability", f"{al_queue['probability'].mean():.4f}")
            with col3:
                st.metric("High Uncertainty (>0.5)", f"{(al_queue['uncertainty_score'] > 0.5).sum()}")
            with col4:
                risk_buckets = [classify_risk_bucket(p) for p in al_queue['probability']]
                medium_count = sum(1 for r in risk_buckets if r == "MEDIUM")
                st.metric("MEDIUM Risk", medium_count)
        
        # Display queue table
        display_df = al_queue.copy()
        display_df["Risk Bucket"] = [classify_risk_bucket(p) for p in display_df["probability"]]
        # Add model prediction
        display_df["Model Prediction"] = ["Fraud" if test_predictions[int(idx)] == 1 else "Legitimate" 
                                          for idx in display_df["index"]]
        display_df = display_df[["rank", "index", "probability", "uncertainty_score", "Model Prediction", "Risk Bucket"]]
        display_df.columns = ["Rank", "Index", "Fraud Probability", "Uncertainty Score", "Model Prediction", "Risk Bucket"]
        
        st.dataframe(display_df, width='stretch')
        
        # Select transaction for review
        st.subheader("Review Selected Transaction")
        selected_rank = st.selectbox(
            "Select transaction from queue",
            al_queue["rank"].values,
            format_func=lambda r: (
                f"Rank {r}: Transaction {al_queue[al_queue['rank'] == r]['index'].iloc[0]} "
                f"(Prob: {al_queue[al_queue['rank'] == r]['probability'].iloc[0]:.4f}, "
                f"Pred: {'Fraud' if test_predictions[int(al_queue[al_queue['rank'] == r]['index'].iloc[0])] == 1 else 'Legitimate'}, "
                f"Uncertainty: {al_queue[al_queue['rank'] == r]['uncertainty_score'].iloc[0]:.4f})"
            )
        )
        
        selected_row = al_queue[al_queue["rank"] == selected_rank].iloc[0]
        selected_idx = int(selected_row["index"])
        selected_prob = selected_row["probability"]
        selected_uncertainty = selected_row["uncertainty_score"]
        selected_prediction = test_predictions[selected_idx]
        
        # Get transaction data
        transaction = test_data.iloc[selected_idx]
        transaction_features = transaction.to_dict()
        
        # Display transaction details
        st.write("**Transaction Details:**")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"- **Index**: {selected_idx}")
            st.write(f"- **Fraud Probability**: {selected_prob:.4f}")
            st.write(f"- **Model Prediction**: {'Fraud' if selected_prediction == 1 else 'Legitimate'}")
            st.write(f"- **Uncertainty Score**: {selected_uncertainty:.4f}")
            st.write(f"- **Risk Bucket**: {classify_risk_bucket(selected_prob)}")
        
        with col2:
            st.write(f"- **Amount**: ${transaction.get('Amount', 'N/A'):.2f}" if 'Amount' in transaction else "- **Amount**: N/A")
            st.write(f"- **Time**: {transaction.get('Time', 'N/A')}" if 'Time' in transaction else "- **Time**: N/A")
        
        # Review interface
        st.divider()
        st.write("**Human Review Decision:**")
        
        col1, col2 = st.columns(2)
        with col1:
            approve = st.button("Approve Transaction", type="primary", use_container_width=True)
        with col2:
            block = st.button("Block Transaction", type="primary", use_container_width=True)
        
        reviewer_notes = st.text_area("Reviewer Notes (optional)")
        escalate = st.checkbox("Escalate to Senior Reviewer")
        
        if approve or block:
            human_decision = 0 if approve else 1
            
            # Use the actual model prediction (already computed)
            model_prediction = int(selected_prediction)
            
            # Save review with active learning flag
            review_id = save_review(
                transaction_features=transaction_features,
                transaction_id=f"al_{selected_idx}",
                model_prediction=model_prediction,
                model_probability=float(selected_prob),
                risk_bucket=classify_risk_bucket(selected_prob),
                human_decision=human_decision,
                reviewer_notes=reviewer_notes if reviewer_notes else None,
                escalated=escalate,
                selected_by_active_learning=True,
                uncertainty_score=float(selected_uncertainty),
            )
            
            decision_text = "approved" if approve else "blocked"
            st.success(
                f"Transaction {decision_text}. Review saved (ID: {review_id}). "
                f"This transaction was selected by Active Learning (uncertainty: {selected_uncertainty:.4f})."
            )
            
            # Remove from queue (optional - could keep it for tracking)
            # For now, we'll keep it but could add a filter to exclude reviewed ones
    else:
        st.info("Click 'Generate Active Learning Queue' to select uncertain transactions for review.")
