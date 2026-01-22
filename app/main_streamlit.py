"""
Streamlit UI entrypoint for FraudLens.

Features:
- Transaction scoring and fraud detection
- SHAP-based explanations for model decisions
- Risk bucket classification
- RAG-based context retrieval for fraud review
- Human reviewer interface
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

# Suppress TensorFlow warnings (sentence-transformers uses TensorFlow internally)
# Must be set before importing TensorFlow or any libraries that use it
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Suppress INFO and WARNING messages
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # Disable oneDNN custom operations
# Suppress XLA/CUDA plugin registration warnings
os.environ["TF_XLA_FLAGS"] = "--tf_xla_enable_xla_devices=false"
warnings.filterwarnings("ignore", message=".*MessageFactory.*")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.data_pipeline import (
    get_test_data_for_demo,
    get_test_data_with_labels_for_demo,
)
from app.explainability import (
    explain_transaction,
    get_feature_importance_summary,
    get_top_features,
    compute_shap_values,
)
from app.human_feedback import (
    get_agreement_rate,
    get_disagreement_cases,
    get_review_statistics,
    save_review,
)
from app.model import (
    classify_risk_bucket,
    get_fraud_probabilities,
    load_trained_model,
    score_transactions,
    should_defer_to_human,
    get_review_priority,
)
from app.uncertainty import (
    get_uncertainty_score,
    get_uncertainty_ranking,
    select_uncertain_transactions,
    get_prediction_intervals,
)
from app.active_learning import (
    is_active_learning_enabled,
)
from app.rag import (
    query_similar_cases,
    query_relevant_policies,
)
from app.langchain_rag import (
    summarize_retrieved_documents,
    generate_review_report,
)
from app.mcp_client import (
    get_mcp_client,
)


def main() -> None:
    st.title("FraudLens")
    
    # Load model
    try:
        model = load_trained_model()
        
        # Check if calibrated model is available
        from app.calibration import load_calibration_info, is_calibration_enabled
        calibration_status = "Unknown"
        calibration_info = None
        
        if is_calibration_enabled():
            try:
                calibration_info = load_calibration_info()
                calibration_status = f"Calibrated ({calibration_info['method']})"
                st.success(f"Loaded trained fraud detection model ({calibration_status}).")
            except FileNotFoundError:
                calibration_status = "Not calibrated"
                st.success("Loaded trained fraud detection model (base model, not calibrated).")
        else:
            calibration_status = "Calibration disabled"
            st.success("Loaded trained fraud detection model.")
        
        # Store calibration info in session state
        st.session_state["calibration_status"] = calibration_status
        st.session_state["calibration_info"] = calibration_info
        
    except FileNotFoundError as e:
        st.error(
            "No trained model found. Please train a model first "
            "(using `python -m scripts.train_model`)."
        )
        st.stop()
    
    # Create tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs([
        "Transaction Analysis",
        "Review Queue",
        "Active Learning",
        "Analytics",
    ])
    
    with tab1:
        render_transaction_analysis_tab(model)
    
    with tab2:
        render_review_queue_tab(model)
    
    with tab3:
        render_active_learning_tab(model)
    
    with tab4:
        render_analytics_tab()


def render_transaction_analysis_tab(model) -> None:
    """Render the main transaction analysis tab."""
    st.write(
        "Score transactions for fraud risk and understand model decisions using SHAP explanations."
    )

    # Option 1: Use test data from dataset (recommended - avoids data leakage)
    st.subheader("Option 1: Use Test Data (Recommended)")
    st.write(
        "This uses only the test set from the dataset, ensuring no data leakage. "
        "These are transactions the model has never seen during training."
    )
    
    sample_size = st.slider(
        "Number of transactions to sample",
        min_value=100,
        max_value=1000,
        value=500,
        step=100,
        help="Larger samples are more likely to include fraud cases (test set has ~0.17% fraud rate)"
    )
    
    if st.button("Load Test Data Sample"):
        # Get test data with labels for better sampling
        test_data, test_labels = get_test_data_with_labels_for_demo()
        
        # Strategy: Get top N by probability (ensures we see fraud cases)
        # First, score all test data to find high-probability transactions
        all_probabilities = get_fraud_probabilities(model, test_data.values)
        
        # Sort by probability and take top N
        top_indices = all_probabilities.argsort()[::-1][:sample_size]
        test_sample = test_data.iloc[top_indices]
        sample_labels = test_labels.iloc[top_indices]
        probabilities = all_probabilities[top_indices]
        
        # Get predictions and risk buckets
        predictions = score_transactions(model, test_sample.values, use_optimal_threshold=True)
        risk_buckets = classify_risk_bucket(probabilities)
        
        # Compute uncertainty scores (if enabled)
        from app.config import uncertainty_config
        uncertainty_scores = None
        if uncertainty_config.enabled:
            uncertainty_scores = get_uncertainty_score(
                probabilities,
                method=uncertainty_config.method
            )
        
        df_scores = test_sample.copy()
        df_scores["fraud_probability"] = probabilities
        df_scores["fraud_prediction"] = predictions
        df_scores["risk_bucket"] = risk_buckets
        df_scores["actual_fraud"] = sample_labels.values  # For reference (if available)
        if uncertainty_scores is not None:
            df_scores["uncertainty"] = uncertainty_scores
        
        # Already sorted by probability, so just display
        st.write(f"Top {sample_size} transactions by fraud probability (from test set):")
        st.dataframe(df_scores.head(50))
        
        st.write(f"\n**Statistics:**")
        st.write(f"- Mean fraud probability: {probabilities.mean():.4f}")
        st.write(f"- Max fraud probability: {probabilities.max():.4f}")
        st.write(f"- Min fraud probability: {probabilities.min():.4f}")
        st.write(f"- Transactions flagged as fraud: {predictions.sum()} ({predictions.mean()*100:.2f}%)")
        st.write(f"- Low risk transactions: {(risk_buckets == 'LOW').sum()}")
        st.write(f"- Medium risk transactions: {(risk_buckets == 'MEDIUM').sum()}")
        st.write(f"- High risk transactions: {(risk_buckets == 'HIGH').sum()}")
        if uncertainty_scores is not None:
            st.write(f"- Mean uncertainty: {uncertainty_scores.mean():.4f}")
            st.write(f"- High uncertainty transactions (>0.5): {(uncertainty_scores > 0.5).sum()}")
        
        # Show actual fraud cases if labels are available
        if "actual_fraud" in df_scores.columns:
            actual_fraud_count = sample_labels.sum()
            if actual_fraud_count > 0:
                st.write(f"\n**Actual Fraud Cases in Sample:** {actual_fraud_count} ({sample_labels.mean()*100:.2f}%)")
                flagged_fraud = (predictions == 1) & (sample_labels == 1)
                st.write(f"- Correctly flagged: {flagged_fraud.sum()} ({flagged_fraud.sum()/actual_fraud_count*100:.1f}% of actual fraud)")
            else:
                st.info("Note: This sample contains no actual fraud cases. Try increasing the sample size to see more transactions.")

        # Store in session state for explanation
        st.session_state["test_data"] = test_sample
        st.session_state["test_probabilities"] = probabilities
        st.session_state["test_predictions"] = predictions
        st.session_state["test_labels"] = sample_labels if "actual_fraud" in df_scores.columns else None
        # Store full test dataset for SHAP background (representative sample, not biased)
        if "test_data_full" not in st.session_state:
            st.session_state["test_data_full"] = test_data  # Full test dataset for proper SHAP baseline

    st.divider()

    # Transaction Explanation Section
    if "test_data" in st.session_state:
        st.subheader("Explain Transaction")
        st.markdown(
            r"""
**What is SHAP?**  
SHAP (SHapley Additive exPlanations) explains a model's prediction by assigning each feature a contribution value,
based on Shapley values from cooperative game theory.

**How to read SHAP values here**  
- **Sign (positive vs negative)**:  
  - **Positive SHAP** means the feature **pushes the prediction toward "fraud"** (higher risk).  
  - **Negative SHAP** means the feature **pushes the prediction toward "legitimate"** (lower risk).  
- **Magnitude (absolute value)**:  
  - The magnitude \(|SHAP|\) indicates **how strongly** the feature influences the prediction.  
  - **Larger absolute values** = **stronger influence** on the final fraud probability.  
  - **Smaller absolute values** = **weaker influence** (closer to 0 means minimal impact).  
  - For example: \(|SHAP| = 0.3\) means the feature changes the fraud probability by 0.3 (30 percentage points),  
    while \(|SHAP| = 0.05\) means only a 5 percentage point change.  
  - Features are ranked by magnitude, so the **top features have the biggest impact** on the prediction.

In the table below, we show the **top contributing features** for the selected transaction (by magnitude).
The plot visualizes how features combine to produce the model's output for that transaction.
            """.strip()
        )
        st.write("Select a transaction from the loaded data to see SHAP-based explanations.")
        
        # Get feature names
        feature_names = list(st.session_state["test_data"].columns)
        
        # Transaction selector
        transaction_idx = st.selectbox(
            "Select transaction index",
            range(len(st.session_state["test_data"])),
            format_func=lambda x: f"Transaction {x} - Prob: {st.session_state['test_probabilities'][x]:.4f}, "
                                  f"Predicted: {'Fraud' if st.session_state['test_predictions'][x] == 1 else 'Legitimate'}"
        )
        
        # Clear RAG context if transaction changed
        if st.session_state.get("current_transaction_idx") != transaction_idx:
            # Clear old RAG data when switching transactions
            if "rag_similar_cases" in st.session_state:
                del st.session_state["rag_similar_cases"]
            if "rag_relevant_policies" in st.session_state:
                del st.session_state["rag_relevant_policies"]
            if "rag_cases_summary" in st.session_state:
                del st.session_state["rag_cases_summary"]
            if "rag_policies_summary" in st.session_state:
                del st.session_state["rag_policies_summary"]
            if "mcp_enriched_data" in st.session_state:
                del st.session_state["mcp_enriched_data"]
            if "review_report" in st.session_state:
                del st.session_state["review_report"]
        
        if st.button("Explain Transaction"):
            with st.spinner("Computing SHAP values..."):
                transaction = st.session_state["test_data"].iloc[transaction_idx]
                
                # Explain transaction - use full test dataset as background for proper SHAP baseline
                # (not the biased sample, which has high fraud rate)
                background_data = st.session_state.get("test_data_full", st.session_state["test_data"])
                explanation = explain_transaction(
                    model,
                    transaction,
                    feature_names=feature_names,
                    X_background=background_data,
                    top_k=15,
                )
                
                # Store explanation in session state so it persists across reruns
                st.session_state["current_explanation"] = explanation
                st.session_state["current_transaction"] = transaction.to_dict()
                st.session_state["current_transaction_idx"] = transaction_idx
                st.session_state["current_feature_names"] = feature_names
        
        # Display explanation if available (persists across reruns)
        if "current_explanation" in st.session_state and st.session_state.get("current_transaction_idx") == transaction_idx:
            explanation = st.session_state["current_explanation"]
            transaction = pd.Series(st.session_state["current_transaction"])
            feature_names = st.session_state["current_feature_names"]
            
            # Display transaction details
            st.write("**Transaction Details:**")
            # Show key interpretable features first
            interpretable_features = {}
            other_features = {}
            for feat_name in feature_names:
                value = transaction[feat_name]
                if feat_name in ["Time", "Amount"]:
                    interpretable_features[feat_name] = value
                elif feat_name.startswith("V"):
                    other_features[feat_name] = value
            
            # Display interpretable features in a nice format
            if interpretable_features:
                col1, col2 = st.columns(len(interpretable_features))
                for idx, (feat, val) in enumerate(interpretable_features.items()):
                    with col1 if idx == 0 else col2:
                        if feat == "Time":
                            # Convert time to readable format (hours)
                            hours = val % 24
                            st.metric(feat, f"{hours:.0f}:00")
                        else:
                            st.metric(feat, f"${val:.2f}" if feat == "Amount" else f"{val:.2f}")
            
            # Show all features in an expandable section
            with st.expander("View All Transaction Features"):
                all_features_df = pd.DataFrame([
                    {"Feature": feat, "Value": transaction[feat]}
                    for feat in feature_names
                ])
                st.dataframe(all_features_df, width='stretch')
            
            st.divider()
            
            # Display explanation
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Prediction:**")
                st.write(f"- Fraud Probability: {explanation['probability']:.4f}")
                st.write(f"- Prediction: {'Fraud' if explanation['prediction'] == 1 else 'Legitimate'}")
                st.write(f"- Risk Bucket: {classify_risk_bucket(explanation['probability'])}")
                
                # Show uncertainty if enabled
                from app.config import uncertainty_config
                if uncertainty_config.enabled:
                    uncertainty = get_uncertainty_score(
                        np.array([explanation['probability']]),
                        method=uncertainty_config.method
                    )[0]
                    uncertainty_level = 'High' if uncertainty > 0.5 else 'Low' if uncertainty < 0.3 else 'Medium'
                    st.write(f"- Uncertainty: {uncertainty:.4f} ({uncertainty_level})")
            
            with col2:
                if st.session_state.get("test_labels") is not None:
                    actual_label = st.session_state["test_labels"].iloc[transaction_idx]
                    st.write("**Actual Label:**")
                    st.write(f"- {'Fraud' if actual_label == 1 else 'Legitimate'}")
                    match = "Correct" if explanation['prediction'] == actual_label else "Incorrect"
                    st.write(f"- Model: {match}")
            
            # Top contributing features
            st.write("**Top Contributing Features:**")
            top_features_df = pd.DataFrame(
                explanation["top_features"],
                columns=["Feature", "SHAP Value"]
            )
            top_features_df["Contribution"] = top_features_df["SHAP Value"].apply(
                lambda x: "Increases fraud risk" if x > 0 else "Decreases fraud risk"
            )
            st.dataframe(top_features_df, width='stretch')
            
            # SHAP visualization (replicating working global feature importance pattern)
            st.write("**SHAP Feature Contribution Plot:**")
            
            # Show SHAP value statistics
            shap_values_single = explanation["shap_values"]
            base_value = explanation.get("base_value", 0.0)
            probability = explanation["probability"]
            non_zero_count = np.count_nonzero(shap_values_single)
            total_features = len(shap_values_single)
            shap_sum = shap_values_single.sum()
            expected_prob = base_value + shap_sum
            diff = abs(probability - expected_prob)
            
            st.caption(
                f"SHAP Statistics: {non_zero_count}/{total_features} features have non-zero contributions "
                f"({non_zero_count/total_features*100:.1f}%). "
                f"Base value: {base_value:.4f}, Sum of SHAP: {shap_sum:.4f}, "
                f"Expected prob: {expected_prob:.4f}, Actual prob: {probability:.4f} "
                f"(diff: {diff:.4f})"
            )
            
            # Explain what base_value means when all SHAP are zero
            if non_zero_count == 0:
                st.info(
                    f"All SHAP values are zero. This means the transaction's features don't deviate "
                    f"from the model's baseline expectation (base_value = {base_value:.4f}). "
                    f"The high probability comes entirely from the base_value, which represents "
                    f"the average prediction across the background dataset."
                )
            
            # Use bar plot as primary visualization (same pattern as global feature importance)
            # Filter out zero values before plotting
            non_zero_mask = shap_values_single != 0
            non_zero_indices = np.where(non_zero_mask)[0]
            
            if len(non_zero_indices) > 0:
                # Get top K non-zero values
                top_k = min(15, len(non_zero_indices))
                non_zero_shap = shap_values_single[non_zero_indices]
                top_local_indices = np.argsort(np.abs(non_zero_shap))[::-1][:top_k]
                top_indices = non_zero_indices[top_local_indices]
                top_shap = shap_values_single[top_indices]
                top_feat_names = [feature_names[i] for i in top_indices]
                
                fig, ax = plt.subplots(figsize=(10, 6))
                colors = ['red' if v > 0 else 'blue' for v in top_shap]
                ax.barh(range(len(top_shap)), top_shap, color=colors)
                ax.set_yticks(range(len(top_shap)))
                ax.set_yticklabels(top_feat_names)
                ax.set_xlabel("SHAP Value (contribution to fraud probability)")
                ax.set_title(f"Top Contributing Features ({len(top_shap)} non-zero features)")
                ax.axvline(x=0, color='black', linestyle='--', linewidth=0.5)
                ax.invert_yaxis()  # Match global feature importance pattern
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("All SHAP values are zero. No features contribute to this prediction.")
            
            # RAG Context Retrieval
            st.divider()
            st.subheader("Retrieve Context for Review")
            st.write(
                "Get relevant policies, guidelines, and similar cases to help with fraud review decision."
            )
            
            # Show search method info
            from app.config import rag_search_config, rag_rerank_config, rag_multiquery_config
            search_method_display = {
                "semantic": "Semantic (Vector) Search",
                "keyword": "Keyword (BM25) Search",
                "hybrid": f"Hybrid Search ({'RRF' if rag_search_config.use_rrf else f'Weighted (α={rag_search_config.hybrid_alpha})'})"
            }
            method_text = search_method_display.get(rag_search_config.search_method, rag_search_config.search_method)
            
            # Add re-ranking and multi-query info
            if rag_multiquery_config.enabled:
                method_text += f" + Multi-query ({rag_multiquery_config.n_query_variations} variations)"
            if rag_rerank_config.enabled:
                method_text += f" + Re-ranking ({rag_rerank_config.method})"
            
            st.caption(f"Search Method: {method_text}")
            
            if st.button("Retrieve Context", key="retrieve_context_test"):
                with st.spinner("Retrieving relevant context from knowledge base..."):
                    # Get transaction features as dictionary
                    transaction_features = {}
                    for feat_name in feature_names:
                        transaction_features[feat_name] = transaction[feat_name]
                    
                    # Get fraud probability and risk bucket
                    fraud_prob = explanation["probability"]
                    risk_bucket = classify_risk_bucket(fraud_prob)
                    
                    # Query for similar cases
                    similar_cases = query_similar_cases(
                        transaction_features,
                        fraud_prob,
                        n=5
                    )
                    
                    # Query for relevant policies
                    relevant_policies = query_relevant_policies(
                        fraud_prob,
                        risk_bucket,
                        n=3
                    )
                    
                    # Store results in session state so they persist
                    # Also update current_transaction_idx to ensure data is associated with correct transaction
                    st.session_state["current_transaction_idx"] = transaction_idx
                    st.session_state["rag_similar_cases"] = similar_cases
                    st.session_state["rag_relevant_policies"] = relevant_policies
                    
                    # Generate LangChain summaries
                    with st.spinner("Generating intelligent summaries..."):
                        cases_summary = summarize_retrieved_documents(
                            f"Transaction with fraud probability {fraud_prob:.4f}",
                            similar_cases,
                            doc_type="cases"
                        )
                        policies_summary = summarize_retrieved_documents(
                            f"{risk_bucket} risk transaction with fraud probability {fraud_prob:.4f}",
                            relevant_policies,
                            doc_type="policies"
                        )
                        st.session_state["rag_cases_summary"] = cases_summary
                        st.session_state["rag_policies_summary"] = policies_summary
                    
                    # Enrich with MCP external data
                    with st.spinner("Enriching with external data..."):
                        mcp_client = get_mcp_client()
                        enriched_data = mcp_client.enrich_transaction(
                            transaction.to_dict(),
                            transaction_id=f"TXN_{transaction_idx}"
                        )
                        st.session_state["mcp_enriched_data"] = enriched_data
            
            # Display RAG results if available (persists across reruns)
            if "rag_similar_cases" in st.session_state and st.session_state.get("current_transaction_idx") == transaction_idx:
                similar_cases = st.session_state["rag_similar_cases"]
                relevant_policies = st.session_state.get("rag_relevant_policies", [])
                
                # Display MCP enrichment if available
                if "mcp_enriched_data" in st.session_state:
                    st.write("**External Data Enrichment (MCP):**")
                    mcp_client = get_mcp_client()
                    enrichment_summary = mcp_client.get_enrichment_summary(
                        st.session_state["mcp_enriched_data"]
                    )
                    st.info(enrichment_summary)
                
                # Display LangChain summaries
                if "rag_cases_summary" in st.session_state:
                    st.write("**Similar Cases Summary (AI-Generated):**")
                    st.write(st.session_state["rag_cases_summary"])
                
                if "rag_policies_summary" in st.session_state:
                    st.write("**Policy Guidelines Summary (AI-Generated):**")
                    st.write(st.session_state["rag_policies_summary"])
                
                # Display detailed similar cases
                if similar_cases:
                    st.write("**Detailed Similar Fraud Cases and Patterns:**")
                    for idx, case in enumerate(similar_cases, 1):
                        with st.expander(f"Case {idx} (Relevance: {1 - case.get('distance', 0):.3f})"):
                            doc_text = case["document"]
                            st.write(doc_text[:500] + "..." if len(doc_text) > 500 else doc_text)
                            source = case.get("metadata", {}).get("source_path", "Unknown")
                            st.caption(f"Source: {Path(source).name}")
                else:
                    st.info("No similar cases found in the knowledge base.")
                
                # Display detailed relevant policies
                if relevant_policies:
                    st.write("**Detailed Relevant Policies and Guidelines:**")
                    for idx, policy in enumerate(relevant_policies, 1):
                        with st.expander(f"Policy {idx} (Relevance: {1 - policy.get('distance', 0):.3f})"):
                            doc_text = policy["document"]
                            st.write(doc_text[:500] + "..." if len(doc_text) > 500 else doc_text)
                            source = policy.get("metadata", {}).get("source_path", "Unknown")
                            st.caption(f"Source: {Path(source).name}")
                else:
                    st.info("No relevant policies found in the knowledge base.")
                
                # Generate review report
                if st.button("Generate Review Report", key="generate_report_test"):
                    with st.spinner("Generating comprehensive review report..."):
                        # Get fraud probability and risk bucket from explanation
                        if "explanation" in st.session_state:
                            fraud_prob = st.session_state["explanation"]["probability"]
                            risk_bucket = classify_risk_bucket(fraud_prob)
                            
                            shap_summary = None
                            top_features = get_top_features(
                                st.session_state["explanation"],
                                feature_names=st.session_state.get("feature_names", []),
                                top_k=10
                            )
                            if top_features:
                                shap_summary = "\n".join([
                                    f"- {feat}: {val:.4f}" for feat, val in top_features
                                ])
                        else:
                            # Fallback: compute from transaction if explanation not available
                            fraud_prob = get_fraud_probabilities(model, transaction.values.reshape(1, -1))[0]
                            risk_bucket = classify_risk_bucket(fraud_prob)
                            shap_summary = None
                        
                        report = generate_review_report(
                            transaction_features=transaction.to_dict(),
                            fraud_probability=fraud_prob,
                            risk_bucket=risk_bucket,
                            shap_summary=shap_summary,
                            similar_cases_summary=st.session_state.get("rag_cases_summary"),
                            policies_summary=st.session_state.get("rag_policies_summary"),
                            human_decision=None,
                            reviewer_notes=None
                        )
                        st.session_state["review_report"] = report
                
                # Display generated report
                if "review_report" in st.session_state and st.session_state.get("current_transaction_idx") == transaction_idx:
                    st.divider()
                    st.subheader("Generated Review Report")
                    st.text_area(
                        "Report",
                        value=st.session_state["review_report"],
                        height=400,
                        key="report_display_test"
                    )
                    st.download_button(
                        label="Download Report",
                        data=st.session_state["review_report"],
                        file_name=f"fraud_review_report_txn_{transaction_idx}.txt",
                        mime="text/plain",
                        key="download_report_test"
                    )

    # Global Feature Importance (if test data is loaded)
    if "test_data" in st.session_state and len(st.session_state["test_data"]) > 0:
        st.divider()
        st.subheader("Global Feature Importance")
        st.write("Average SHAP values across all loaded transactions show which features are most important overall.")
        
        if st.button("Compute Global Feature Importance"):
            with st.spinner("Computing SHAP values for all loaded transactions (this may take a moment)..."):
                test_data = st.session_state["test_data"]
                feature_names = list(test_data.columns)
                
                # Use entire loaded dataset (not just 100 samples) to include fraud cases
                shap_values, _ = compute_shap_values(
                    model,
                    test_data.values,
                    cache_key=f"global_{len(test_data)}",
                )
                
                # Get feature importance summary
                importance_summary = get_feature_importance_summary(
                    shap_values,
                    feature_names=feature_names,
                )
                
                # Display top features
                st.write(f"**Top 20 Most Important Features (based on {len(test_data)} transactions):**")
                importance_df = pd.DataFrame(
                    importance_summary[:20],
                    columns=["Feature", "Mean |SHAP Value|"]
                )
                st.dataframe(importance_df, width='stretch')
                
                # Plot
                fig, ax = plt.subplots(figsize=(10, 8))
                top_20 = importance_summary[:20]
                features = [f[0] for f in top_20]
                values = [f[1] for f in top_20]
                
                ax.barh(range(len(features)), values)
                ax.set_yticks(range(len(features)))
                ax.set_yticklabels(features)
                ax.set_xlabel("Mean |SHAP Value|")
                ax.set_title("Global Feature Importance (Top 20)")
                ax.invert_yaxis()
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    st.divider()

    # Option 2: Upload custom CSV (for testing with external data)
    st.subheader("Option 2: Upload Custom CSV")
    st.write(
        "Upload your own transaction data (must match creditcard.csv schema: "
        "Time, V1-V28, Amount columns)."
    )
    
    uploaded_file = st.file_uploader(
        "Upload a CSV of transactions",
        type=["csv"],
    )

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Sample of uploaded data:")
        st.dataframe(df.head())

        if "Class" in df.columns:
            features = df.drop(columns=["Class"])
        else:
            features = df

        # Validate that required columns exist
        required_cols = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
        missing_cols = [col for col in required_cols if col not in features.columns]
        
        if missing_cols:
            st.error(
                f"Missing required columns: {missing_cols}. "
                "Please ensure your CSV matches the creditcard.csv schema."
            )
        else:
            # Get probabilities and predictions
            probabilities = get_fraud_probabilities(model, features.values)
            predictions = score_transactions(model, features.values, use_optimal_threshold=True)
            risk_buckets = classify_risk_bucket(probabilities)
            
            # Compute uncertainty scores (if enabled)
            from app.config import uncertainty_config
            uncertainty_scores = None
            if uncertainty_config.enabled:
                uncertainty_scores = get_uncertainty_score(
                    probabilities,
                    method=uncertainty_config.method
                )
            
            df_scores = df.copy()
            df_scores["fraud_probability"] = probabilities
            df_scores["fraud_prediction"] = predictions
            df_scores["risk_bucket"] = risk_buckets
            if uncertainty_scores is not None:
                df_scores["uncertainty"] = uncertainty_scores
            df_scores = df_scores.sort_values("fraud_probability", ascending=False)
            
            st.write("Scored transactions (sorted by fraud probability):")
            st.dataframe(df_scores.head(20))
            
            st.write(f"\n**Statistics:**")
            st.write(f"- Mean fraud probability: {probabilities.mean():.4f}")
            st.write(f"- Max fraud probability: {probabilities.max():.4f}")
            st.write(f"- Transactions flagged as fraud: {predictions.sum()}")
            st.write(f"- Low risk transactions: {(risk_buckets == 'LOW').sum()}")
            st.write(f"- Medium risk transactions: {(risk_buckets == 'MEDIUM').sum()}")
            st.write(f"- High risk transactions: {(risk_buckets == 'HIGH').sum()}")
            if uncertainty_scores is not None:
                st.write(f"- Mean uncertainty: {uncertainty_scores.mean():.4f}")
                st.write(f"- High uncertainty transactions (>0.5): {(uncertainty_scores > 0.5).sum()}")
            if uncertainty_scores is not None:
                st.write(f"- Mean uncertainty: {uncertainty_scores.mean():.4f}")
                st.write(f"- High uncertainty transactions (>0.5): {(uncertainty_scores > 0.5).sum()}")
            
            # Store in session state for explanation
            st.session_state["uploaded_data"] = features
            st.session_state["uploaded_probabilities"] = probabilities
            st.session_state["uploaded_predictions"] = predictions

    # Explain uploaded transaction
    if "uploaded_data" in st.session_state:
        st.subheader("Explain Uploaded Transaction")
        transaction_idx_upload = st.selectbox(
            "Select transaction index",
            range(len(st.session_state["uploaded_data"])),
            key="upload_idx",
            format_func=lambda x: f"Transaction {x} - Prob: {st.session_state['uploaded_probabilities'][x]:.4f}, "
                                  f"Predicted: {'Fraud' if st.session_state['uploaded_predictions'][x] == 1 else 'Legitimate'}"
        )
        
        # Clear RAG context if transaction changed
        if st.session_state.get("current_transaction_idx_upload") != transaction_idx_upload:
            # Clear old RAG data when switching transactions
            if "rag_similar_cases_upload" in st.session_state:
                del st.session_state["rag_similar_cases_upload"]
            if "rag_relevant_policies_upload" in st.session_state:
                del st.session_state["rag_relevant_policies_upload"]
            if "rag_cases_summary_upload" in st.session_state:
                del st.session_state["rag_cases_summary_upload"]
            if "rag_policies_summary_upload" in st.session_state:
                del st.session_state["rag_policies_summary_upload"]
            if "mcp_enriched_data_upload" in st.session_state:
                del st.session_state["mcp_enriched_data_upload"]
            if "review_report_upload" in st.session_state:
                del st.session_state["review_report_upload"]
        
        if st.button("Explain Transaction", key="explain_upload"):
            with st.spinner("Computing SHAP values..."):
                transaction = st.session_state["uploaded_data"].iloc[transaction_idx_upload]
                feature_names = list(st.session_state["uploaded_data"].columns)
                
                # Use full test dataset as background for proper SHAP baseline
                # (not the biased sample, which has high fraud rate)
                # If test data is available, use it; otherwise fall back to uploaded data
                background_data = (
                    st.session_state.get("test_data_full", st.session_state.get("test_data"))
                    if "test_data" in st.session_state or "test_data_full" in st.session_state
                    else st.session_state["uploaded_data"]
                )
                
                explanation = explain_transaction(
                    model,
                    transaction,
                    feature_names=feature_names,
                    X_background=background_data,
                    top_k=15,
                )
                
                # Store explanation in session state so it persists across reruns
                st.session_state["current_explanation_upload"] = explanation
                st.session_state["current_transaction_upload"] = transaction.to_dict()
                st.session_state["current_transaction_idx_upload"] = transaction_idx_upload
                st.session_state["current_feature_names_upload"] = feature_names
        
        # Display explanation if available (persists across reruns)
        if "current_explanation_upload" in st.session_state and st.session_state.get("current_transaction_idx_upload") == transaction_idx_upload:
            explanation = st.session_state["current_explanation_upload"]
            transaction = pd.Series(st.session_state["current_transaction_upload"])
            feature_names = st.session_state["current_feature_names_upload"]
            
            # Display transaction details
            st.write("**Transaction Details:**")
            # Show key interpretable features first
            interpretable_features = {}
            other_features = {}
            for feat_name in feature_names:
                value = transaction[feat_name]
                if feat_name in ["Time", "Amount"]:
                    interpretable_features[feat_name] = value
                elif feat_name.startswith("V"):
                    other_features[feat_name] = value
            
            # Display interpretable features in a nice format
            if interpretable_features:
                col1, col2 = st.columns(len(interpretable_features))
                for idx, (feat, val) in enumerate(interpretable_features.items()):
                    with col1 if idx == 0 else col2:
                        if feat == "Time":
                            # Convert time to readable format (hours)
                            hours = val % 24
                            st.metric(feat, f"{hours:.0f}:00")
                        else:
                            st.metric(feat, f"${val:.2f}" if feat == "Amount" else f"{val:.2f}")
            
            # Show all features in an expandable section
            with st.expander("View All Transaction Features"):
                all_features_df = pd.DataFrame([
                    {"Feature": feat, "Value": transaction[feat]}
                    for feat in feature_names
                ])
                st.dataframe(all_features_df, width='stretch')
            
            st.divider()
            
            # Display transaction details
            st.write("**Transaction Details:**")
            # Show key interpretable features first
            interpretable_features = {}
            for feat_name in feature_names:
                value = transaction[feat_name]
                if feat_name in ["Time", "Amount"]:
                    interpretable_features[feat_name] = value
            
            # Display interpretable features in a nice format
            if interpretable_features:
                col1, col2 = st.columns(len(interpretable_features))
                for idx, (feat, val) in enumerate(interpretable_features.items()):
                    with col1 if idx == 0 else col2:
                        if feat == "Time":
                            # Convert time to readable format (hours)
                            hours = val % 24
                            st.metric(feat, f"{hours:.0f}:00")
                        else:
                            st.metric(feat, f"${val:.2f}" if feat == "Amount" else f"{val:.2f}")
            
            # Show all features in an expandable section
            with st.expander("View All Transaction Features"):
                all_features_df = pd.DataFrame([
                    {"Feature": feat, "Value": transaction[feat]}
                    for feat in feature_names
                ])
                st.dataframe(all_features_df, width='stretch')
            
            st.divider()
            
            # Display explanation
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Prediction:**")
                st.write(f"- Fraud Probability: {explanation['probability']:.4f}")
                st.write(f"- Prediction: {'Fraud' if explanation['prediction'] == 1 else 'Legitimate'}")
                st.write(f"- Risk Bucket: {classify_risk_bucket(explanation['probability'])}")
                
                # Show uncertainty if enabled
                from app.config import uncertainty_config
                if uncertainty_config.enabled:
                    uncertainty = get_uncertainty_score(
                        np.array([explanation['probability']]),
                        method=uncertainty_config.method
                    )[0]
                    uncertainty_level = 'High' if uncertainty > 0.5 else 'Low' if uncertainty < 0.3 else 'Medium'
                    st.write(f"- Uncertainty: {uncertainty:.4f} ({uncertainty_level})")
            
            st.write("**Top Contributing Features:**")
            top_features_df = pd.DataFrame(
                explanation["top_features"],
                columns=["Feature", "SHAP Value"]
            )
            top_features_df["Contribution"] = top_features_df["SHAP Value"].apply(
                lambda x: "Increases fraud risk" if x > 0 else "Decreases fraud risk"
            )
            st.dataframe(top_features_df, width='stretch')
            
            # SHAP visualization (replicating working global feature importance pattern)
            st.write("**SHAP Feature Contribution Plot:**")
            
            # Show SHAP value statistics
            shap_values_single = explanation["shap_values"]
            base_value = explanation.get("base_value", 0.0)
            probability = explanation["probability"]
            non_zero_count = np.count_nonzero(shap_values_single)
            total_features = len(shap_values_single)
            shap_sum = shap_values_single.sum()
            expected_prob = base_value + shap_sum
            diff = abs(probability - expected_prob)
            
            st.caption(
                f"SHAP Statistics: {non_zero_count}/{total_features} features have non-zero contributions "
                f"({non_zero_count/total_features*100:.1f}%). "
                f"Base value: {base_value:.4f}, Sum of SHAP: {shap_sum:.4f}, "
                f"Expected prob: {expected_prob:.4f}, Actual prob: {probability:.4f} "
                f"(diff: {diff:.4f})"
            )
            
            # Explain what base_value means when all SHAP are zero
            if non_zero_count == 0:
                st.info(
                    f"All SHAP values are zero. This means the transaction's features don't deviate "
                    f"from the model's baseline expectation (base_value = {base_value:.4f}). "
                    f"The high probability comes entirely from the base_value, which represents "
                    f"the average prediction across the background dataset."
                )
            
            # Use bar plot as primary visualization (same pattern as global feature importance)
            # Filter out zero values before plotting
            non_zero_mask = shap_values_single != 0
            non_zero_indices = np.where(non_zero_mask)[0]
            
            if len(non_zero_indices) > 0:
                # Get top K non-zero values
                top_k = min(15, len(non_zero_indices))
                non_zero_shap = shap_values_single[non_zero_indices]
                top_local_indices = np.argsort(np.abs(non_zero_shap))[::-1][:top_k]
                top_indices = non_zero_indices[top_local_indices]
                top_shap = shap_values_single[top_indices]
                top_feat_names = [feature_names[i] for i in top_indices]
                
                fig, ax = plt.subplots(figsize=(10, 6))
                colors = ['red' if v > 0 else 'blue' for v in top_shap]
                ax.barh(range(len(top_shap)), top_shap, color=colors)
                ax.set_yticks(range(len(top_shap)))
                ax.set_yticklabels(top_feat_names)
                ax.set_xlabel("SHAP Value (contribution to fraud probability)")
                ax.set_title(f"Top Contributing Features ({len(top_shap)} non-zero features)")
                ax.axvline(x=0, color='black', linestyle='--', linewidth=0.5)
                ax.invert_yaxis()  # Match global feature importance pattern
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("All SHAP values are zero. No features contribute to this prediction.")
            
            # RAG Context Retrieval for uploaded transaction
            st.divider()
            st.subheader("Retrieve Context for Review")
            st.write(
                "Get relevant policies, guidelines, and similar cases to help with fraud review decision."
            )
            
            # Show search method info
            from app.config import rag_search_config, rag_rerank_config, rag_multiquery_config
            search_method_display = {
                "semantic": "Semantic (Vector) Search",
                "keyword": "Keyword (BM25) Search",
                "hybrid": f"Hybrid Search ({'RRF' if rag_search_config.use_rrf else f'Weighted (α={rag_search_config.hybrid_alpha})'})"
            }
            method_text = search_method_display.get(rag_search_config.search_method, rag_search_config.search_method)
            
            # Add re-ranking and multi-query info
            if rag_multiquery_config.enabled:
                method_text += f" + Multi-query ({rag_multiquery_config.n_query_variations} variations)"
            if rag_rerank_config.enabled:
                method_text += f" + Re-ranking ({rag_rerank_config.method})"
            
            st.caption(f"Search Method: {method_text}")
            
            if st.button("Retrieve Context", key="retrieve_context_upload"):
                with st.spinner("Retrieving relevant context from knowledge base..."):
                    # Get transaction features as dictionary
                    transaction_features = {}
                    for feat_name in feature_names:
                        transaction_features[feat_name] = transaction[feat_name]
                    
                    # Get fraud probability and risk bucket
                    fraud_prob = explanation["probability"]
                    risk_bucket = classify_risk_bucket(fraud_prob)
                    
                    # Query for similar cases
                    similar_cases = query_similar_cases(
                        transaction_features,
                        fraud_prob,
                        n=5
                    )
                    
                    # Query for relevant policies
                    relevant_policies = query_relevant_policies(
                        fraud_prob,
                        risk_bucket,
                        n=3
                    )
                    
                    # Store results in session state so they persist
                    # Also update current_transaction_idx_upload to ensure data is associated with correct transaction
                    st.session_state["current_transaction_idx_upload"] = transaction_idx_upload
                    st.session_state["rag_similar_cases_upload"] = similar_cases
                    st.session_state["rag_relevant_policies_upload"] = relevant_policies
                    
                    # Generate LangChain summaries
                    with st.spinner("Generating intelligent summaries..."):
                        cases_summary = summarize_retrieved_documents(
                            f"Transaction with fraud probability {fraud_prob:.4f}",
                            similar_cases,
                            doc_type="cases"
                        )
                        policies_summary = summarize_retrieved_documents(
                            f"{risk_bucket} risk transaction with fraud probability {fraud_prob:.4f}",
                            relevant_policies,
                            doc_type="policies"
                        )
                        st.session_state["rag_cases_summary_upload"] = cases_summary
                        st.session_state["rag_policies_summary_upload"] = policies_summary
                    
                    # Enrich with MCP external data
                    with st.spinner("Enriching with external data..."):
                        mcp_client = get_mcp_client()
                        enriched_data = mcp_client.enrich_transaction(
                            transaction.to_dict(),
                            transaction_id=f"TXN_UPLOAD_{transaction_idx_upload}"
                        )
                        st.session_state["mcp_enriched_data_upload"] = enriched_data
            
            # Display RAG results if available (persists across reruns)
            if "rag_similar_cases_upload" in st.session_state and st.session_state.get("current_transaction_idx_upload") == transaction_idx_upload:
                similar_cases = st.session_state["rag_similar_cases_upload"]
                relevant_policies = st.session_state.get("rag_relevant_policies_upload", [])
                
                # Display MCP enrichment if available
                if "mcp_enriched_data_upload" in st.session_state:
                    st.write("**External Data Enrichment (MCP):**")
                    mcp_client = get_mcp_client()
                    enrichment_summary = mcp_client.get_enrichment_summary(
                        st.session_state["mcp_enriched_data_upload"]
                    )
                    st.info(enrichment_summary)
                
                # Display LangChain summaries
                if "rag_cases_summary_upload" in st.session_state:
                    st.write("**Similar Cases Summary (AI-Generated):**")
                    st.write(st.session_state["rag_cases_summary_upload"])
                
                if "rag_policies_summary_upload" in st.session_state:
                    st.write("**Policy Guidelines Summary (AI-Generated):**")
                    st.write(st.session_state["rag_policies_summary_upload"])
                
                # Display detailed similar cases
                if similar_cases:
                    st.write("**Detailed Similar Fraud Cases and Patterns:**")
                    for idx, case in enumerate(similar_cases, 1):
                        with st.expander(f"Case {idx} (Relevance: {1 - case.get('distance', 0):.3f})"):
                            doc_text = case["document"]
                            st.write(doc_text[:500] + "..." if len(doc_text) > 500 else doc_text)
                            source = case.get("metadata", {}).get("source_path", "Unknown")
                            st.caption(f"Source: {Path(source).name}")
                else:
                    st.info("No similar cases found in the knowledge base.")
                
                # Display detailed relevant policies
                if relevant_policies:
                    st.write("**Detailed Relevant Policies and Guidelines:**")
                    for idx, policy in enumerate(relevant_policies, 1):
                        with st.expander(f"Policy {idx} (Relevance: {1 - policy.get('distance', 0):.3f})"):
                            doc_text = policy["document"]
                            st.write(doc_text[:500] + "..." if len(doc_text) > 500 else doc_text)
                            source = policy.get("metadata", {}).get("source_path", "Unknown")
                            st.caption(f"Source: {Path(source).name}")
                else:
                    st.info("No relevant policies found in the knowledge base.")
                
                # Generate review report
                if st.button("Generate Review Report", key="generate_report_upload"):
                    with st.spinner("Generating comprehensive review report..."):
                        # Get fraud probability and risk bucket from explanation
                        if "explanation_upload" in st.session_state:
                            fraud_prob = st.session_state["explanation_upload"]["probability"]
                            risk_bucket = classify_risk_bucket(fraud_prob)
                            
                            shap_summary = None
                            top_features = get_top_features(
                                st.session_state["explanation_upload"],
                                feature_names=st.session_state.get("feature_names_upload", []),
                                top_k=10
                            )
                            if top_features:
                                shap_summary = "\n".join([
                                    f"- {feat}: {val:.4f}" for feat, val in top_features
                                ])
                        else:
                            # Fallback: compute from transaction if explanation not available
                            fraud_prob = get_fraud_probabilities(model, transaction.values.reshape(1, -1))[0]
                            risk_bucket = classify_risk_bucket(fraud_prob)
                            shap_summary = None
                        
                        report = generate_review_report(
                            transaction_features=transaction.to_dict(),
                            fraud_probability=fraud_prob,
                            risk_bucket=risk_bucket,
                            shap_summary=shap_summary,
                            similar_cases_summary=st.session_state.get("rag_cases_summary_upload"),
                            policies_summary=st.session_state.get("rag_policies_summary_upload"),
                            human_decision=None,
                            reviewer_notes=None
                        )
                        st.session_state["review_report_upload"] = report
                
                # Display generated report
                if "review_report_upload" in st.session_state and st.session_state.get("current_transaction_idx_upload") == transaction_idx_upload:
                    st.divider()
                    st.subheader("Generated Review Report")
                    st.text_area(
                        "Report",
                        value=st.session_state["review_report_upload"],
                        height=400,
                        key="report_display_upload"
                    )
                    st.download_button(
                        label="Download Report",
                        data=st.session_state["review_report_upload"],
                        file_name=f"fraud_review_report_upload_{transaction_idx_upload}.txt",
                        mime="text/plain",
                        key="download_report_upload"
                    )
            
            # Human Review Interface
            if should_defer_to_human(explanation["probability"]) or st.button("Review Transaction", key="review_test"):
                st.divider()
                st.subheader("Human Review")
                st.write("Provide your decision on this transaction.")
                
                col1, col2 = st.columns(2)
                with col1:
                    approve = st.button("Approve Transaction", key="approve_test", type="primary")
                with col2:
                    block = st.button("Block Transaction", key="block_test", type="primary")
                
                reviewer_notes = st.text_area(
                    "Reviewer Notes (optional)",
                    key="notes_test",
                    placeholder="Add any notes about your decision..."
                )
                
                escalate = st.checkbox("Escalate to Senior Reviewer", key="escalate_test")
                
                if approve or block:
                    human_decision = 0 if approve else 1
                    
                    # Get transaction features as dictionary
                    transaction_features = {}
                    for feat_name in feature_names:
                        transaction_features[feat_name] = transaction[feat_name]
                    
                    # Save review
                    review_id = save_review(
                        transaction_features=transaction_features,
                        transaction_id=f"test_{transaction_idx}",
                        model_prediction=explanation["prediction"],
                        model_probability=explanation["probability"],
                        risk_bucket=classify_risk_bucket(explanation["probability"]),
                        human_decision=human_decision,
                        reviewer_notes=reviewer_notes if reviewer_notes else None,
                        escalated=escalate,
                    )
                    
                    decision_text = "approved" if approve else "blocked"
                    st.success(f"Transaction {decision_text}. Review saved (ID: {review_id})")


def render_review_queue_tab(model) -> None:
    """Render the review queue tab for MEDIUM risk transactions."""
    st.header("Review Queue")
    st.write("Transactions requiring human review (MEDIUM risk: 0.2 ≤ probability < 0.8)")
    
    # Load test data if available
    if "test_data" not in st.session_state:
        st.info("Please load test data in the 'Transaction Analysis' tab first.")
        return
    
    test_data = st.session_state["test_data"]
    test_probabilities = st.session_state["test_probabilities"]
    test_predictions = st.session_state["test_predictions"]
    
    # Filter for MEDIUM risk transactions
    medium_risk_mask = (test_probabilities >= 0.2) & (test_probabilities < 0.8)
    medium_risk_indices = np.where(medium_risk_mask)[0]
    
    if len(medium_risk_indices) == 0:
        st.info("No transactions currently in the review queue.")
        return
    
    st.write(f"**{len(medium_risk_indices)} transactions require review**")
    
    # Display queue
    queue_df = pd.DataFrame({
        "Index": medium_risk_indices,
        "Fraud Probability": test_probabilities[medium_risk_indices],
        "Model Prediction": ["Fraud" if p == 1 else "Legitimate" for p in test_predictions[medium_risk_indices]],
        "Risk Bucket": [classify_risk_bucket(p) for p in test_probabilities[medium_risk_indices]],
    })
    queue_df = queue_df.sort_values("Fraud Probability", ascending=False)
    
    st.dataframe(queue_df, width='stretch')
    
    # Allow selecting a transaction for review
    selected_idx = st.selectbox(
        "Select transaction to review",
        medium_risk_indices,
        format_func=lambda x: f"Transaction {x} - Prob: {test_probabilities[x]:.4f}"
    )
    
    if st.button("Review Selected Transaction"):
        st.session_state["review_queue_selected"] = selected_idx
        st.rerun()
    
    # If transaction selected, show review interface
    if "review_queue_selected" in st.session_state:
        review_idx = st.session_state["review_queue_selected"]
        transaction = test_data.iloc[review_idx]
        feature_names = list(test_data.columns)
        probability = test_probabilities[review_idx]
        prediction = test_predictions[review_idx]
        
        st.divider()
        st.subheader(f"Review Transaction {review_idx}")
        
        # Show transaction details
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Fraud Probability", f"{probability:.4f}")
            st.metric("Model Prediction", "Fraud" if prediction == 1 else "Legitimate")
        with col2:
            st.metric("Risk Bucket", classify_risk_bucket(probability))
            st.metric("Amount", f"${transaction.get('Amount', 0):.2f}")
        
        # Review decision
        col1, col2 = st.columns(2)
        with col1:
            approve = st.button("Approve", key="queue_approve", type="primary")
        with col2:
            block = st.button("Block", key="queue_block", type="primary")
        
        reviewer_notes = st.text_area("Reviewer Notes (optional)", key="queue_notes")
        escalate = st.checkbox("Escalate to Senior Reviewer", key="queue_escalate")
        
        if approve or block:
            human_decision = 0 if approve else 1
            
            # Get transaction features
            transaction_features = transaction.to_dict()
            
            # Save review
            review_id = save_review(
                transaction_features=transaction_features,
                transaction_id=f"queue_{review_idx}",
                model_prediction=int(prediction),
                model_probability=float(probability),
                risk_bucket=classify_risk_bucket(probability),
                human_decision=human_decision,
                reviewer_notes=reviewer_notes if reviewer_notes else None,
                escalated=escalate,
            )
            
            decision_text = "approved" if approve else "blocked"
            st.success(f"Transaction {decision_text}. Review saved (ID: {review_id})")
            
            # Remove from session state
            if "review_queue_selected" in st.session_state:
                del st.session_state["review_queue_selected"]


def render_active_learning_tab(model) -> None:
    """Render the Active Learning tab."""
    from app.main_streamlit_al_tab import render_active_learning_tab
    render_active_learning_tab(model)


def render_analytics_tab() -> None:
    """Render the analytics tab showing model-human agreement metrics."""
    st.header("Review Analytics")
    st.write("Model-human agreement statistics and review metrics")
    
    # Get statistics
    stats = get_review_statistics()
    agreement = get_agreement_rate()
    
    if stats['total_reviews'] == 0:
        st.info("No reviews have been submitted yet. Review some transactions to see analytics.")
        return
    
    # Display key metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Reviews", stats['total_reviews'])
    with col2:
        st.metric("Agreement Rate", f"{agreement['agreement_rate']:.1f}%")
    with col3:
        st.metric("Agreements", agreement['agreements'])
    with col4:
        st.metric("Disagreements", agreement['disagreements'])
    
    st.divider()
    
    # Reviews by risk bucket
    st.subheader("Reviews by Risk Bucket")
    if stats['reviews_by_risk_bucket']:
        bucket_df = pd.DataFrame(
            list(stats['reviews_by_risk_bucket'].items()),
            columns=["Risk Bucket", "Count"]
        )
        st.dataframe(bucket_df, width='stretch')
    
    # Reviews by decision
    st.subheader("Reviews by Human Decision")
    if stats['reviews_by_decision']:
        decision_df = pd.DataFrame(
            list(stats['reviews_by_decision'].items()),
            columns=["Decision", "Count"]
        )
        st.dataframe(decision_df, width='stretch')
    
    # Additional metrics
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Escalation Rate", f"{stats['escalation_rate']:.1f}%")
    with col2:
        st.metric("Average Fraud Probability", f"{stats['average_probability']:.4f}")
    
    st.divider()
    
    # Disagreement cases
    st.subheader("Recent Disagreements")
    disagreements = get_disagreement_cases(limit=10)
    if not disagreements.empty:
        st.dataframe(disagreements, width='stretch')
    else:
        st.info("No disagreements found. Model and human reviewers are in agreement!")
    
    # Active Learning Analytics
    st.divider()
    st.subheader("Active Learning Analytics")
    
    from app.human_feedback import get_al_statistics, get_active_learning_reviews
    
    al_stats = get_al_statistics()
    
    if al_stats['total_al_reviews'] > 0:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("AL Reviews", al_stats['total_al_reviews'])
        with col2:
            st.metric("AL % of Total", f"{(al_stats['total_al_reviews'] / stats['total_reviews'] * 100):.1f}%")
        with col3:
            st.metric("AL Avg Uncertainty", f"{al_stats['al_avg_uncertainty']:.4f}")
        with col4:
            st.metric("AL Agreement Rate", f"{al_stats['al_agreement_rate']:.1f}%")
        
        # Comparison: AL vs Non-AL
        if 'al_agreement_rate' in stats and 'non_al_agreement_rate' in stats:
            st.write("**AL vs Non-AL Comparison:**")
            comparison_df = pd.DataFrame({
                "Metric": ["Agreement Rate", "Total Reviews"],
                "Active Learning": [
                    f"{stats.get('al_agreement_rate', 0):.1f}%",
                    str(stats.get('al_reviews', 0))  # Convert to string for consistent type
                ],
                "Non-AL": [
                    f"{stats.get('non_al_agreement_rate', 0):.1f}%",
                    str(stats['total_reviews'] - stats.get('al_reviews', 0))  # Convert to string for consistent type
                ],
            })
            st.dataframe(comparison_df, width='stretch')
        
        # AL reviews by risk bucket
        if al_stats['al_by_risk_bucket']:
            st.write("**AL Reviews by Risk Bucket:**")
            al_bucket_df = pd.DataFrame(
                list(al_stats['al_by_risk_bucket'].items()),
                columns=["Risk Bucket", "Count"]
            )
            st.dataframe(al_bucket_df, width='stretch')
        
        # Recent AL reviews
        st.write("**Recent Active Learning Reviews:**")
        al_reviews = get_active_learning_reviews(limit=10)
        if not al_reviews.empty:
            display_al = al_reviews[['transaction_id', 'model_probability', 'uncertainty_score', 
                                     'risk_bucket', 'human_decision', 'timestamp']].copy()
            display_al['human_decision'] = display_al['human_decision'].map({0: 'Approve', 1: 'Block'})
            display_al.columns = ['Transaction ID', 'Probability', 'Uncertainty', 'Risk Bucket', 
                                 'Human Decision', 'Timestamp']
            st.dataframe(display_al, width='stretch')
    else:
        st.info("No Active Learning reviews yet. Review transactions from the Active Learning tab to see analytics here.")


if __name__ == "__main__":
    main()
