"""
Generate synthetic fraud and legitimate case summaries for RAG knowledge base.

This script creates natural language summaries of transaction cases from the
training data, ensuring diversity across:
- Transaction amounts (low, medium, high)
- Time patterns (day, night, unusual hours)
- Feature patterns (different V-feature combinations)
- Outcome (fraud vs legitimate)

The summaries are saved to rag_docs/processed/ for use in the RAG system.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import RAG_DOCS_PROCESSED_DIR, model_config
from app.data_pipeline import train_test_split_credit_card


def convert_time_to_hours(time_seconds: float) -> tuple[int, str]:
    """
    Convert time in seconds to hour of day and time category.
    
    Returns:
        (hour, category) where category is 'morning', 'afternoon', 'evening', 'night', 'unusual'
    """
    # Time is in seconds since first transaction
    # Convert to hour of day (0-23) by taking modulo 86400 (seconds in a day)
    hour = int((time_seconds % 86400) / 3600)
    
    if 6 <= hour < 12:
        category = "morning"
    elif 12 <= hour < 18:
        category = "afternoon"
    elif 18 <= hour < 22:
        category = "evening"
    elif 22 <= hour < 24 or 0 <= hour < 6:
        category = "night"
    else:
        category = "unusual"
    
    return hour, category


def categorize_amount(amount: float) -> str:
    """Categorize transaction amount."""
    if amount < 10:
        return "very_low"
    elif amount < 50:
        return "low"
    elif amount < 200:
        return "medium"
    elif amount < 1000:
        return "high"
    else:
        return "very_high"


def get_top_features(row: pd.Series, top_k: int = 5) -> list[tuple[str, float]]:
    """
    Get top K V-features by absolute value for a transaction.
    
    Returns list of (feature_name, value) tuples.
    """
    v_features = [f"V{i}" for i in range(1, 29)]
    feature_values = [(f, abs(row[f])) for f in v_features]
    feature_values.sort(key=lambda x: x[1], reverse=True)
    return feature_values[:top_k]


def generate_fraud_case_summary(
    case_id: int,
    row: pd.Series,
    hour: int,
    time_category: str,
    amount_category: str,
    top_features: list[tuple[str, float]],
    template_variant: int = 0,
) -> str:
    """Generate a natural language summary for a fraud case."""
    
    amount = row["Amount"]
    top_feat_str = ", ".join([f"{feat}={row[feat]:.2f}" for feat, _ in top_features[:3]])
    
    templates = [
        f"Fraud Case #{case_id}: Transaction of ${amount:.2f} at {hour:02d}:00 ({time_category}). "
        f"Showed anomalous patterns in {top_feat_str}. "
        f"Confirmed fraud - unauthorized card usage detected.",
        
        f"Case #{case_id} - Confirmed Fraud: ${amount:.2f} transaction during {time_category} hours. "
        f"Key indicators: {top_feat_str}. "
        f"Pattern matched known fraud characteristics. Transaction blocked.",
        
        f"Fraudulent Transaction #{case_id}: High-risk ${amount:.2f} payment at {hour:02d}:00. "
        f"Anomalous feature values detected ({top_feat_str}). "
        f"Cardholder confirmed unauthorized activity. Case closed as fraud.",
        
        f"Case #{case_id}: Suspicious ${amount:.2f} transaction at {time_category} time. "
        f"Feature analysis revealed unusual patterns: {top_feat_str}. "
        f"Investigation confirmed fraudulent use of stolen card details.",
        
        f"Fraud Case #{case_id}: ${amount:.2f} transaction flagged due to {amount_category} value "
        f"and {time_category} timing. Feature anomalies: {top_feat_str}. "
        f"Cardholder reported unauthorized charge. Confirmed fraud.",
    ]
    
    return templates[template_variant % len(templates)]


def generate_legitimate_case_summary(
    case_id: int,
    row: pd.Series,
    hour: int,
    time_category: str,
    amount_category: str,
    top_features: list[tuple[str, float]],
    template_variant: int = 0,
) -> str:
    """Generate a natural language summary for a legitimate case."""
    
    amount = row["Amount"]
    top_feat_str = ", ".join([f"{feat}={row[feat]:.2f}" for feat, _ in top_features[:3]])
    
    templates = [
        f"Legitimate Transaction #{case_id}: ${amount:.2f} payment at {hour:02d}:00 ({time_category}). "
        f"Feature values within normal range: {top_feat_str}. "
        f"Cardholder verified transaction. Approved.",
        
        f"Case #{case_id} - Verified Legitimate: ${amount:.2f} transaction during {time_category} hours. "
        f"Transaction characteristics: {top_feat_str}. "
        f"No anomalies detected. Transaction approved after verification.",
        
        f"Normal Transaction #{case_id}: ${amount:.2f} payment at {hour:02d}:00. "
        f"Feature patterns consistent with cardholder behavior ({top_feat_str}). "
        f"Transaction confirmed as legitimate purchase.",
        
        f"Case #{case_id}: ${amount:.2f} transaction at {time_category} time. "
        f"Feature analysis showed normal patterns: {top_feat_str}. "
        f"Cardholder confirmed authorized transaction. No action required.",
        
        f"Legitimate Case #{case_id}: ${amount:.2f} transaction with {amount_category} value "
        f"at {time_category} timing. Features: {top_feat_str}. "
        f"Transaction verified and approved. No fraud indicators present.",
    ]
    
    return templates[template_variant % len(templates)]


def sample_diverse_cases(
    df: pd.DataFrame,
    labels: pd.Series,
    n_fraud: int = 150,
    n_legitimate: int = 100,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Sample diverse cases ensuring variety across Amount, Time, and feature patterns.
    
    Strategy:
    1. Stratify by Amount ranges and Time categories
    2. Sample from each stratum to ensure diversity
    3. For fraud cases, prioritize high-probability patterns
    """
    np.random.seed(random_state)
    
    # Add derived columns
    df_with_meta = df.copy()
    df_with_meta["is_fraud"] = labels.values
    df_with_meta["hour"] = df_with_meta["Time"].apply(lambda t: convert_time_to_hours(t)[0])
    df_with_meta["time_category"] = df_with_meta["Time"].apply(lambda t: convert_time_to_hours(t)[1])
    df_with_meta["amount_category"] = df_with_meta["Amount"].apply(categorize_amount)
    
    sampled_cases = []
    
    # Sample fraud cases
    fraud_df = df_with_meta[df_with_meta["is_fraud"] == 1].copy()
    print(f"Total fraud cases available: {len(fraud_df)}")
    
    if len(fraud_df) > 0:
        # Stratify by amount and time to ensure diversity
        fraud_strata = []
        for amount_cat in ["very_low", "low", "medium", "high", "very_high"]:
            for time_cat in ["morning", "afternoon", "evening", "night", "unusual"]:
                stratum = fraud_df[
                    (fraud_df["amount_category"] == amount_cat) &
                    (fraud_df["time_category"] == time_cat)
                ]
                if len(stratum) > 0:
                    fraud_strata.append(stratum)
        
        # Sample from each stratum
        fraud_samples = []
        samples_per_stratum = max(1, n_fraud // max(len(fraud_strata), 1))
        
        for stratum in fraud_strata:
            n_sample = min(samples_per_stratum, len(stratum))
            if n_sample > 0:
                sampled = stratum.sample(n=n_sample, random_state=random_state)
                fraud_samples.append(sampled)
        
        # If we don't have enough, randomly sample more
        if len(fraud_samples) > 0:
            fraud_sampled = pd.concat(fraud_samples, ignore_index=True)
            if len(fraud_sampled) < n_fraud:
                remaining = n_fraud - len(fraud_sampled)
                additional = fraud_df[~fraud_df.index.isin(fraud_sampled.index)].sample(
                    n=min(remaining, len(fraud_df) - len(fraud_sampled)),
                    random_state=random_state
                )
                fraud_sampled = pd.concat([fraud_sampled, additional], ignore_index=True)
            
            fraud_sampled = fraud_sampled.head(n_fraud)
            fraud_sampled["case_type"] = "fraud"
            sampled_cases.append(fraud_sampled)
            print(f"Sampled {len(fraud_sampled)} diverse fraud cases")
    
    # Sample legitimate cases
    legit_df = df_with_meta[df_with_meta["is_fraud"] == 0].copy()
    print(f"Total legitimate cases available: {len(legit_df)}")
    
    if len(legit_df) > 0:
        # Stratify by amount and time for legitimate cases too
        legit_strata = []
        for amount_cat in ["very_low", "low", "medium", "high", "very_high"]:
            for time_cat in ["morning", "afternoon", "evening", "night", "unusual"]:
                stratum = legit_df[
                    (legit_df["amount_category"] == amount_cat) &
                    (legit_df["time_category"] == time_cat)
                ]
                if len(stratum) > 0:
                    legit_strata.append(stratum)
        
        # Sample from each stratum
        legit_samples = []
        samples_per_stratum = max(1, n_legitimate // max(len(legit_strata), 1))
        
        for stratum in legit_strata:
            n_sample = min(samples_per_stratum, len(stratum))
            if n_sample > 0:
                sampled = stratum.sample(n=n_sample, random_state=random_state)
                legit_samples.append(sampled)
        
        # If we don't have enough, randomly sample more
        if len(legit_samples) > 0:
            legit_sampled = pd.concat(legit_samples, ignore_index=True)
            if len(legit_sampled) < n_legitimate:
                remaining = n_legitimate - len(legit_sampled)
                additional = legit_df[~legit_df.index.isin(legit_sampled.index)].sample(
                    n=min(remaining, len(legit_df) - len(legit_sampled)),
                    random_state=random_state
                )
                legit_sampled = pd.concat([legit_sampled, additional], ignore_index=True)
            
            legit_sampled = legit_sampled.head(n_legitimate)
            legit_sampled["case_type"] = "legitimate"
            sampled_cases.append(legit_sampled)
            print(f"Sampled {len(legit_sampled)} diverse legitimate cases")
    
    if len(sampled_cases) == 0:
        return pd.DataFrame()
    
    result = pd.concat(sampled_cases, ignore_index=True)
    # Shuffle to mix fraud and legitimate cases
    result = result.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    return result


def generate_case_summaries(df: pd.DataFrame) -> list[str]:
    """Generate natural language summaries for all sampled cases."""
    summaries = []
    
    for idx, row in df.iterrows():
        case_id = idx + 1
        hour, time_category = convert_time_to_hours(row["Time"])
        amount_category = categorize_amount(row["Amount"])
        top_features = get_top_features(row, top_k=5)
        
        # Use different template variants to avoid repetition
        template_variant = idx % 5
        
        if row["case_type"] == "fraud":
            summary = generate_fraud_case_summary(
                case_id, row, hour, time_category, amount_category,
                top_features, template_variant
            )
        else:
            summary = generate_legitimate_case_summary(
                case_id, row, hour, time_category, amount_category,
                top_features, template_variant
            )
        
        summaries.append(summary)
    
    return summaries


def main() -> None:
    """Generate synthetic case summaries for RAG."""
    print("=" * 60)
    print("Generating Synthetic Case Summaries for RAG")
    print("=" * 60)
    
    # Load training data
    print("\nLoading training data...")
    X_train, _, y_train, _ = train_test_split_credit_card()
    print(f"Training set size: {len(X_train)}")
    print(f"Fraud cases in training: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
    print(f"Legitimate cases in training: {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.2f}%)")
    
    # Sample diverse cases
    print("\nSampling diverse cases...")
    sampled_df = sample_diverse_cases(
        X_train,
        y_train,
        n_fraud=150,
        n_legitimate=100,
        random_state=model_config.random_state,
    )
    
    if len(sampled_df) == 0:
        print("ERROR: No cases sampled. Check your data.")
        return
    
    print(f"\nTotal cases sampled: {len(sampled_df)}")
    print(f"  - Fraud cases: {(sampled_df['case_type'] == 'fraud').sum()}")
    print(f"  - Legitimate cases: {(sampled_df['case_type'] == 'legitimate').sum()}")
    
    # Generate summaries
    print("\nGenerating case summaries...")
    summaries = generate_case_summaries(sampled_df)
    
    # Save to file
    RAG_DOCS_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_file = RAG_DOCS_PROCESSED_DIR / "fraud_cases.txt"
    
    with open(output_file, "w", encoding="utf-8") as f:
        for summary in summaries:
            f.write(summary + "\n\n")
    
    print(f"\nSaved {len(summaries)} case summaries to: {output_file}")
    print("\nNext step: Run 'python -m scripts.prepare_rag_data' to process for RAG.")


if __name__ == "__main__":
    main()
