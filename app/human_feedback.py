"""
Human feedback and review system for fraud detection.

This module provides:
- SQLite database for storing human reviewer decisions
- Functions to save reviews and analyze model-human agreement
- Analytics for review statistics and disagreement cases
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .config import DATA_DIR


# Database path
FEEDBACK_DB_PATH = DATA_DIR / "human_feedback.db"


def init_feedback_database() -> None:
    """
    Initialize the SQLite database for storing human reviews.
    Creates the database and tables if they don't exist.
    """
    FEEDBACK_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    cursor = conn.cursor()
    
    # Create reviews table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_id TEXT,
            transaction_features TEXT,  -- JSON string
            model_prediction INTEGER,   -- 0=legitimate, 1=fraud
            model_probability REAL,     -- Fraud probability from model
            risk_bucket TEXT,           -- LOW, MEDIUM, HIGH
            human_decision INTEGER,     -- 0=approve, 1=block
            reviewer_notes TEXT,
            escalated BOOLEAN DEFAULT 0,
            selected_by_active_learning BOOLEAN DEFAULT 0,  -- Track if selected by active learning
            uncertainty_score REAL,     -- Uncertainty score at time of selection
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Add columns if they don't exist (for existing databases)
    try:
        cursor.execute("ALTER TABLE reviews ADD COLUMN selected_by_active_learning BOOLEAN DEFAULT 0")
    except sqlite3.OperationalError:
        pass  # Column already exists
    
    try:
        cursor.execute("ALTER TABLE reviews ADD COLUMN uncertainty_score REAL")
    except sqlite3.OperationalError:
        pass  # Column already exists
    
    # Create index for faster queries
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_timestamp ON reviews(timestamp)
    """)
    
    conn.commit()
    conn.close()


def save_review(
    transaction_features: Dict,
    transaction_id: Optional[str],
    model_prediction: int,
    model_probability: float,
    risk_bucket: str,
    human_decision: int,
    reviewer_notes: Optional[str] = None,
    escalated: bool = False,
    selected_by_active_learning: bool = False,
    uncertainty_score: Optional[float] = None,
) -> int:
    """
    Save a human review decision to the database.
    
    Parameters
    ----------
    transaction_features:
        Dictionary of transaction features (Amount, Time, V1-V28, etc.)
    transaction_id:
        Optional unique identifier for the transaction
    model_prediction:
        Model's prediction (0=legitimate, 1=fraud)
    model_probability:
        Model's fraud probability (0.0-1.0)
    risk_bucket:
        Risk classification (LOW, MEDIUM, HIGH)
    human_decision:
        Human reviewer's decision (0=approve, 1=block)
    reviewer_notes:
        Optional notes from the reviewer
    escalated:
        Whether the case was escalated to a senior reviewer
    
    Returns
    -------
    int:
        The ID of the saved review record
    """
    # Ensure database exists
    init_feedback_database()
    
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    cursor = conn.cursor()
    
    # Convert transaction features to JSON
    features_json = json.dumps(transaction_features)
    
    # Generate transaction_id if not provided
    if transaction_id is None:
        # Use hash of features as ID
        import hashlib
        features_str = json.dumps(transaction_features, sort_keys=True)
        transaction_id = hashlib.md5(features_str.encode()).hexdigest()[:16]
    
    cursor.execute("""
        INSERT INTO reviews (
            transaction_id, transaction_features, model_prediction,
            model_probability, risk_bucket, human_decision,
            reviewer_notes, escalated, selected_by_active_learning,
            uncertainty_score, timestamp
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        transaction_id,
        features_json,
        model_prediction,
        model_probability,
        risk_bucket,
        human_decision,
        reviewer_notes,
        1 if escalated else 0,
        1 if selected_by_active_learning else 0,
        uncertainty_score,
        datetime.now().isoformat(),
    ))
    
    review_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    return review_id


def get_agreement_rate() -> Dict[str, float]:
    """
    Calculate the agreement rate between model and human reviewers.
    
    Returns
    -------
    Dict[str, float]:
        Dictionary with:
        - 'agreement_rate': Overall agreement percentage
        - 'total_reviews': Total number of reviews
        - 'agreements': Number of agreements
        - 'disagreements': Number of disagreements
    """
    init_feedback_database()
    
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    
    # Query for agreement statistics
    df = pd.read_sql_query("""
        SELECT 
            model_prediction,
            human_decision,
            COUNT(*) as count
        FROM reviews
        GROUP BY model_prediction, human_decision
    """, conn)
    
    conn.close()
    
    if df.empty:
        return {
            'agreement_rate': 0.0,
            'total_reviews': 0,
            'agreements': 0,
            'disagreements': 0,
        }
    
    # Calculate agreements (model_prediction == human_decision)
    total = df['count'].sum()
    agreements = df[
        (df['model_prediction'] == 0) & (df['human_decision'] == 0) |
        (df['model_prediction'] == 1) & (df['human_decision'] == 1)
    ]['count'].sum()
    
    disagreements = total - agreements
    agreement_rate = (agreements / total * 100) if total > 0 else 0.0
    
    return {
        'agreement_rate': agreement_rate,
        'total_reviews': int(total),
        'agreements': int(agreements),
        'disagreements': int(disagreements),
    }


def get_disagreement_cases(limit: int = 10) -> pd.DataFrame:
    """
    Get cases where model and human reviewers disagreed.
    
    Parameters
    ----------
    limit:
        Maximum number of cases to return
    
    Returns
    -------
    pd.DataFrame:
        DataFrame with disagreement cases, including:
        - transaction_id
        - model_prediction
        - human_decision
        - model_probability
        - risk_bucket
        - reviewer_notes
        - timestamp
    """
    init_feedback_database()
    
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    
    df = pd.read_sql_query("""
        SELECT 
            id,
            transaction_id,
            model_prediction,
            model_probability,
            risk_bucket,
            human_decision,
            reviewer_notes,
            escalated,
            timestamp
        FROM reviews
        WHERE model_prediction != human_decision
        ORDER BY timestamp DESC
        LIMIT ?
    """, conn, params=(limit,))
    
    conn.close()
    
    return df


def get_review_statistics() -> Dict:
    """
    Get comprehensive review statistics.
    
    Returns
    -------
    Dict:
        Dictionary with various statistics:
        - agreement_rate: Model-human agreement percentage
        - total_reviews: Total number of reviews
        - reviews_by_risk_bucket: Count of reviews by risk bucket
        - reviews_by_decision: Count of approve/block decisions
        - escalation_rate: Percentage of escalated cases
        - average_probability: Average fraud probability reviewed
    """
    init_feedback_database()
    
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    
    # Overall statistics
    stats = {}
    
    # Total reviews
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM reviews")
    stats['total_reviews'] = cursor.fetchone()[0]
    
    if stats['total_reviews'] == 0:
        conn.close()
        return {
            'agreement_rate': 0.0,
            'total_reviews': 0,
            'reviews_by_risk_bucket': {},
            'reviews_by_decision': {},
            'escalation_rate': 0.0,
            'average_probability': 0.0,
        }
    
    # Agreement rate
    agreement_data = get_agreement_rate()
    stats.update(agreement_data)
    
    # Reviews by risk bucket
    df_bucket = pd.read_sql_query("""
        SELECT risk_bucket, COUNT(*) as count
        FROM reviews
        GROUP BY risk_bucket
    """, conn)
    stats['reviews_by_risk_bucket'] = dict(zip(df_bucket['risk_bucket'], df_bucket['count']))
    
    # Reviews by human decision
    df_decision = pd.read_sql_query("""
        SELECT 
            CASE 
                WHEN human_decision = 0 THEN 'Approve'
                WHEN human_decision = 1 THEN 'Block'
            END as decision,
            COUNT(*) as count
        FROM reviews
        GROUP BY human_decision
    """, conn)
    stats['reviews_by_decision'] = dict(zip(df_decision['decision'], df_decision['count']))
    
    # Escalation rate
    cursor.execute("SELECT COUNT(*) FROM reviews WHERE escalated = 1")
    escalated_count = cursor.fetchone()[0]
    stats['escalation_rate'] = (escalated_count / stats['total_reviews'] * 100) if stats['total_reviews'] > 0 else 0.0
    
    # Average probability
    cursor.execute("SELECT AVG(model_probability) FROM reviews")
    avg_prob = cursor.fetchone()[0]
    stats['average_probability'] = float(avg_prob) if avg_prob else 0.0
    
    # Active Learning statistics
    try:
        cursor.execute("SELECT COUNT(*) FROM reviews WHERE selected_by_active_learning = 1")
        al_count = cursor.fetchone()[0]
        stats['al_reviews'] = al_count
        stats['al_percentage'] = (al_count / stats['total_reviews'] * 100) if stats['total_reviews'] > 0 else 0.0
        
        # Average uncertainty score for AL reviews
        cursor.execute("SELECT AVG(uncertainty_score) FROM reviews WHERE selected_by_active_learning = 1 AND uncertainty_score IS NOT NULL")
        avg_uncertainty = cursor.fetchone()[0]
        stats['al_avg_uncertainty'] = float(avg_uncertainty) if avg_uncertainty else 0.0
        
        # Agreement rate for AL vs non-AL reviews
        if al_count > 0:
            al_agreement_df = pd.read_sql_query("""
                SELECT 
                    model_prediction,
                    human_decision,
                    COUNT(*) as count
                FROM reviews
                WHERE selected_by_active_learning = 1
                GROUP BY model_prediction, human_decision
            """, conn)
            if not al_agreement_df.empty:
                al_total = al_agreement_df['count'].sum()
                al_agreements = al_agreement_df[
                    ((al_agreement_df['model_prediction'] == 0) & (al_agreement_df['human_decision'] == 0)) |
                    ((al_agreement_df['model_prediction'] == 1) & (al_agreement_df['human_decision'] == 1))
                ]['count'].sum()
                stats['al_agreement_rate'] = (al_agreements / al_total * 100) if al_total > 0 else 0.0
            else:
                stats['al_agreement_rate'] = 0.0
        else:
            stats['al_agreement_rate'] = 0.0
        
        # Non-AL agreement rate for comparison
        non_al_count = stats['total_reviews'] - al_count
        if non_al_count > 0:
            non_al_agreement_df = pd.read_sql_query("""
                SELECT 
                    model_prediction,
                    human_decision,
                    COUNT(*) as count
                FROM reviews
                WHERE selected_by_active_learning = 0 OR selected_by_active_learning IS NULL
                GROUP BY model_prediction, human_decision
            """, conn)
            if not non_al_agreement_df.empty:
                non_al_total = non_al_agreement_df['count'].sum()
                non_al_agreements = non_al_agreement_df[
                    ((non_al_agreement_df['model_prediction'] == 0) & (non_al_agreement_df['human_decision'] == 0)) |
                    ((non_al_agreement_df['model_prediction'] == 1) & (non_al_agreement_df['human_decision'] == 1))
                ]['count'].sum()
                stats['non_al_agreement_rate'] = (non_al_agreements / non_al_total * 100) if non_al_total > 0 else 0.0
            else:
                stats['non_al_agreement_rate'] = 0.0
        else:
            stats['non_al_agreement_rate'] = 0.0
    except sqlite3.OperationalError:
        # Columns don't exist (old database schema)
        stats['al_reviews'] = 0
        stats['al_percentage'] = 0.0
        stats['al_avg_uncertainty'] = 0.0
        stats['al_agreement_rate'] = 0.0
        stats['non_al_agreement_rate'] = 0.0
    
    conn.close()
    
    return stats


def get_review_queue(risk_bucket: Optional[str] = None, limit: int = 50) -> pd.DataFrame:
    """
    Get transactions that need human review (typically MEDIUM risk).
    
    Parameters
    ----------
    risk_bucket:
        Filter by risk bucket (LOW, MEDIUM, HIGH). If None, returns all.
    limit:
        Maximum number of transactions to return
    
    Returns
    -------
    pd.DataFrame:
        DataFrame with transactions needing review
    """
    init_feedback_database()
    
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    
    if risk_bucket:
        query = """
            SELECT 
                id,
                transaction_id,
                model_prediction,
                model_probability,
                risk_bucket,
                timestamp
            FROM reviews
            WHERE risk_bucket = ?
            ORDER BY timestamp DESC
            LIMIT ?
        """
        df = pd.read_sql_query(query, conn, params=(risk_bucket, limit))
    else:
        query = """
            SELECT 
                id,
                transaction_id,
                model_prediction,
                model_probability,
                risk_bucket,
                timestamp
            FROM reviews
            ORDER BY timestamp DESC
            LIMIT ?
        """
        df = pd.read_sql_query(query, conn, params=(limit,))
    
    conn.close()
    
    return df


def get_active_learning_reviews(limit: int = 100) -> pd.DataFrame:
    """
    Get reviews that were selected by active learning.
    
    Parameters
    ----------
    limit:
        Maximum number of reviews to return
    
    Returns
    -------
    pd.DataFrame:
        DataFrame with AL-selected reviews
    """
    init_feedback_database()
    
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    
    try:
        query = """
            SELECT 
                id,
                transaction_id,
                model_prediction,
                model_probability,
                risk_bucket,
                human_decision,
                reviewer_notes,
                uncertainty_score,
                timestamp
            FROM reviews
            WHERE selected_by_active_learning = 1
            ORDER BY timestamp DESC
            LIMIT ?
        """
        df = pd.read_sql_query(query, conn, params=(limit,))
    except sqlite3.OperationalError:
        # Column doesn't exist (old schema)
        df = pd.DataFrame()
    
    conn.close()
    
    return df


def get_al_statistics() -> Dict:
    """
    Get statistics specific to Active Learning reviews.
    
    Returns
    -------
    Dict:
        Dictionary with AL-specific statistics:
        - total_al_reviews: Total AL-selected reviews
        - al_avg_uncertainty: Average uncertainty score
        - al_agreement_rate: Agreement rate for AL reviews
        - al_disagreement_rate: Disagreement rate for AL reviews
        - al_by_risk_bucket: AL reviews by risk bucket
        - al_by_decision: AL reviews by human decision
    """
    init_feedback_database()
    
    conn = sqlite3.connect(str(FEEDBACK_DB_PATH))
    
    stats = {}
    
    try:
        # Total AL reviews
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM reviews WHERE selected_by_active_learning = 1")
        stats['total_al_reviews'] = cursor.fetchone()[0]
        
        if stats['total_al_reviews'] == 0:
            conn.close()
            return {
                'total_al_reviews': 0,
                'al_avg_uncertainty': 0.0,
                'al_agreement_rate': 0.0,
                'al_disagreement_rate': 0.0,
                'al_by_risk_bucket': {},
                'al_by_decision': {},
            }
        
        # Average uncertainty
        cursor.execute("SELECT AVG(uncertainty_score) FROM reviews WHERE selected_by_active_learning = 1 AND uncertainty_score IS NOT NULL")
        avg_uncertainty = cursor.fetchone()[0]
        stats['al_avg_uncertainty'] = float(avg_uncertainty) if avg_uncertainty else 0.0
        
        # Agreement rate
        al_agreement_df = pd.read_sql_query("""
            SELECT 
                model_prediction,
                human_decision,
                COUNT(*) as count
            FROM reviews
            WHERE selected_by_active_learning = 1
            GROUP BY model_prediction, human_decision
        """, conn)
        
        if not al_agreement_df.empty:
            al_total = al_agreement_df['count'].sum()
            al_agreements = al_agreement_df[
                ((al_agreement_df['model_prediction'] == 0) & (al_agreement_df['human_decision'] == 0)) |
                ((al_agreement_df['model_prediction'] == 1) & (al_agreement_df['human_decision'] == 1))
            ]['count'].sum()
            stats['al_agreement_rate'] = (al_agreements / al_total * 100) if al_total > 0 else 0.0
            stats['al_disagreement_rate'] = 100 - stats['al_agreement_rate']
        else:
            stats['al_agreement_rate'] = 0.0
            stats['al_disagreement_rate'] = 0.0
        
        # AL reviews by risk bucket
        df_bucket = pd.read_sql_query("""
            SELECT risk_bucket, COUNT(*) as count
            FROM reviews
            WHERE selected_by_active_learning = 1
            GROUP BY risk_bucket
        """, conn)
        stats['al_by_risk_bucket'] = dict(zip(df_bucket['risk_bucket'], df_bucket['count']))
        
        # AL reviews by decision
        df_decision = pd.read_sql_query("""
            SELECT 
                CASE 
                    WHEN human_decision = 0 THEN 'Approve'
                    WHEN human_decision = 1 THEN 'Block'
                END as decision,
                COUNT(*) as count
            FROM reviews
            WHERE selected_by_active_learning = 1
            GROUP BY human_decision
        """, conn)
        stats['al_by_decision'] = dict(zip(df_decision['decision'], df_decision['count']))
        
    except sqlite3.OperationalError:
        # Columns don't exist
        stats = {
            'total_al_reviews': 0,
            'al_avg_uncertainty': 0.0,
            'al_agreement_rate': 0.0,
            'al_disagreement_rate': 0.0,
            'al_by_risk_bucket': {},
            'al_by_decision': {},
        }
    
    conn.close()
    
    return stats
