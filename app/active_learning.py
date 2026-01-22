"""
Active learning utilities for selecting the most informative transactions for human review.

This module provides:
- Uncertainty-based query strategies (entropy, margin)
- Transaction selection and ranking by informativeness
- Integration with review queue and human feedback
"""

from __future__ import annotations

from typing import List, Literal, Tuple

import numpy as np
import pandas as pd

from .uncertainty import get_uncertainty_score, get_uncertainty_ranking
from .config import uncertainty_config


def get_active_learning_score(
    probabilities: np.ndarray,
    method: Literal["entropy", "margin"] | None = None,
) -> np.ndarray:
    """
    Get active learning scores for transactions.
    
    Higher scores indicate more informative transactions that should be reviewed.
    Uses uncertainty quantification methods.
    
    Parameters
    ----------
    probabilities:
        Array of fraud probabilities (0-1).
    method:
        Uncertainty method: "entropy" or "margin". If None, uses uncertainty_config.method.
    
    Returns
    -------
    np.ndarray:
        Active learning scores (0-1, where 1 = most informative).
    """
    if method is None:
        method = uncertainty_config.method
    
    # Active learning score = uncertainty score
    return get_uncertainty_score(probabilities, method=method)


def rank_by_uncertainty(
    probabilities: np.ndarray,
    method: Literal["entropy", "margin"] | None = None,
) -> np.ndarray:
    """
    Rank transactions by uncertainty (highest uncertainty first).
    
    Parameters
    ----------
    probabilities:
        Array of fraud probabilities (0-1).
    method:
        Uncertainty method: "entropy" or "margin". If None, uses uncertainty_config.method.
    
    Returns
    -------
    np.ndarray:
        Indices sorted by uncertainty (descending).
    """
    uncertainty_scores = get_active_learning_score(probabilities, method=method)
    return np.argsort(uncertainty_scores)[::-1]  # Descending order


def select_uncertain_transactions(
    X: np.ndarray | pd.DataFrame,
    probabilities: np.ndarray,
    n: int = 10,
    method: Literal["entropy", "margin"] | None = None,
    exclude_indices: List[int] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Select the N most uncertain transactions for human review.
    
    Parameters
    ----------
    X:
        Feature matrix (n_samples, n_features).
    probabilities:
        Array of fraud probabilities (0-1) for each transaction.
    n:
        Number of transactions to select.
    method:
        Uncertainty method: "entropy" or "margin". If None, uses uncertainty_config.method.
    exclude_indices:
        List of indices to exclude from selection (e.g., already reviewed).
    
    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]:
        - Selected transaction indices
        - Selected probabilities
        - Uncertainty scores for selected transactions
    """
    # Get uncertainty scores
    uncertainty_scores = get_active_learning_score(probabilities, method=method)
    
    # Get all valid indices
    all_indices = np.arange(len(probabilities))
    
    # Exclude already reviewed transactions if specified
    if exclude_indices is not None:
        exclude_mask = np.isin(all_indices, exclude_indices)
        valid_indices = all_indices[~exclude_mask]
    else:
        valid_indices = all_indices
    
    if len(valid_indices) == 0:
        return np.array([]), np.array([]), np.array([])
    
    # Get uncertainty scores for valid indices
    valid_uncertainty = uncertainty_scores[valid_indices]
    
    # Select top N by uncertainty
    n_select = min(n, len(valid_indices))
    top_indices_local = np.argsort(valid_uncertainty)[::-1][:n_select]
    selected_indices = valid_indices[top_indices_local]
    
    # Get probabilities and uncertainty scores for selected transactions
    selected_probs = probabilities[selected_indices]
    selected_uncertainty = uncertainty_scores[selected_indices]
    
    return selected_indices, selected_probs, selected_uncertainty


def select_diverse_uncertain_transactions(
    X: np.ndarray | pd.DataFrame,
    probabilities: np.ndarray,
    n: int = 10,
    method: Literal["entropy", "margin"] | None = None,
    diversity_weight: float = 0.3,
    exclude_indices: List[int] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Select uncertain transactions with diversity consideration.
    
    Combines uncertainty with feature diversity to avoid selecting
    very similar transactions.
    
    Parameters
    ----------
    X:
        Feature matrix (n_samples, n_features).
    probabilities:
        Array of fraud probabilities (0-1) for each transaction.
    n:
        Number of transactions to select.
    method:
        Uncertainty method: "entropy" or "margin". If None, uses uncertainty_config.method.
    diversity_weight:
        Weight for diversity (0-1). Higher = more emphasis on diversity.
        uncertainty_weight = 1 - diversity_weight.
    exclude_indices:
        List of indices to exclude from selection.
    
    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]:
        - Selected transaction indices
        - Selected probabilities
        - Combined scores (uncertainty + diversity)
    """
    from sklearn.metrics.pairwise import cosine_similarity
    
    # Convert to numpy array if DataFrame
    if isinstance(X, pd.DataFrame):
        X_array = X.values
    else:
        X_array = X
    
    # Get uncertainty scores
    uncertainty_scores = get_active_learning_score(probabilities, method=method)
    
    # Get all valid indices
    all_indices = np.arange(len(probabilities))
    
    # Exclude already reviewed transactions if specified
    if exclude_indices is not None:
        exclude_mask = np.isin(all_indices, exclude_indices)
        valid_indices = all_indices[~exclude_mask]
    else:
        valid_indices = all_indices
    
    if len(valid_indices) == 0:
        return np.array([]), np.array([]), np.array([])
    
    # Normalize uncertainty scores
    valid_uncertainty = uncertainty_scores[valid_indices]
    if valid_uncertainty.max() > valid_uncertainty.min():
        valid_uncertainty = (valid_uncertainty - valid_uncertainty.min()) / (
            valid_uncertainty.max() - valid_uncertainty.min()
        )
    
    # Greedy selection: start with highest uncertainty, then add diverse ones
    selected = []
    remaining = list(valid_indices)
    
    # First: select highest uncertainty transaction
    if len(remaining) > 0:
        first_idx = remaining[np.argmax(valid_uncertainty)]
        selected.append(first_idx)
        remaining.remove(first_idx)
    
    # Then: iteratively add transactions that are uncertain AND diverse
    uncertainty_weight = 1 - diversity_weight
    
    while len(selected) < n and len(remaining) > 0:
        best_score = -np.inf
        best_idx = None
        
        for candidate_idx in remaining:
            # Uncertainty component
            candidate_uncertainty = uncertainty_scores[candidate_idx]
            if valid_uncertainty.max() > valid_uncertainty.min():
                candidate_uncertainty_norm = (candidate_uncertainty - valid_uncertainty.min()) / (
                    valid_uncertainty.max() - valid_uncertainty.min()
                )
            else:
                candidate_uncertainty_norm = candidate_uncertainty
            
            # Diversity component: minimum similarity to already selected
            candidate_vec = X_array[candidate_idx].reshape(1, -1)
            selected_vecs = X_array[selected]
            similarities = cosine_similarity(candidate_vec, selected_vecs)[0]
            min_similarity = similarities.min() if len(similarities) > 0 else 0
            diversity = 1 - min_similarity  # Higher = more diverse
            
            # Combined score
            combined_score = (
                uncertainty_weight * candidate_uncertainty_norm
                + diversity_weight * diversity
            )
            
            if combined_score > best_score:
                best_score = combined_score
                best_idx = candidate_idx
        
        if best_idx is not None:
            selected.append(best_idx)
            remaining.remove(best_idx)
        else:
            break
    
    selected_indices = np.array(selected)
    selected_probs = probabilities[selected_indices]
    combined_scores = np.array([
        uncertainty_weight * uncertainty_scores[idx] + diversity_weight * (
            1 - cosine_similarity(
                X_array[idx].reshape(1, -1),
                X_array[selected_indices[:i]].reshape(-1, X_array.shape[1])
            ).min() if i > 0 else 1.0
        )
        for i, idx in enumerate(selected_indices)
    ])
    
    return selected_indices, selected_probs, combined_scores


def get_active_learning_queue(
    X: np.ndarray | pd.DataFrame,
    probabilities: np.ndarray,
    n: int = 20,
    method: Literal["entropy", "margin", "diverse"] | None = None,
    exclude_indices: List[int] | None = None,
) -> pd.DataFrame:
    """
    Get a DataFrame of transactions prioritized by active learning.
    
    Parameters
    ----------
    X:
        Feature matrix (n_samples, n_features).
    probabilities:
        Array of fraud probabilities (0-1) for each transaction.
    n:
        Number of transactions to include in queue.
    method:
        Selection method: "entropy", "margin", or "diverse".
        If None, uses uncertainty_config.method.
    exclude_indices:
        List of indices to exclude (e.g., already reviewed).
    
    Returns
    -------
    pd.DataFrame:
        DataFrame with columns: index, probability, uncertainty_score, rank
    """
    if method is None:
        method = uncertainty_config.method
    
    if method == "diverse":
        selected_indices, selected_probs, scores = select_diverse_uncertain_transactions(
            X, probabilities, n=n, exclude_indices=exclude_indices
        )
    else:
        selected_indices, selected_probs, scores = select_uncertain_transactions(
            X, probabilities, n=n, method=method, exclude_indices=exclude_indices
        )
    
    if len(selected_indices) == 0:
        return pd.DataFrame(columns=["index", "probability", "uncertainty_score", "rank"])
    
    # Get uncertainty scores for display
    uncertainty_scores = get_active_learning_score(selected_probs, method=method if method != "diverse" else None)
    
    df = pd.DataFrame({
        "index": selected_indices,
        "probability": selected_probs,
        "uncertainty_score": uncertainty_scores if method != "diverse" else scores,
        "rank": np.arange(1, len(selected_indices) + 1),
    })
    
    return df


def is_active_learning_enabled() -> bool:
    """Check if active learning is enabled in config."""
    from .config import active_learning_config
    return active_learning_config.enabled
