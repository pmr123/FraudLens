"""
Hybrid search utilities combining semantic (vector) and keyword (BM25) search.

This module provides:
- BM25 keyword search implementation
- Hybrid search combining semantic and keyword results
- Reciprocal Rank Fusion (RRF) for result combination
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Literal

import numpy as np
from rank_bm25 import BM25Okapi

from .config import RAG_DOCS_PROCESSED_DIR, rag_config

# Import _load_text_documents function (will be imported lazily to avoid circular import)
_load_text_documents = None

def _get_load_text_documents():
    """Get _load_text_documents function (lazy import to avoid circular import)."""
    global _load_text_documents
    if _load_text_documents is None:
        from .rag import _load_text_documents as load_docs
        _load_text_documents = load_docs
    return _load_text_documents


# Global BM25 index cache
_bm25_index: BM25Okapi | None = None
_bm25_documents: List[Dict] | None = None


def build_bm25_index(documents: List[Dict] | None = None) -> BM25Okapi:
    """
    Build BM25 index from document chunks.
    
    Parameters
    ----------
    documents:
        List of document dictionaries with "text" field.
        If None, loads documents from processed directory.
    
    Returns
    -------
    BM25Okapi:
        BM25 index for keyword search.
    """
    global _bm25_index, _bm25_documents
    
    if documents is None:
        documents = _get_load_text_documents()()
    
    if not documents:
        raise ValueError("No documents available to build BM25 index")
    
    # Tokenize documents for BM25
    tokenized_docs = []
    for doc in documents:
        # Simple tokenization (split on whitespace and lowercase)
        tokens = doc["text"].lower().split()
        tokenized_docs.append(tokens)
    
    # Build BM25 index
    bm25 = BM25Okapi(tokenized_docs)
    
    # Cache index and documents
    _bm25_index = bm25
    _bm25_documents = documents
    
    return bm25


def get_bm25_index() -> BM25Okapi:
    """
    Get or build BM25 index (with caching).
    
    Returns
    -------
    BM25Okapi:
        BM25 index for keyword search.
    """
    global _bm25_index
    
    if _bm25_index is None:
        _bm25_index = build_bm25_index()
    
    return _bm25_index


def bm25_search(
    query: str,
    n_results: int = 5,
    documents: List[Dict] | None = None,
) -> List[Dict]:
    """
    Perform BM25 keyword search.
    
    Parameters
    ----------
    query:
        Search query string.
    n_results:
        Number of results to return.
    documents:
        Documents to search. If None, uses cached documents.
    
    Returns
    -------
    List[Dict]:
        List of document dictionaries with BM25 scores.
    """
    global _bm25_documents
    
    # Get or build index
    bm25 = get_bm25_index()
    
    # Use cached documents if available
    if documents is None:
        if _bm25_documents is None:
            _bm25_documents = _load_text_documents()
        documents = _bm25_documents
    
    if not documents:
        return []
    
    # Tokenize query
    query_tokens = query.lower().split()
    
    # Get BM25 scores
    scores = bm25.get_scores(query_tokens)
    
    # Get top N results
    top_indices = np.argsort(scores)[::-1][:n_results]
    
    # Build results
    results = []
    for idx in top_indices:
        if scores[idx] > 0:  # Only include documents with positive scores
            doc = documents[idx].copy()
            doc["bm25_score"] = float(scores[idx])
            doc["distance"] = 1.0 / (1.0 + scores[idx])  # Convert score to distance-like metric
            results.append(doc)
    
    return results


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """
    Normalize scores to 0-1 range.
    
    Parameters
    ----------
    scores:
        Array of scores.
    
    Returns
    -------
    np.ndarray:
        Normalized scores.
    """
    if len(scores) == 0:
        return scores
    
    min_score = scores.min()
    max_score = scores.max()
    
    if max_score == min_score:
        return np.ones_like(scores)
    
    return (scores - min_score) / (max_score - min_score)


def reciprocal_rank_fusion(
    semantic_results: List[Dict],
    keyword_results: List[Dict],
    k: int = 60,
) -> List[Dict]:
    """
    Combine results using Reciprocal Rank Fusion (RRF).
    
    RRF score = sum(1 / (k + rank)) for each result across both lists.
    
    Parameters
    ----------
    semantic_results:
        Results from semantic search.
    keyword_results:
        Results from keyword search.
    k:
        RRF constant (typically 60).
    
    Returns
    -------
    List[Dict]:
        Combined and ranked results.
    """
    # Create dictionaries mapping document IDs to RRF scores
    rrf_scores: Dict[str, Dict] = {}
    
    # Add semantic results
    for rank, result in enumerate(semantic_results, start=1):
        doc_id = result.get("id", str(hash(result.get("document", ""))))
        if doc_id not in rrf_scores:
            rrf_scores[doc_id] = result.copy()
            rrf_scores[doc_id]["rrf_score"] = 0.0
        rrf_scores[doc_id]["rrf_score"] += 1.0 / (k + rank)
        rrf_scores[doc_id]["semantic_rank"] = rank
    
    # Add keyword results
    for rank, result in enumerate(keyword_results, start=1):
        doc_id = result.get("id", str(hash(result.get("text", result.get("document", "")))))
        if doc_id not in rrf_scores:
            rrf_scores[doc_id] = result.copy()
            rrf_scores[doc_id]["rrf_score"] = 0.0
        rrf_scores[doc_id]["rrf_score"] += 1.0 / (k + rank)
        rrf_scores[doc_id]["keyword_rank"] = rank
    
    # Sort by RRF score
    combined_results = list(rrf_scores.values())
    combined_results.sort(key=lambda x: x["rrf_score"], reverse=True)
    
    return combined_results


def hybrid_search(
    query: str,
    n_results: int = 5,
    method: Literal["weighted", "rrf"] = "weighted",
    alpha: float = 0.7,
    rrf_k: int = 60,
) -> List[Dict]:
    """
    Perform hybrid search combining semantic and keyword search.
    
    Parameters
    ----------
    query:
        Search query string.
    n_results:
        Number of results to return.
    method:
        Combination method: "weighted" or "rrf" (Reciprocal Rank Fusion).
    alpha:
        Weight for semantic search (0-1). Keyword weight = 1 - alpha.
        Only used for "weighted" method.
    rrf_k:
        RRF constant. Only used for "rrf" method.
    
    Returns
    -------
    List[Dict]:
        Combined search results.
    """
    # Get semantic results (import here to avoid circular import)
    from .rag import query_chroma as query_chroma_semantic
    semantic_results = query_chroma_semantic(query, n_results=n_results * 2, use_hybrid=False)  # Get more for combination
    
    # Get keyword results
    keyword_results = bm25_search(query, n_results=n_results * 2)
    
    if method == "rrf":
        # Use Reciprocal Rank Fusion
        combined = reciprocal_rank_fusion(semantic_results, keyword_results, k=rrf_k)
        return combined[:n_results]
    
    elif method == "weighted":
        # Weighted combination
        # Normalize distances/scores to 0-1 range
        semantic_scores = np.array([1.0 - (r.get("distance", 0.5)) for r in semantic_results])
        keyword_scores = np.array([r.get("bm25_score", 0.0) for r in keyword_results])
        
        # Normalize scores
        if len(semantic_scores) > 0:
            semantic_scores = normalize_scores(semantic_scores)
        if len(keyword_scores) > 0:
            keyword_scores = normalize_scores(keyword_scores)
        
        # Create combined results dictionary
        combined_dict: Dict[str, Dict] = {}
        
        # Add semantic results
        for i, result in enumerate(semantic_results):
            doc_id = result.get("id", str(hash(result.get("document", ""))))
            combined_dict[doc_id] = result.copy()
            combined_dict[doc_id]["hybrid_score"] = alpha * semantic_scores[i] if i < len(semantic_scores) else 0.0
            combined_dict[doc_id]["semantic_score"] = semantic_scores[i] if i < len(semantic_scores) else 0.0
        
        # Add keyword results
        for i, result in enumerate(keyword_results):
            doc_id = result.get("id", str(hash(result.get("text", result.get("document", "")))))
            if doc_id not in combined_dict:
                combined_dict[doc_id] = result.copy()
                combined_dict[doc_id]["hybrid_score"] = 0.0
                combined_dict[doc_id]["keyword_score"] = 0.0
            
            keyword_score = keyword_scores[i] if i < len(keyword_scores) else 0.0
            combined_dict[doc_id]["hybrid_score"] += (1 - alpha) * keyword_score
            combined_dict[doc_id]["keyword_score"] = keyword_score
        
        # Sort by hybrid score
        combined = list(combined_dict.values())
        combined.sort(key=lambda x: x.get("hybrid_score", 0.0), reverse=True)
        
        return combined[:n_results]
    
    else:
        raise ValueError(f"Unknown method: {method}. Use 'weighted' or 'rrf'.")


def clear_bm25_cache() -> None:
    """Clear the cached BM25 index and documents."""
    global _bm25_index, _bm25_documents
    _bm25_index = None
    _bm25_documents = None
