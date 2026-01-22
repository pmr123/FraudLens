"""
Re-ranking utilities for improving RAG document retrieval quality.

This module provides:
- Cross-encoder re-ranking for better document relevance
- LLM-based re-ranking using Ollama
- Feature-based re-ranking (metadata, recency)
"""

from __future__ import annotations

from typing import List, Dict, Literal

import numpy as np
from sentence_transformers import CrossEncoder

from .config import rag_config


# Global cross-encoder model cache
_cross_encoder_model: CrossEncoder | None = None


def get_cross_encoder_model(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> CrossEncoder:
    """
    Get or load cross-encoder model for re-ranking.
    
    Parameters
    ----------
    model_name:
        Name of the cross-encoder model to use.
        Default is a small, fast model suitable for re-ranking.
    
    Returns
    -------
    CrossEncoder:
        Loaded cross-encoder model.
    """
    global _cross_encoder_model
    
    if _cross_encoder_model is None:
        _cross_encoder_model = CrossEncoder(model_name)
    
    return _cross_encoder_model


def rerank_with_cross_encoder(
    query: str,
    documents: List[Dict],
    top_k: int = 5,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> List[Dict]:
    """
    Re-rank documents using a cross-encoder model.
    
    Cross-encoders are more accurate than bi-encoders (used in semantic search)
    because they process query and document together, but they're slower.
    Best used for re-ranking a small set of retrieved documents.
    
    Parameters
    ----------
    query:
        Search query string.
    documents:
        List of document dictionaries with "document" or "text" field.
    top_k:
        Number of top documents to return after re-ranking.
    model_name:
        Name of the cross-encoder model to use.
    
    Returns
    -------
    List[Dict]:
        Re-ranked documents with cross-encoder scores.
    """
    if not documents:
        return []
    
    # Extract document texts
    doc_texts = []
    for doc in documents:
        text = doc.get("document", doc.get("text", ""))
        doc_texts.append(text)
    
    if not doc_texts:
        return documents
    
    # Get cross-encoder model
    model = get_cross_encoder_model(model_name)
    
    # Create query-document pairs
    pairs = [[query, doc_text] for doc_text in doc_texts]
    
    # Get scores from cross-encoder
    scores = model.predict(pairs)
    
    # Add scores to documents and sort
    scored_docs = []
    for doc, score in zip(documents, scores):
        doc_copy = doc.copy()
        doc_copy["rerank_score"] = float(score)
        scored_docs.append(doc_copy)
    
    # Sort by score (descending)
    scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)
    
    return scored_docs[:top_k]


def rerank_with_llm(
    query: str,
    documents: List[Dict],
    top_k: int = 5,
) -> List[Dict]:
    """
    Re-rank documents using LLM (Ollama) to score relevance.
    
    This method uses the LLM to evaluate how relevant each document is to the query.
    More flexible than cross-encoder but slower.
    
    Parameters
    ----------
    query:
        Search query string.
    documents:
        List of document dictionaries with "document" or "text" field.
    top_k:
        Number of top documents to return after re-ranking.
    
    Returns
    -------
    List[Dict]:
        Re-ranked documents with LLM scores.
    """
    if not documents:
        return []
    
    try:
        from .langchain_rag import get_llm
        llm = get_llm()
    except Exception as e:
        print(f"Warning: Could not load LLM for re-ranking: {e}")
        return documents  # Return original order if LLM unavailable
    
    # Extract document texts
    doc_texts = []
    for doc in documents:
        text = doc.get("document", doc.get("text", ""))
        # Truncate if too long (LLMs have context limits)
        if len(text) > 1000:
            text = text[:1000] + "..."
        doc_texts.append(text)
    
    # Score each document
    scored_docs = []
    for doc, doc_text in zip(documents, doc_texts):
        try:
            # Create prompt for relevance scoring
            prompt = f"""Rate the relevance of the following document to the query on a scale of 0.0 to 1.0.

Query: {query}

Document: {doc_text}

Respond with only a number between 0.0 and 1.0 representing the relevance score."""
            
            response = llm.invoke(prompt)
            # Extract score from response
            score_text = str(response).strip()
            # Try to extract number
            try:
                score = float(score_text)
                score = max(0.0, min(1.0, score))  # Clamp to [0, 1]
            except ValueError:
                # If parsing fails, use a default score
                score = 0.5
        except Exception as e:
            print(f"Warning: Error scoring document with LLM: {e}")
            score = 0.5
        
        doc_copy = doc.copy()
        doc_copy["rerank_score"] = score
        scored_docs.append(doc_copy)
    
    # Sort by score (descending)
    scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)
    
    return scored_docs[:top_k]


def rerank_with_features(
    query: str,
    documents: List[Dict],
    top_k: int = 5,
    recency_weight: float = 0.2,
    source_priority: Dict[str, float] | None = None,
) -> List[Dict]:
    """
    Re-rank documents based on metadata features.
    
    This method uses document metadata (source, recency, etc.) to adjust rankings.
    Less accurate than semantic re-ranking but very fast.
    
    Parameters
    ----------
    query:
        Search query string (not used but kept for API consistency).
    documents:
        List of document dictionaries with metadata.
    top_k:
        Number of top documents to return.
    recency_weight:
        Weight for recency scoring (0-1). Higher = more weight on recent documents.
    source_priority:
        Dictionary mapping source paths/names to priority scores.
        Documents from higher-priority sources get boosted.
    
    Returns
    -------
    List[Dict]:
        Re-ranked documents with feature-based scores.
    """
    if not documents:
        return []
    
    if source_priority is None:
        # Default priorities (can be customized)
        source_priority = {
            "fraud_cases": 1.5,
            "case_investigation": 1.3,
            "fraud_pattern": 1.2,
            "policy": 1.0,
        }
    
    scored_docs = []
    for doc in documents:
        score = 1.0  # Base score
        
        # Source priority boost
        source = doc.get("metadata", {}).get("source_path", "")
        if source:
            source_lower = source.lower()
            for priority_key, priority_value in source_priority.items():
                if priority_key in source_lower:
                    score *= priority_value
                    break
        
        # Recency boost (if timestamp available)
        # For now, we'll use a simple heuristic based on document order
        # In a real system, you'd use actual timestamps
        
        doc_copy = doc.copy()
        doc_copy["rerank_score"] = score
        scored_docs.append(doc_copy)
    
    # Sort by score (descending)
    scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)
    
    return scored_docs[:top_k]


def rerank_documents(
    query: str,
    documents: List[Dict],
    method: Literal["cross_encoder", "llm", "features"] = "cross_encoder",
    top_k: int = 5,
    **kwargs,
) -> List[Dict]:
    """
    Re-rank documents using the specified method.
    
    Parameters
    ----------
    query:
        Search query string.
    documents:
        List of document dictionaries to re-rank.
    method:
        Re-ranking method:
        - "cross_encoder": Uses cross-encoder model (accurate, moderate speed)
        - "llm": Uses LLM to score relevance (flexible, slower)
        - "features": Uses metadata features (fast, less accurate)
    top_k:
        Number of top documents to return after re-ranking.
    **kwargs:
        Additional arguments passed to the specific re-ranking method.
    
    Returns
    -------
    List[Dict]:
        Re-ranked documents with scores.
    """
    if not documents:
        return []
    
    if method == "cross_encoder":
        return rerank_with_cross_encoder(query, documents, top_k=top_k, **kwargs)
    elif method == "llm":
        return rerank_with_llm(query, documents, top_k=top_k, **kwargs)
    elif method == "features":
        return rerank_with_features(query, documents, top_k=top_k, **kwargs)
    else:
        raise ValueError(f"Unknown re-ranking method: {method}. Use 'cross_encoder', 'llm', or 'features'.")


def retrieve_and_rerank(
    query: str,
    n_final: int = 5,
    n_retrieve: int = 20,
    rerank_method: Literal["cross_encoder", "llm", "features"] = "cross_encoder",
    search_method: str | None = None,
) -> List[Dict]:
    """
    Retrieve documents and then re-rank them for better relevance.
    
    This is a convenience function that:
    1. Retrieves more documents than needed (n_retrieve)
    2. Re-ranks them using the specified method
    3. Returns the top n_final documents
    
    Parameters
    ----------
    query:
        Search query string.
    n_final:
        Final number of documents to return after re-ranking.
    n_retrieve:
        Number of documents to retrieve before re-ranking.
    rerank_method:
        Re-ranking method to use.
    search_method:
        Initial search method ("semantic", "keyword", or "hybrid").
        If None, uses rag_search_config.search_method.
    
    Returns
    -------
    List[Dict]:
        Re-ranked documents.
    """
    from .rag import query_chroma
    from .config import rag_search_config
    
    if search_method is None:
        search_method = rag_search_config.search_method
    
    # Retrieve more documents than needed
    retrieved = query_chroma(query, n_results=n_retrieve, use_hybrid=(search_method == "hybrid"))
    
    if not retrieved:
        return []
    
    # Re-rank
    reranked = rerank_documents(query, retrieved, method=rerank_method, top_k=n_final)
    
    return reranked
