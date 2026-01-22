"""
Multi-query retrieval utilities for improving RAG document recall.

This module provides:
- Query variation generation using LLM
- Multi-query result aggregation
- Improved document coverage through diverse queries
"""

from __future__ import annotations

from typing import List, Dict, Literal

import numpy as np

from .config import rag_config, llm_config


def generate_query_variations(
    original_query: str,
    n_variations: int = 3,
) -> List[str]:
    """
    Generate query variations using LLM.
    
    Creates alternative phrasings of the original query to improve
    document recall by matching different wordings.
    
    Parameters
    ----------
    original_query:
        Original search query.
    n_variations:
        Number of query variations to generate.
    
    Returns
    -------
    List[str]:
        List of query variations including the original.
    """
    try:
        from .langchain_rag import get_llm
        llm = get_llm()
    except Exception as e:
        print(f"Warning: Could not load LLM for query generation: {e}")
        # Return original query only if LLM unavailable
        return [original_query]
    
    prompt = f"""Generate {n_variations} alternative phrasings of the following search query. 
Each variation should:
- Use different words but maintain the same meaning
- Focus on the same key concepts
- Be suitable for searching a knowledge base about fraud detection

Original query: {original_query}

Generate {n_variations} variations, one per line, without numbering or bullets:"""
    
    try:
        response = llm.invoke(prompt)
        response_text = str(response).strip()
        
        # Parse variations (split by newlines)
        variations = [line.strip() for line in response_text.split("\n") if line.strip()]
        
        # Filter out variations that are too short or too similar
        filtered_variations = []
        for var in variations:
            if len(var) > 10 and var.lower() != original_query.lower():
                filtered_variations.append(var)
        
        # If we got good variations, use them; otherwise fall back
        if len(filtered_variations) >= n_variations:
            return [original_query] + filtered_variations[:n_variations]
        else:
            # Return original + what we got
            return [original_query] + filtered_variations
    except Exception as e:
        print(f"Warning: Error generating query variations: {e}")
        return [original_query]


def aggregate_multi_query_results(
    all_results: List[List[Dict]],
    aggregation_method: Literal["average", "max", "weighted"] = "average",
    n_final: int = 5,
) -> List[Dict]:
    """
    Aggregate results from multiple queries.
    
    Parameters
    ----------
    all_results:
        List of result lists, one per query variation.
    aggregation_method:
        How to combine scores:
        - "average": Average scores across queries
        - "max": Take maximum score
        - "weighted": Weight by query order (first query gets higher weight)
    n_final:
        Final number of documents to return.
    
    Returns
    -------
    List[Dict]:
        Aggregated and deduplicated results.
    """
    if not all_results:
        return []
    
    # Create dictionary to aggregate scores by document ID
    doc_scores: Dict[str, Dict] = {}
    
    for query_idx, results in enumerate(all_results):
        # Weight for this query (first query gets weight 1.0, others get 0.8)
        if aggregation_method == "weighted":
            query_weight = 1.0 if query_idx == 0 else 0.8
        else:
            query_weight = 1.0
        
        for rank, doc in enumerate(results):
            # Get document identifier
            doc_id = doc.get("id", str(hash(doc.get("document", doc.get("text", "")))))
            
            # Get score (distance or similarity score)
            if "distance" in doc:
                # Convert distance to similarity (lower distance = higher similarity)
                score = 1.0 / (1.0 + doc["distance"])
            elif "rerank_score" in doc:
                score = doc["rerank_score"]
            elif "hybrid_score" in doc:
                score = doc["hybrid_score"]
            elif "bm25_score" in doc:
                score = doc["bm25_score"]
            else:
                # Default score based on rank
                score = 1.0 / (1.0 + rank)
            
            # Weighted score
            weighted_score = score * query_weight
            
            if doc_id not in doc_scores:
                doc_scores[doc_id] = doc.copy()
                doc_scores[doc_id]["multi_query_scores"] = []
                doc_scores[doc_id]["multi_query_rank"] = []
            
            doc_scores[doc_id]["multi_query_scores"].append(weighted_score)
            doc_scores[doc_id]["multi_query_rank"].append(rank + 1)
    
    # Aggregate scores
    aggregated_docs = []
    for doc_id, doc in doc_scores.items():
        scores = doc["multi_query_scores"]
        
        if aggregation_method == "average":
            final_score = np.mean(scores)
        elif aggregation_method == "max":
            final_score = np.max(scores)
        elif aggregation_method == "weighted":
            # Weighted average (first query gets more weight)
            weights = [1.0 if i == 0 else 0.8 for i in range(len(scores))]
            final_score = np.average(scores, weights=weights)
        else:
            final_score = np.mean(scores)
        
        doc["multi_query_score"] = float(final_score)
        doc["appeared_in_queries"] = len(scores)
        aggregated_docs.append(doc)
    
    # Sort by aggregated score
    aggregated_docs.sort(key=lambda x: x["multi_query_score"], reverse=True)
    
    return aggregated_docs[:n_final]


def multi_query_retrieval(
    original_query: str,
    n_results: int = 5,
    n_variations: int = 3,
    aggregation_method: Literal["average", "max", "weighted"] = "average",
    use_reranking: bool | None = None,
) -> List[Dict]:
    """
    Perform multi-query retrieval with result aggregation.
    
    This function:
    1. Generates query variations
    2. Retrieves documents for each variation
    3. Aggregates and deduplicates results
    4. Optionally re-ranks the final results
    
    Parameters
    ----------
    original_query:
        Original search query.
    n_results:
        Final number of results to return.
    n_variations:
        Number of query variations to generate.
    aggregation_method:
        Method for aggregating scores across queries.
    use_reranking:
        Whether to re-rank final results. If None, uses rag_rerank_config.enabled.
    
    Returns
    -------
    List[Dict]:
        Aggregated and re-ranked results.
    """
    from .rag import query_chroma
    from .config import rag_rerank_config, rag_search_config
    
    # Generate query variations
    queries = generate_query_variations(original_query, n_variations=n_variations)
    
    # Retrieve documents for each query
    all_results = []
    for query in queries:
        if use_reranking is None:
            use_reranking_flag = rag_rerank_config.enabled
        else:
            use_reranking_flag = use_reranking
        
        if use_reranking_flag:
            # Use retrieve-and-rerank for each query
            from .rag_rerank import retrieve_and_rerank
            results = retrieve_and_rerank(
                query,
                n_final=min(n_results * 2, rag_rerank_config.initial_retrieve_k),
                n_retrieve=rag_rerank_config.initial_retrieve_k,
                rerank_method=rag_rerank_config.method,
            )
        else:
            # Standard retrieval
            results = query_chroma(
                query,
                n_results=n_results * 2,
                use_hybrid=(rag_search_config.search_method == "hybrid"),
            )
        all_results.append(results)
    
    # Aggregate results
    aggregated = aggregate_multi_query_results(
        all_results,
        aggregation_method=aggregation_method,
        n_final=n_results,
    )
    
    return aggregated
