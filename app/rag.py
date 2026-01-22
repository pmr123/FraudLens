"""
Minimal RAG (Retrieval-Augmented Generation) utilities.

This module provides helper functions to:
- build a ChromaDB collection from processed text documents
- perform simple semantic search over policies / cases

The actual LLM-powered generation layer can be added later; for now we
focus on retrieval so that we can show which documents would support a
human fraud reviewer.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict

import chromadb
from sentence_transformers import SentenceTransformer

from .config import RAG_DOCS_PROCESSED_DIR, rag_config, rag_search_config, rag_rerank_config, rag_multiquery_config


def _load_text_documents() -> List[Dict[str, str]]:
    """
    Load processed text documents from `rag_docs/processed/`.
    
    Documents are chunked (separated by double newlines), with each chunk
    treated as a separate document for better retrieval granularity.
    """
    docs: List[Dict[str, str]] = []
    if not RAG_DOCS_PROCESSED_DIR.exists():
        return docs

    for path in RAG_DOCS_PROCESSED_DIR.glob("*.txt"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        
        # Split by double newlines (chunks)
        chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
        
        if not chunks:
            continue
        
        # If only one chunk, treat as single document
        if len(chunks) == 1:
            docs.append(
                {
                    "id": path.stem,
                    "text": chunks[0],
                    "source_path": str(path),
                    "chunk_index": 0,
                }
            )
        else:
            # Multiple chunks - create separate documents
            for idx, chunk in enumerate(chunks):
                docs.append(
                    {
                        "id": f"{path.stem}_chunk_{idx}",
                        "text": chunk,
                        "source_path": str(path),
                        "chunk_index": idx,
                    }
                )
    
    return docs


def build_chroma_collection(persist_dir: Path | None = None):
    """
    Build (or rebuild) a ChromaDB collection from processed text docs.
    """
    if persist_dir is None:
        persist_dir = RAG_DOCS_PROCESSED_DIR / "chroma_db"
    persist_dir.mkdir(parents=True, exist_ok=True)

    # Use PersistentClient for the new ChromaDB API
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_or_create_collection(rag_config.collection_name)

    docs = _load_text_documents()
    if not docs:
        return collection

    model = SentenceTransformer(rag_config.embedding_model_name)

    if not docs:
        print("No documents found to add to collection.")
        return collection
    
    # Clear existing collection if rebuilding
    try:
        client.delete_collection(rag_config.collection_name)
    except Exception:
        pass  # Collection might not exist, that's fine
    
    # Create or get the collection
    collection = client.get_or_create_collection(rag_config.collection_name)
    
    ids = [d["id"] for d in docs]
    texts = [d["text"] for d in docs]
    metadatas = [
        {
            "source_path": d["source_path"],
            "chunk_index": str(d.get("chunk_index", 0)),
        }
        for d in docs
    ]

    print(f"Encoding {len(texts)} document chunks...")
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    print(f"Adding {len(ids)} documents to ChromaDB collection...")
    collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
    # PersistentClient automatically persists, no need to call client.persist()
    print(f"Collection built with {collection.count()} documents.")
    return collection


def query_chroma(
    query_text: str,
    n_results: int = 5,
    persist_dir: Path | None = None,
    use_hybrid: bool | None = None,
) -> List[Dict]:
    """
    Query the ChromaDB collection for text similar to `query_text`.
    
    Parameters
    ----------
    query_text:
        Search query string.
    n_results:
        Number of results to return.
    persist_dir:
        ChromaDB persistence directory.
    use_hybrid:
        If True, use hybrid search. If None, uses rag_search_config.search_method.
    
    Returns
    -------
    List[Dict]:
        List of document dictionaries with relevance scores.
    """
    # Determine search method
    if use_hybrid is None:
        search_method = rag_search_config.search_method
    else:
        search_method = "hybrid" if use_hybrid else "semantic"
    
    # Use hybrid search if configured
    if search_method == "hybrid":
        from .rag_hybrid import hybrid_search
        
        method = "rrf" if rag_search_config.use_rrf else "weighted"
        return hybrid_search(
            query_text,
            n_results=n_results,
            method=method,
            alpha=rag_search_config.hybrid_alpha,
            rrf_k=rag_search_config.rrf_k,
        )
    elif search_method == "keyword":
        from .rag_hybrid import bm25_search
        return bm25_search(query_text, n_results=n_results)
    else:
        # Default: semantic search only
        if persist_dir is None:
            persist_dir = RAG_DOCS_PROCESSED_DIR / "chroma_db"

        # Use PersistentClient for the new ChromaDB API
        client = chromadb.PersistentClient(path=str(persist_dir))
        collection = client.get_or_create_collection(rag_config.collection_name)

        if collection.count() == 0:
            return []

        results = collection.query(query_texts=[query_text], n_results=n_results)

        hits: List[Dict] = []
        for i in range(len(results.get("ids", [[]])[0])):
            hits.append(
                {
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i]
                    if "distances" in results
                    else None,
                }
            )
        return hits


def query_similar_cases(
    transaction_features: Dict,
    fraud_probability: float,
    n: int = 5,
    use_reranking: bool | None = None,
    use_multiquery: bool | None = None,
) -> List[Dict]:
    """
    Query for similar fraud cases based on transaction features.
    
    Args:
        transaction_features: Dictionary with transaction features (Amount, Time, V-features, etc.)
        fraud_probability: Model's fraud probability for this transaction
        n: Number of similar cases to retrieve
    
    Returns:
        List of similar case documents with relevance scores
    """
    # Build query from transaction characteristics
    query_parts = []
    
    # Add amount-based query with specific amount ranges
    amount = transaction_features.get("Amount", 0)
    if amount > 1000:
        query_parts.append("high value transaction fraud")
        query_parts.append(f"transaction ${amount:.0f}")
    elif amount > 100:
        query_parts.append("medium value transaction")
        query_parts.append(f"${amount:.0f} transaction")
    else:
        query_parts.append("low value transaction")
        query_parts.append(f"${amount:.0f} transaction")
    
    # Add time-based query
    time = transaction_features.get("Time", 0)
    if time > 0:
        hours = int(time % 24)
        if hours < 6 or hours > 22:
            query_parts.append("night transaction fraud")
        elif hours < 12:
            query_parts.append("morning transaction")
        else:
            query_parts.append("afternoon evening transaction")
    
    # Add probability-based query
    if fraud_probability > 0.7:
        query_parts.append("high risk fraud pattern confirmed fraud")
    elif fraud_probability > 0.5:
        query_parts.append("suspicious transaction pattern")
    else:
        query_parts.append("legitimate transaction verified")
    
    # Add feature-based query - look for similar V-feature patterns
    # Get top V-features by absolute value
    v_features = {k: v for k, v in transaction_features.items() if k.startswith("V")}
    if v_features:
        # Find features with extreme values (potential fraud indicators)
        extreme_features = [k for k, v in v_features.items() if abs(v) > 3]
        if extreme_features:
            query_parts.append("anomalous feature pattern")
            # Add the most extreme feature to query
            top_feature = max(extreme_features, key=lambda k: abs(v_features[k]))
            query_parts.append(f"{top_feature} feature anomaly")
    
    query_text = " ".join(query_parts)
    
    # Determine if multi-query should be used
    if use_multiquery is None:
        use_multiquery = rag_multiquery_config.enabled
    
    # Determine if re-ranking should be used
    if use_reranking is None:
        use_reranking = rag_rerank_config.enabled
    
    # Query for similar cases
    if use_multiquery:
        # Use multi-query retrieval
        from .rag_multiquery import multi_query_retrieval
        results = multi_query_retrieval(
            query_text,
            n_results=n,
            n_variations=rag_multiquery_config.n_query_variations,
            aggregation_method=rag_multiquery_config.aggregation_method,
            use_reranking=use_reranking,
        )
    elif use_reranking:
        # Use retrieve-and-rerank pipeline
        from .rag_rerank import retrieve_and_rerank
        results = retrieve_and_rerank(
            query_text,
            n_final=n,
            n_retrieve=rag_rerank_config.initial_retrieve_k,
            rerank_method=rag_rerank_config.method,
        )
    else:
        # Standard retrieval
        results = query_chroma(query_text, n_results=n * 2)  # Get more, filter later
    
    # Filter to prioritize case-related documents (fraud_cases.txt)
    case_results = []
    for result in results:
        source = result.get("metadata", {}).get("source_path", "")
        doc_text = result.get("document", "").lower()
        
        # Prioritize fraud_cases.txt - this is the main source of similar cases
        if "fraud_cases" in source.lower():
            # Filter out very short chunks (just headers or empty)
            if len(result.get("document", "").strip()) > 50:
                case_results.append(result)
                if len(case_results) >= n:
                    break
    
    # If we don't have enough from fraud_cases, also include fraud pattern and case investigation documents
    if len(case_results) < n:
        for result in results:
            if result in case_results:
                continue
            source = result.get("metadata", {}).get("source_path", "")
            doc_text = result.get("document", "").lower()
            
            # Include fraud pattern and case investigation documents
            if ("fraud_pattern" in source.lower() or "case_investigation" in source.lower()) and len(result.get("document", "").strip()) > 50:
                case_results.append(result)
                if len(case_results) >= n:
                    break
    
    # If still not enough, include other relevant results
    if len(case_results) < n:
        for result in results:
            if result not in case_results and len(result.get("document", "").strip()) > 50:
                case_results.append(result)
                if len(case_results) >= n:
                    break
    
    return case_results[:n]


def query_relevant_policies(
    fraud_probability: float,
    risk_bucket: str,
    n: int = 3,
    use_reranking: bool | None = None,
    use_multiquery: bool | None = None,
) -> List[Dict]:
    """
    Query for relevant policies and guidelines based on transaction risk.
    
    Args:
        fraud_probability: Model's fraud probability for this transaction
        risk_bucket: Risk classification (LOW, MEDIUM, HIGH)
        n: Number of policy documents to retrieve
    
    Returns:
        List of relevant policy/guideline documents
    """
    # Build query based on risk level
    query_parts = []
    
    if risk_bucket == "HIGH":
        query_parts.append("high risk transaction review procedure")
        query_parts.append("fraud investigation guidelines")
    elif risk_bucket == "MEDIUM":
        query_parts.append("medium risk transaction monitoring")
        query_parts.append("transaction verification procedure")
    else:
        query_parts.append("low risk transaction handling")
        query_parts.append("transaction approval guidelines")
    
    # Add probability-based context
    if fraud_probability > 0.7:
        query_parts.append("high fraud probability investigation")
    elif fraud_probability > 0.5:
        query_parts.append("suspicious activity review")
    
    query_text = " ".join(query_parts)
    
    # Determine if multi-query should be used
    if use_multiquery is None:
        use_multiquery = rag_multiquery_config.enabled
    
    # Determine if re-ranking should be used
    if use_reranking is None:
        use_reranking = rag_rerank_config.enabled
    
    # Query for relevant policies
    if use_multiquery:
        # Use multi-query retrieval
        from .rag_multiquery import multi_query_retrieval
        results = multi_query_retrieval(
            query_text,
            n_results=n,
            n_variations=rag_multiquery_config.n_query_variations,
            aggregation_method=rag_multiquery_config.aggregation_method,
            use_reranking=use_reranking,
        )
    elif use_reranking:
        # Use retrieve-and-rerank pipeline
        from .rag_rerank import retrieve_and_rerank
        results = retrieve_and_rerank(
            query_text,
            n_final=n,
            n_retrieve=rag_rerank_config.initial_retrieve_k,
            rerank_method=rag_rerank_config.method,
        )
    else:
        # Standard retrieval
        results = query_chroma(query_text, n_results=n * 2)
    
    # Filter to prioritize policy/guideline documents
    policy_results = []
    for result in results:
        source = result.get("metadata", {}).get("source_path", "")
        doc_text = result.get("document", "").strip()
        
        # Skip fraud_cases.txt - that's for similar cases, not policies
        if "fraud_cases" in source.lower():
            continue
        
        # Filter out very short chunks (just headers or empty)
        if len(doc_text) < 50:
            continue
        
        # Prioritize policy, AML, security, and risk assessment documents
        if any(keyword in source.lower() for keyword in [
            "policy", "aml", "security", "risk_assessment", "best_practices", 
            "monitoring", "framework", "procedure"
        ]):
            policy_results.append(result)
            if len(policy_results) >= n:
                break
    
    # If we don't have enough policy-specific results, include others (but not fraud_cases)
    if len(policy_results) < n:
        for result in results:
            if result in policy_results:
                continue
            source = result.get("metadata", {}).get("source_path", "")
            doc_text = result.get("document", "").strip()
            
            # Skip fraud_cases and very short chunks
            if "fraud_cases" in source.lower() or len(doc_text) < 50:
                continue
            
            policy_results.append(result)
            if len(policy_results) >= n:
                break
    
    return policy_results[:n]
