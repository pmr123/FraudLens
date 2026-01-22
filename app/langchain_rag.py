"""
LangChain integration for RAG with intelligent summarization and report generation.

This module provides:
- RetrievalQA chains for generating summaries of retrieved documents
- Prompt templates for structured review reports
- Ollama LLM integration for local inference
"""

from __future__ import annotations

import os
from typing import List, Dict, Optional

# LangChain imports with fallbacks for different versions
# Initialize variables first to avoid NameError
LANGCHAIN_AVAILABLE = False
PromptTemplate = None
RetrievalQA = None
LLMChain = None
BaseRetriever = object
Document = None

try:
    from langchain.chains import RetrievalQA, LLMChain
    from langchain.prompts import PromptTemplate
    from langchain.schema import BaseRetriever, Document
    LANGCHAIN_AVAILABLE = True
except ImportError:
    try:
        from langchain.chains import RetrievalQA, LLMChain
        from langchain import PromptTemplate
        from langchain.schema import BaseRetriever, Document
        LANGCHAIN_AVAILABLE = True
    except ImportError:
        LANGCHAIN_AVAILABLE = False
        BaseRetriever = object
        Document = type('Document', (), {
            '__init__': lambda self, page_content, metadata=None: (
                setattr(self, 'page_content', page_content) or 
                setattr(self, 'metadata', metadata or {})
            )
        })

# Ensure PromptTemplate is always defined (fallback if import failed)
if PromptTemplate is None:
    class PromptTemplate:
        def __init__(self, template, input_variables):
            self.template = template
            self.input_variables = input_variables
        def format(self, **kwargs):
            return self.template.format(**kwargs)

# Import OllamaLLM from langchain-ollama package
from langchain_ollama import OllamaLLM
Ollama = OllamaLLM

from .config import RAG_DOCS_PROCESSED_DIR, rag_config, llm_config
from .rag import query_chroma


def get_llm():
    """
    Get Ollama LLM instance.
    Raises an error if Ollama is not available.
    """
    if Ollama is None:
        raise ImportError(
            "Ollama is not available. Please install langchain-ollama: "
            "pip install langchain-ollama"
        )
    
    try:
        return Ollama(
            base_url=llm_config.ollama_base_url,
            model=llm_config.ollama_model,
            temperature=llm_config.temperature,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to connect to Ollama: {e}\n"
            f"Please ensure:\n"
            f"  1. Ollama is installed: https://ollama.ai\n"
            f"  2. Model is pulled: ollama pull {llm_config.ollama_model}\n"
            f"  3. Ollama is running on {llm_config.ollama_base_url}"
        ) from e


class ChromaRetriever(BaseRetriever):
    """
    LangChain retriever wrapper for ChromaDB.
    """
    
    def __init__(self, n_results: int = 5):
        self.n_results = n_results
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Retrieve relevant documents from ChromaDB."""
        results = query_chroma(query, n_results=self.n_results)
        documents = []
        for result in results:
            doc = Document(
                page_content=result["document"],
                metadata=result.get("metadata", {})
            )
            documents.append(doc)
        return documents
    
    async def aget_relevant_documents(self, query: str) -> List[Document]:
        """Async version (not implemented, returns sync result)."""
        return self.get_relevant_documents(query)


def summarize_retrieved_documents(
    query: str,
    retrieved_docs: List[Dict],
    doc_type: str = "cases"
) -> str:
    """
    Generate intelligent summaries of retrieved documents using LangChain.
    
    Args:
        query: Original query that retrieved the documents
        retrieved_docs: List of retrieved document dictionaries
        doc_type: Type of documents ("cases" or "policies")
    
    Returns:
        Generated summary string
    """
    if not retrieved_docs:
        return "No relevant documents found."
    
    # Create retriever from retrieved docs
    documents = [
        Document(
            page_content=doc["document"],
            metadata=doc.get("metadata", {})
        )
        for doc in retrieved_docs
    ]
    
    # Create a simple retriever that returns our documents
    class SimpleRetriever(BaseRetriever):
        def get_relevant_documents(self, query: str) -> List[Document]:
            return documents
        
        async def aget_relevant_documents(self, query: str) -> List[Document]:
            return documents
    
    retriever = SimpleRetriever()
    llm = get_llm()
    
    # Create prompt template based on document type
    if doc_type == "cases":
        prompt_template = """Based on the following similar fraud cases, provide a concise summary of the key patterns and indicators that are relevant to the current transaction.

Context: {context}

Query: {question}

Provide a summary that highlights:
1. Common patterns across these cases
2. Key fraud indicators
3. How these cases relate to the current transaction

Summary:"""
    else:  # policies
        prompt_template = """Based on the following policy documents and guidelines, provide a concise summary of the relevant procedures and recommendations for reviewing this transaction.

Context: {context}

Query: {question}

Provide a summary that highlights:
1. Relevant review procedures
2. Risk assessment guidelines
3. Recommended actions based on policy

Summary:"""
    
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    # Create RetrievalQA chain if LangChain is available
    if LANGCHAIN_AVAILABLE:
        try:
            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=False,
                chain_type_kwargs={"prompt": prompt}
            )
            result = qa_chain.run(query)
            return result
        except Exception as e:
            # Fall through to direct LLM call
            pass
    
    # Fallback: Use LLM directly with prompt
    try:
        context = "\n\n".join([doc["document"] for doc in retrieved_docs])
        full_prompt = prompt_template.format(context=context, question=query)
        return llm(full_prompt)
    except Exception as e:
        # Final fallback
        return f"Retrieved {len(retrieved_docs)} relevant {doc_type}. " + \
               "Review the individual documents for detailed information."


def generate_review_report(
    transaction_features: Dict,
    fraud_probability: float,
    risk_bucket: str,
    shap_summary: Optional[str] = None,
    similar_cases_summary: Optional[str] = None,
    policies_summary: Optional[str] = None,
    human_decision: Optional[str] = None,
    reviewer_notes: Optional[str] = None
) -> str:
    """
    Generate a structured review report using LangChain prompt templates.
    
    Args:
        transaction_features: Transaction feature dictionary
        fraud_probability: Model's fraud probability
        risk_bucket: Risk classification (LOW/MEDIUM/HIGH)
        shap_summary: Summary of SHAP explanations
        similar_cases_summary: Summary of similar cases
        policies_summary: Summary of relevant policies
        human_decision: Human reviewer's decision (if available)
        reviewer_notes: Reviewer's notes (if available)
    
    Returns:
        Generated review report as string
    """
    llm = get_llm()
    
    # Build context string
    amount = transaction_features.get("Amount", "N/A")
    time = transaction_features.get("Time", "N/A")
    
    # Build comprehensive context with all available information
    context_parts = []
    
    # Transaction details
    context_parts.append("=== TRANSACTION DETAILS ===")
    if isinstance(amount, (int, float)):
        context_parts.append(f"Amount: ${amount:.2f}")
    else:
        context_parts.append(f"Amount: {amount}")
    context_parts.append(f"Time: {time}")
    context_parts.append(f"Fraud Probability: {fraud_probability:.4f} ({fraud_probability*100:.2f}%)")
    context_parts.append(f"Risk Classification: {risk_bucket}")
    
    # SHAP analysis
    if shap_summary:
        context_parts.append(f"\n=== KEY FEATURE CONTRIBUTIONS (SHAP Analysis) ===")
        context_parts.append(shap_summary)
        context_parts.append("\n(Positive values increase fraud risk, negative values decrease fraud risk)")
    
    # Similar cases - this is critical for comparison
    if similar_cases_summary and similar_cases_summary.strip() and len(similar_cases_summary.strip()) > 20:
        context_parts.append(f"\n=== SIMILAR HISTORICAL FRAUD CASES ===")
        context_parts.append(similar_cases_summary)
        context_parts.append("\n(Compare the current transaction with these similar cases to identify patterns)")
    else:
        context_parts.append(f"\n=== SIMILAR HISTORICAL FRAUD CASES ===")
        context_parts.append("No similar cases summary available. This transaction may be unique or no matching cases were found in the knowledge base.")
    
    # Policy guidelines
    if policies_summary and policies_summary.strip() and len(policies_summary.strip()) > 20:
        context_parts.append(f"\n=== RELEVANT POLICY GUIDELINES ===")
        context_parts.append(policies_summary)
        context_parts.append("\n(Apply these guidelines to determine the appropriate action for this transaction)")
    else:
        context_parts.append(f"\n=== RELEVANT POLICY GUIDELINES ===")
        context_parts.append("No policy summary available. Use standard fraud review procedures.")
    
    # Human feedback if available
    if human_decision:
        context_parts.append(f"\n=== HUMAN REVIEWER INPUT ===")
        context_parts.append(f"Human Decision: {human_decision}")
    if reviewer_notes:
        context_parts.append(f"Reviewer Notes: {reviewer_notes}")
    
    context = "\n".join(context_parts)
    
    # Create prompt template with detailed analysis instructions
    report_template = """You are a fraud analyst reviewing a suspicious transaction. Analyze the following information and generate a comprehensive fraud review report.

Transaction Details:
{context}

Your task is to:
1. Compare this transaction with the similar cases provided in the Similar Cases Summary
2. Identify specific patterns, similarities, and differences between this transaction and historical fraud cases
3. Analyze how the policy guidelines apply to this specific transaction
4. Provide actionable insights based on the SHAP feature contributions

Generate a detailed report with the following sections:

EXECUTIVE SUMMARY
- Transaction overview (amount, time, key characteristics)
- Risk level and fraud probability
- Key concern or red flag in one sentence

MODEL ANALYSIS
- Fraud probability interpretation (what does {fraud_probability} mean in context?)
- Key contributing features from SHAP analysis (explain what these features indicate)
- Why the model flagged this transaction

SIMILAR CASES COMPARISON
- How does this transaction compare to the similar cases?
- What specific patterns match between this transaction and historical fraud cases?
- What are the key similarities? (amount ranges, timing patterns, feature values, etc.)
- Are there any differences that might indicate this is legitimate?
- Based on the similar cases, what is the likelihood this is fraud?

POLICY GUIDELINES ANALYSIS
- Which policies are most relevant to this transaction?
- What do the policies recommend for this risk level?
- What actions should be taken according to policy?

RECOMMENDATION
- Specific recommendation: APPROVE, BLOCK, or ESCALATE
- Reasoning based on the analysis above
- Suggested next steps (if any)

Report:"""
    
    # Format the prompt with fraud_probability for the template
    formatted_template = report_template.replace("{fraud_probability}", f"{fraud_probability:.4f}")
    
    # Create LLM chain if LangChain is available
    if LANGCHAIN_AVAILABLE and LLMChain is not None:
        try:
            prompt = PromptTemplate(
                template=formatted_template,
                input_variables=["context"]
            )
            chain = LLMChain(llm=llm, prompt=prompt)
            report = chain.run(context=context)
            if report and len(report.strip()) > 50:  # Ensure we got a real response
                return report
        except Exception as e:
            # Fall through to direct LLM call
            print(f"Warning: LLMChain failed, trying direct call: {e}")
            import traceback
            traceback.print_exc()
    
    # Fallback: Use LLM directly with formatted prompt
    try:
        full_prompt = formatted_template.format(context=context)
        # Call the LLM (works for both OllamaLLM and regular Ollama)
        if hasattr(llm, 'invoke'):
            # New LangChain interface
            result = llm.invoke(full_prompt)
            if hasattr(result, 'content'):
                report = result.content
            else:
                report = str(result)
            if report and len(report.strip()) > 50:  # Ensure we got a real response
                return report
        elif hasattr(llm, '__call__'):
            # Direct call interface (Ollama)
            report = str(llm(full_prompt))
            if report and len(report.strip()) > 50:  # Ensure we got a real response
                return report
        else:
            raise ValueError("LLM object doesn't support invoke or __call__")
    except Exception as e:
        # Log the error for debugging
        print(f"Warning: LLM call failed, using fallback report: {e}")
        import traceback
        traceback.print_exc()
    
    # Final fallback to template-based report
    return _generate_fallback_report(
        transaction_features, fraud_probability, risk_bucket,
        shap_summary, similar_cases_summary, policies_summary,
        human_decision, reviewer_notes
    )


def _generate_fallback_report(
    transaction_features: Dict,
    fraud_probability: float,
    risk_bucket: str,
    shap_summary: Optional[str],
    similar_cases_summary: Optional[str],
    policies_summary: Optional[str],
    human_decision: Optional[str],
    reviewer_notes: Optional[str]
) -> str:
    """Generate a fallback report using template when LLM is unavailable."""
    amount = transaction_features.get("Amount", "N/A")
    time = transaction_features.get("Time", "N/A")
    
    report = f"""FRAUD REVIEW REPORT
{'=' * 50}

EXECUTIVE SUMMARY
Transaction Amount: ${amount:.2f} (if numeric) or {amount}
Transaction Time: {time}
Fraud Probability: {fraud_probability:.4f}
Risk Classification: {risk_bucket}

MODEL ANALYSIS
The model has assigned a fraud probability of {fraud_probability:.4f}, classifying this transaction as {risk_bucket} risk.
"""
    
    if shap_summary:
        report += f"\nKey Contributing Features:\n{shap_summary}\n"
    
    if similar_cases_summary:
        report += f"\nSIMILAR CASES ANALYSIS\n{similar_cases_summary}\n"
    
    if policies_summary:
        report += f"\nPOLICY GUIDELINES\n{policies_summary}\n"
    
    if human_decision:
        report += f"\nHUMAN REVIEWER DECISION\n{human_decision}\n"
    
    if reviewer_notes:
        report += f"\nREVIEWER NOTES\n{reviewer_notes}\n"
    
    report += f"\nRECOMMENDATION\nBased on the {risk_bucket} risk classification, "
    if risk_bucket == "HIGH":
        report += "immediate review and potential blocking is recommended."
    elif risk_bucket == "MEDIUM":
        report += "human review is required to make a final decision."
    else:
        report += "this transaction appears to be low risk and may be approved."
    
    return report
