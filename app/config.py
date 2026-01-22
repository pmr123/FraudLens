"""
Project-wide configuration for FraudLens.

Centralising paths and simple settings here keeps other modules cleaner
and makes it easier to adjust behaviour later.
"""

from pathlib import Path
from dataclasses import dataclass


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RAG_DOCS_RAW_DIR = PROJECT_ROOT / "rag_docs" / "raw"
RAG_DOCS_PROCESSED_DIR = PROJECT_ROOT / "rag_docs" / "processed"


@dataclass
class ModelConfig:
    """Configuration for the fraud detection model."""

    # File names
    credit_card_csv: str = "creditcard.csv"
    model_filename: str = "fraud_xgb.joblib"

    # Training parameters (can be tuned later)
    test_size: float = 0.2
    random_state: int = 42
    scale_pos_weight: float = 1.0  # found by testing various values


@dataclass
class RagConfig:
    """Configuration for the RAG datastore."""

    collection_name: str = "fraud_policies_and_cases"
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class RAGSearchConfig:
    """Configuration for RAG search methods."""
    
    # Search method: "semantic", "keyword", or "hybrid"
    search_method: str = "hybrid"
    # Weight for semantic search in hybrid (0-1). Keyword weight = 1 - alpha
    hybrid_alpha: float = 0.7
    # Use Reciprocal Rank Fusion instead of weighted combination
    use_rrf: bool = False
    # RRF constant (typically 60)
    rrf_k: int = 60


@dataclass
class RAGRerankConfig:
    """Configuration for RAG re-ranking."""
    
    # Enable/disable re-ranking
    enabled: bool = True
    # Re-ranking method: "cross_encoder", "llm", or "features"
    method: str = "cross_encoder"
    # Number of documents to retrieve before re-ranking
    initial_retrieve_k: int = 20
    # Final number of documents after re-ranking
    rerank_top_k: int = 5
    # Cross-encoder model name (if using cross_encoder method)
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class RAGMultiQueryConfig:
    """Configuration for multi-query retrieval."""
    
    # Enable/disable multi-query retrieval
    enabled: bool = True
    # Number of query variations to generate
    n_query_variations: int = 3
    # Aggregation method: "average", "max", or "weighted"
    aggregation_method: str = "weighted"


@dataclass
class LLMConfig:
    """Configuration for Ollama LLM used in LangChain chains."""
    
    # Ollama settings
    ollama_base_url: str = "http://localhost:11434"  # Default Ollama API endpoint
    ollama_model: str = "llama3.2:3b"  # Small model that fits in 8GB GPU
    # Alternative models for 8GB: "phi3:mini" (3.8B), "gemma2:2b" (2B), "qwen2.5:1.5b" (1.5B)
    # Temperature for generation
    temperature: float = 0.0  # Lower temperature for more deterministic summaries


@dataclass
class MCPConfig:
    """Configuration for MCP (Model Context Protocol) integration."""
    
    # MCP server URL (for external data sources)
    server_url: str = "http://localhost:8000"  # Mock server for demo
    # Enable/disable MCP integration
    enabled: bool = True
    # Timeout for MCP requests (seconds)
    timeout: float = 5.0


@dataclass
class CalibrationConfig:
    """Configuration for probability calibration."""
    
    # Enable/disable calibration
    enabled: bool = True
    # Calibration method: "platt" (logistic regression) or "isotonic"
    method: str = "isotonic"
    # Number of cross-validation folds for calibration
    cv_folds: int = 5
    # Number of bins for calibration curve evaluation
    n_bins: int = 10


@dataclass
class UncertaintyConfig:
    """Configuration for uncertainty quantification."""
    
    # Enable/disable uncertainty quantification
    enabled: bool = True
    # Uncertainty method: "entropy" or "margin"
    method: str = "entropy"
    # Prediction interval method: "conformal" or "bootstrap"
    interval_method: str = "conformal"
    # Confidence level for prediction intervals (0-1)
    confidence_level: float = 0.95


model_config = ModelConfig()
rag_config = RagConfig()
rag_search_config = RAGSearchConfig()
rag_rerank_config = RAGRerankConfig()
rag_multiquery_config = RAGMultiQueryConfig()
llm_config = LLMConfig()
mcp_config = MCPConfig()
calibration_config = CalibrationConfig()
uncertainty_config = UncertaintyConfig()


@dataclass
class ActiveLearningConfig:
    """Configuration for active learning."""
    
    # Enable/disable active learning
    enabled: bool = True
    # Selection method: "entropy", "margin", or "diverse"
    method: str = "entropy"
    # Number of transactions to select for review
    n_select: int = 20
    # Weight for diversity in diverse selection (0-1)
    diversity_weight: float = 0.3


active_learning_config = ActiveLearningConfig()