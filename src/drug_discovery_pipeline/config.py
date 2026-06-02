"""
Configuration module for the Drug Discovery Pipeline.

Defines all configurable parameters including:
- Ollama remote/local endpoints and health check settings
- Model selection (embeddings + LLM) and context window limits
- Feature flags for optional modules (docking, synthesis, patent search)
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class OllamaConfig:
    """Ollama server connection configuration with automatic failover."""

    REMOTE_URL: str = "http://remote-server:11434/v1"
    LOCAL_URL: str = "http://localhost:11434/v1"
    HEALTH_CHECK_TIMEOUT: int = 5
    MAX_RETRIES: int = 3
    REQUEST_TIMEOUT: int = 120
    BACKOFF_BASE: float = 1.5


@dataclass(frozen=True)
class ModelConfig:
    """LLM and embedding model configuration."""

    EMBEDDING_MODEL: str = "nomic-embed-text"
    LLM_MODEL: str = "qwen2.5:32b"
    ALTERNATIVE_LLM_MODEL: str = "gemma2:27b"
    MAX_CONTEXT_TOKENS: int = 8000  # Budget per single LLM call
    MAX_TOTAL_CONTEXT: int = 32000  # Model's full context window
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9
    TOP_K: int = 50
    JSON_RETRY_ATTEMPTS: int = 3


@dataclass(frozen=True)
class FeatureFlags:
    """Toggle optional pipeline stages."""

    ENABLE_CHEMICAL_SYNTHESIS: bool = False  # Synthesis route proposal
    ENABLE_DOCKING: bool = True  # AutoDock Vina binding affinity
    ENABLE_PATENT_SEARCH: bool = True  # PatentsView API lookup
    STRICT_JSON_MODE: bool = True  # Enforce JSON-only LLM output
    ENABLE_LITERATURE_SEARCH: bool = True  # PubMed/semantic search
    USE_MOCK_DOCKING: bool = False  # Fallback when Vina unavailable


@dataclass(frozen=True)
class ChromaDBConfig:
    """Vector store persistence settings."""

    PERSIST_DIR: str = "data/vectorstore"
    COLLECTION_NAME: str = "literature_embeddings"
    EMBEDDING_DIM: int = 768  # nomic-embed-text dimensionality
    TOP_K: int = 20
    BATCH_SIZE: int = 50


@dataclass(frozen=True)
class PipelineConfig:
    """Master configuration aggregating all sub-configs."""

    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    features: FeatureFlags = field(default_factory=FeatureFlags)
    chroma: ChromaDBConfig = field(default_factory=ChromaDBConfig)
    output_dir: str = "outputs"
    log_dir: str = "outputs"
    pipeline_version: str = "1.0.0"


# Singleton instance used across modules
config = PipelineConfig()
