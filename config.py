"""
Configuration module for RAG system.
"""

from typing import Optional
from dataclasses import dataclass


@dataclass
class RAGConfig:
    """Configuration for RAG system."""
    
    # Document processing
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # Embeddings
    embedding_model: str = "text-embedding-ada-002"
    
    # LLM
    llm_model: str = "gpt-3.5-turbo"
    llm_temperature: float = 0.0
    max_tokens: Optional[int] = None
    
    # Retrieval
    retrieval_k: int = 4
    retrieval_strategy: str = "similarity"
    score_threshold: float = 0.5
    
    # Vector store
    vector_store_type: str = "chroma"
    persist_directory: Optional[str] = None
    
    # Chain type
    chain_type: str = "stuff"
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_model": self.embedding_model,
            "llm_model": self.llm_model,
            "llm_temperature": self.llm_temperature,
            "retrieval_k": self.retrieval_k,
            "retrieval_strategy": self.retrieval_strategy,
            "vector_store_type": self.vector_store_type,
            "chain_type": self.chain_type
        }
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "RAGConfig":
        """Create from dictionary."""
        return cls(**config_dict)


@dataclass
class OpenAIConfig:
    """OpenAI API configuration."""
    
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    organization: Optional[str] = None
    max_retries: int = 3
    timeout: int = 60
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "api_key": self.api_key,
            "api_base": self.api_base,
            "organization": self.organization,
            "max_retries": self.max_retries,
            "timeout": self.timeout
        }


@dataclass
class ChromaConfig:
    """ChromaDB configuration."""
    
    persist_directory: str = "./chroma_db"
    collection_name: str = "langchain"
    distance_metric: str = "cosine"
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "persist_directory": self.persist_directory,
            "collection_name": self.collection_name,
            "distance_metric": self.distance_metric
        }


def get_default_config() -> RAGConfig:
    """Get default RAG configuration."""
    return RAGConfig()


def load_config(config_path: str) -> RAGConfig:
    """Load configuration from file."""
    import json
    
    with open(config_path, "r") as f:
        config_dict = json.load(f)
    
    return RAGConfig.from_dict(config_dict)


def save_config(config: RAGConfig, config_path: str) -> None:
    """Save configuration to file."""
    import json
    
    with open(config_path, "w") as f:
        json.dump(config.to_dict(), f, indent=2)
