"""
Exception classes for RAG system.
"""


class RAGSystemError(Exception):
    """Base exception for RAG system."""
    pass


class DocumentLoadError(RAGSystemError):
    """Error loading documents."""
    pass


class EmbeddingError(RAGSystemError):
    """Error creating embeddings."""
    pass


class VectorStoreError(RAGSystemError):
    """Error with vector store."""
    pass


class RetrievalError(RAGSystemError):
    """Error during retrieval."""
    pass


class GenerationError(RAGSystemError):
    """Error during generation."""
    pass


class ConfigurationError(RAGSystemError):
    """Error in configuration."""
    pass


class APIKeyError(RAGSystemError):
    """Error with API key."""
    pass
