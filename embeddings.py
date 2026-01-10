"""
Embeddings Module
Handles creating embeddings for document chunks.
"""

from typing import List, Optional, Any
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings


class EmbeddingsProvider:
    """Base class for embeddings providers."""
    
    def __init__(self, model_name: str = "text-embedding-ada-002"):
        self.model_name = model_name
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Create embeddings for texts."""
        pass
    
    def embed_query(self, query: str) -> List[float]:
        """Embed a single query."""
        pass


class OpenAIEmbeddingsProvider(EmbeddingsProvider):
    """
    OpenAI embeddings provider using text-embedding-ada-002.
    """
    
    def __init__(
        self,
        model_name: str = "text-embedding-ada-002",
        api_key: Optional[str] = None,
        openai_api_base: Optional[str] = None
    ):
        super().__init__(model_name)
        
        kwargs = {"model": model_name}
        
        if api_key:
            kwargs["openai_api_key"] = api_key
        if openai_api_base:
            kwargs["openai_api_base"] = openai_api_base
        
        self.embeddings = OpenAIEmbeddings(**kwargs)
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Create embeddings for a list of texts."""
        return self.embeddings.embed_documents(texts)
    
    def embed_query(self, query: str) -> List[float]:
        """Embed a single query."""
        return self.embeddings.embed_query(query)


class HuggingFaceEmbeddingsProvider(EmbeddingsProvider):
    """
    HuggingFace embeddings provider using sentence-transformers.
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs: Optional[dict] = None,
        encode_kwargs: Optional[dict] = None
    ):
        super().__init__(model_name)
        
        if model_kwargs is None:
            model_kwargs = {"device": "cpu"}
        
        if encode_kwargs is None:
            encode_kwargs = {"normalize_embeddings": True}
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs
        )
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Create embeddings for a list of texts."""
        return self.embeddings.embed_documents(texts)
    
    def embed_query(self, query: str) -> List[float]:
        """Embed a single query."""
        return self.embeddings.embed_query(query)


def create_embeddings_provider(
    provider: str = "openai",
    **kwargs
) -> EmbeddingsProvider:
    """
    Factory function to create embeddings providers.
    
    Args:
        provider: Provider name ("openai", "huggingface")
        **kwargs: Additional arguments for the provider
    
    Returns:
        EmbeddingsProvider instance
    """
    if provider == "openai":
        return OpenAIEmbeddingsProvider(**kwargs)
    elif provider == "huggingface":
        return HuggingFaceEmbeddingsProvider(**kwargs)
    else:
        raise ValueError(f"Unknown provider: {provider}")
