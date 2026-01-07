"""
RAG-based Q&A System
A Retrieval Augmented Generation system with vector databases.
"""

from rag_app import RAGApplication, create_rag_app
from document_loader import load_documents
from text_splitter import create_text_splitter
from embeddings import create_embeddings_provider
from vector_store import create_vector_store
from retrieval import create_retriever
from generation import RAGChain, create_rag_chain
from config import RAGConfig, get_default_config
from utils import format_documents, create_fake_documents

__version__ = "1.0.0"

__all__ = [
    "RAGApplication",
    "create_rag_app",
    "load_documents",
    "create_text_splitter",
    "create_embeddings_provider",
    "create_vector_store",
    "create_retriever",
    "RAGChain",
    "create_rag_chain",
    "RAGConfig",
    "get_default_config",
    "format_documents",
    "create_fake_documents",
]
