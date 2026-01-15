"""
Tests for RAG system components.
"""

import pytest
from langchain_core.documents import Document


def test_document_creation():
    """Test creating a document."""
    doc = Document(
        page_content="Test content",
        metadata={"source": "test"}
    )
    
    assert doc.page_content == "Test content"
    assert doc.metadata["source"] == "test"


def test_format_documents():
    """Test formatting documents."""
    from utils import format_documents
    
    docs = [
        Document(page_content="First", metadata={}),
        Document(page_content="Second", metadata={}),
    ]
    
    result = format_documents(docs, separator=" | ")
    
    assert "First" in result
    assert "Second" in result
    assert " | " in result


def test_get_document_stats():
    """Test getting document statistics."""
    from utils import get_document_stats
    
    docs = [
        Document(page_content="Hello world", metadata={}),
        Document(page_content="Test document", metadata={}),
    ]
    
    stats = get_document_stats(docs)
    
    assert stats["num_documents"] == 2
    assert stats["total_words"] == 4


def test_create_fake_documents():
    """Test creating fake documents."""
    from utils import create_fake_documents
    
    docs = create_fake_documents(n=5)
    
    assert len(docs) == 5
    assert all(isinstance(doc, Document) for doc in docs)


def test_rag_config_defaults():
    """Test RAG configuration defaults."""
    from config import RAGConfig
    
    config = RAGConfig()
    
    assert config.chunk_size == 1000
    assert config.chunk_overlap == 200
    assert config.embedding_model == "text-embedding-ada-002"
    assert config.llm_model == "gpt-3.5-turbo"
    assert config.retrieval_k == 4


def test_rag_config_to_dict():
    """Test converting config to dictionary."""
    from config import RAGConfig
    
    config = RAGConfig(chunk_size=500, retrieval_k=10)
    config_dict = config.to_dict()
    
    assert config_dict["chunk_size"] == 500
    assert config_dict["retrieval_k"] == 10


def test_validate_api_key():
    """Test API key validation."""
    from utils import validate_api_key
    
    assert not validate_api_key(None)
    assert not validate_api_key("")
    assert validate_api_key("sk-abc123")


def test_filter_documents_by_source():
    """Test filtering documents by source."""
    from utils import filter_documents_by_source
    
    docs = [
        Document(page_content="Doc 1", metadata={"source": "a"}),
        Document(page_content="Doc 2", metadata={"source": "b"}),
        Document(page_content="Doc 3", metadata={"source": "a"}),
    ]
    
    filtered = filter_documents_by_source(docs, "a")
    
    assert len(filtered) == 2


def test_batch_documents():
    """Test batching documents."""
    from utils import batch_documents
    
    docs = [
        Document(page_content=f"Doc {i}", metadata={})
        for i in range(10)
    ]
    
    batches = batch_documents(docs, batch_size=3)
    
    assert len(batches) == 4
    assert len(batches[0]) == 3
    assert len(batches[-1]) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
