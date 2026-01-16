"""
Utilities module for RAG system.
"""

import os
from typing import List, Optional, Any, Dict
from langchain_core.documents import Document


def format_documents(docs: List[Document], separator: str = "\n\n") -> str:
    """
    Format documents into a single string.
    
    Args:
        docs: List of documents
        separator: Separator between documents
    
    Returns:
        Formatted string
    """
    return separator.join(doc.page_content for doc in docs)


def get_source_metadata(doc: Document) -> Dict[str, Any]:
    """
    Get metadata from a document.
    
    Args:
        doc: Document
    
    Returns:
        Metadata dictionary
    """
    return doc.metadata


def create_document_from_text(
    text: str,
    source: str,
    metadata: Optional[Dict[str, Any]] = None
) -> Document:
    """
    Create a document from text.
    
    Args:
        text: Text content
        source: Source identifier
        metadata: Additional metadata
    
    Returns:
        Document
    """
    if metadata is None:
        metadata = {}
    
    metadata["source"] = source
    
    return Document(page_content=text, metadata=metadata)


def batch_documents(
    documents: List[Document],
    batch_size: int
) -> List[List[Document]]:
    """
    Batch documents into smaller groups.
    
    Args:
        documents: List of documents
        batch_size: Size of each batch
    
    Returns:
        List of document batches
    """
    batches = []
    for i in range(0, len(documents), batch_size):
        batches.append(documents[i:i + batch_size])
    return batches


def filter_documents_by_source(
    documents: List[Document],
    source: str
) -> List[Document]:
    """
    Filter documents by source.
    
    Args:
        documents: List of documents
        source: Source to filter by
    
    Returns:
        Filtered documents
    """
    return [doc for doc in documents if doc.metadata.get("source") == source]


def get_document_stats(documents: List[Document]) -> Dict[str, Any]:
    """
    Get statistics about documents.
    
    Args:
        documents: List of documents
    
    Returns:
        Statistics dictionary
    """
    total_chars = sum(len(doc.page_content) for doc in documents)
    total_words = sum(len(doc.page_content.split()) for doc in documents)
    
    sources = set(doc.metadata.get("source", "unknown") for doc in documents)
    
    return {
        "num_documents": len(documents),
        "total_characters": total_chars,
        "total_words": total_words,
        "avg_chars_per_doc": total_chars // len(documents) if documents else 0,
        "avg_words_per_doc": total_words // len(documents) if documents else 0,
        "unique_sources": len(sources)
    }


def load_environment_vars(prefix: str = "RAG_") -> Dict[str, str]:
    """
    Load environment variables with a specific prefix.
    
    Args:
        prefix: Prefix for environment variables
    
    Returns:
        Dictionary of environment variables
    """
    env_vars = {}
    
    for key, value in os.environ.items():
        if key.startswith(prefix):
            clean_key = key[len(prefix):]
            env_vars[clean_key] = value
    
    return env_vars


def validate_api_key(api_key: Optional[str], provider: str = "openai") -> bool:
    """
    Validate API key.
    
    Args:
        api_key: API key to validate
        provider: Provider name
    
    Returns:
        True if valid, False otherwise
    """
    if not api_key:
        return False
    
    if provider.lower() == "openai":
        return api_key.startswith("sk-")
    
    return True


def create_fake_documents(n: int = 10) -> List[Document]:
    """
    Create fake documents for testing.
    
    Args:
        n: Number of documents to create
    
    Returns:
        List of fake documents
    """
    import random
    
    topics = [
        "machine learning",
        "natural language processing",
        "computer vision",
        "deep learning",
        "artificial intelligence",
        "data science",
        "neural networks",
        "transformers"
    ]
    
    templates = [
        "This document is about {topic}. It covers the fundamentals and advanced concepts.",
        "{topic} is an important area of study in modern AI applications.",
        "Learn about {topic} and how it's transforming the technology industry.",
        "This tutorial explores {topic} with practical examples and code.",
    ]
    
    documents = []
    
    for i in range(n):
        topic = random.choice(topics)
        template = random.choice(templates)
        content = template.format(topic=topic)
        
        doc = Document(
            page_content=content,
            metadata={"source": f"doc_{i}", "topic": topic}
        )
        documents.append(doc)
    
    return documents
