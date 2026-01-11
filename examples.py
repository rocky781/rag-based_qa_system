"""
Example scripts for RAG system.
"""

import os


def example_basic_usage():
    """Example 1: Basic RAG usage."""
    print("\n" + "=" * 50)
    print("Example 1: Basic RAG Usage")
    print("=" * 50)
    
    from rag_app import create_rag_app
    from langchain_core.documents import Document
    
    api_key = os.environ.get("OPENAI_API_KEY")
    
    if not api_key:
        print("Skipping - requires OPENAI_API_KEY")
        return
    
    app = create_rag_app(openai_api_key=api_key)
    
    docs = [
        Document(
            page_content="Python is a high-level programming language.",
            metadata={"source": "python.txt"}
        ),
        Document(
            page_content="JavaScript is a scripting language for web development.",
            metadata={"source": "js.txt"}
        ),
    ]
    
    print("Documents:", [d.page_content for d in docs])


def example_web_loading():
    """Example 2: Loading from web."""
    print("\n" + "=" * 50)
    print("Example 2: Loading from Web")
    print("=" * 50)
    
    from rag_app import RAGApplication
    
    api_key = os.environ.get("OPENAI_API_KEY")
    
    if not api_key:
        print("Skipping - requires OPENAI_API_KEY")
        return
    
    app = RAGApplication(openai_api_key=api_key)
    
    urls = [
        "https://python.langchain.com/docs/get_started/introduction",
    ]
    
    print(f"Would load from: {urls}")


def example_custom_retrieval():
    """Example 3: Custom retrieval strategy."""
    print("\n" + "=" * 50)
    print("Example 3: Custom Retrieval")
    print("=" * 50)
    
    from retrieval import SimilarityScoreThreshold, MMRRetrieval
    
    print("Retrieval strategies available:")
    print("- SimilaritySearch: Standard similarity search")
    print("- SimilarityScoreThreshold: With score filtering")
    print("- MMRRetrieval: Maximum Marginal Relevance")


def example_different_chains():
    """Example 4: Different chain types."""
    print("\n" + "=" * 50)
    print("Example 4: Different Chain Types")
    print("=" * 50)
    
    from generation import PromptTemplateBuilder
    
    print("Chain types:")
    print("- stuff: Include all docs in context")
    print("- map_reduce: Process each doc separately")
    print("- refine: Iteratively refine answer")


def example_with_config():
    """Example 5: Using configuration."""
    print("\n" + "=" * 50)
    print("Example 5: Using Configuration")
    print("=" * 50)
    
    from config import RAGConfig, get_default_config
    
    config = get_default_config()
    
    print(f"Chunk size: {config.chunk_size}")
    print(f"Chunk overlap: {config.chunk_overlap}")
    print(f"Embedding model: {config.embedding_model}")
    print(f"LLM model: {config.llm_model}")
    print(f"Retrieval k: {config.retrieval_k}")


def example_utilities():
    """Example 6: Using utilities."""
    print("\n" + "=" * 50)
    print("Example 6: Using Utilities")
    print("=" * 50)
    
    from utils import create_fake_documents, get_document_stats
    
    docs = create_fake_documents(n=5)
    stats = get_document_stats(docs)
    
    print(f"Created {stats['num_documents']} documents")
    print(f"Total words: {stats['total_words']}")
    print(f"Unique sources: {stats['unique_sources']}")


def run_all_examples():
    """Run all examples."""
    print("RAG System Examples")
    print("=" * 50)
    
    examples = [
        example_basic_usage,
        example_web_loading,
        example_custom_retrieval,
        example_different_chains,
        example_with_config,
        example_utilities,
    ]
    
    for example in examples:
        try:
            example()
        except Exception as e:
            print(f"Error in {example.__name__}: {e}")
    
    print("\n" + "=" * 50)
    print("All examples completed!")
    print("=" * 50)


if __name__ == "__main__":
    run_all_examples()
