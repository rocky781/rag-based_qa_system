"""
Demo script for RAG-based Q&A System
Shows how to use the system with sample documents.
"""

import os
from rag_app import create_rag_app


def create_sample_documents():
    """Create sample documents for demonstration."""
    sample_text = """
    LangChain is a framework for developing applications powered by large language models (LLMs).
    
    It provides tools and abstractions that make it easier to build applications with LLMs.
    LangChain enables features like:
    
    1. Prompt Management: Easy management and optimization of prompts
    2. Chains: Sequences of calls to LLMs or other utilities
    3. Agents: Let LLMs decide which actions to take
    4. Memory: State persistence between chain calls
    5. Indexes: Combine LLMs with your own data
    
    Retrieval Augmented Generation (RAG) is a technique that combines
    retrieval-based and generation-based models. It allows LLMs to
    access external knowledge bases for more accurate responses.
    
    Vector databases are specialized databases that store and query
    high-dimensional vector embeddings. They are commonly used in
    RAG systems to enable semantic search over large document collections.
    
    Popular vector databases include:
    - ChromaDB: Open-source embedding database
    - Pinecone: Managed vector database
    - Weaviate: Open-source vector search engine
    - FAISS: Facebook AI Similarity Search
    
    Embeddings are numerical representations of text that capture
    semantic meaning. They transform text into vectors where similar
    texts are close together in vector space.
    """
    
    os.makedirs("data", exist_ok=True)
    
    with open("data/sample.txt", "w") as f:
        f.write(sample_text)
    
    print("Created sample documents in data/sample.txt")


def run_demo():
    """Run the RAG system demo."""
    print("=" * 60)
    print("RAG-based Q&A System Demo")
    print("=" * 60)
    
    api_key = os.environ.get("OPENAI_API_KEY")
    
    if not api_key:
        print("\nWarning: OPENAI_API_KEY not set!")
        print("Setting up with mock data for demonstration...\n")
        return
    
    create_sample_documents()
    
    print("\n1. Creating RAG application...")
    app = create_rag_app(
        openai_api_key=api_key,
        embedding_model="text-embedding-ada-002",
        llm_model="gpt-3.5-turbo"
    )
    
    print("\n2. Loading documents...")
    app.load_documents("data/sample.txt", loader_type="text")
    
    print("\n3. Processing documents...")
    app.process_documents()
    
    print("\n4. Creating vector store...")
    app.create_vector_store(persist=False)
    
    print("\n5. Setting up QA chain...")
    app.setup_qa_chain(k=3)
    
    print("\n6. Running queries...\n")
    
    questions = [
        "What is LangChain?",
        "What is RAG?",
        "What are vector databases?"
    ]
    
    for question in questions:
        print(f"Question: {question}")
        print("-" * 40)
        
        try:
            answer = app.query(question)
            print(f"Answer: {answer}\n")
        except Exception as e:
            print(f"Error: {e}\n")
    
    print("\n7. Testing document retrieval...")
    docs = app.get_retrieved_documents("What is LangChain?", k=2)
    
    print(f"\nRetrieved {len(docs)} documents:")
    for i, doc in enumerate(docs, 1):
        print(f"\n--- Document {i} ---")
        print(doc.page_content[:200] + "...")


def demo_with_mock_data():
    """Demo with mock embeddings (no API key required)."""
    print("\n" + "=" * 60)
    print("RAG System with Mock Data")
    print("=" * 60)
    
    from langchain_core.documents import Document
    from embeddings import HuggingFaceEmbeddingsProvider
    
    print("\n1. Creating embeddings provider...")
    embeddings = HuggingFaceEmbeddingsProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    print("\n2. Creating sample documents...")
    docs = [
        Document(
            page_content="LangChain is a framework for building applications with LLMs.",
            metadata={"source": "doc1"}
        ),
        Document(
            page_content="RAG combines retrieval and generation for better answers.",
            metadata={"source": "doc2"}
        ),
        Document(
            page_content="Vector databases store embeddings for semantic search.",
            metadata={"source": "doc3"}
        ),
    ]
    
    print(f"Created {len(docs)} documents")
    
    print("\n3. Creating vector store...")
    from vector_store import ChromaVectorStore
    
    vector_store = ChromaVectorStore(embeddings=embeddings)
    vector_store.add_documents(docs)
    
    print("\n4. Testing retrieval...")
    query = "Tell me about LangChain"
    results = vector_store.similarity_search(query, k=2)
    
    print(f"\nQuery: {query}")
    print(f"Retrieved {len(results)} documents:\n")
    
    for i, doc in enumerate(results, 1):
        print(f"Document {i}: {doc.page_content}\n")
    
    print("\nDemo complete!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--mock":
        demo_with_mock_data()
    else:
        run_demo()
