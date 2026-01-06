# RAG-based Q&A System

A Retrieval Augmented Generation system with vector databases built using LangChain.

## Overview

This project implements a complete RAG (Retrieval Augmented Generation) system that allows you to:
- Load documents from various sources (text files, web pages, directories)
- Split documents into chunks
- Create embeddings using OpenAI or HuggingFace
- Store embeddings in vector databases (ChromaDB, FAISS)
- Retrieve relevant documents using different strategies
- Generate answers using LLMs

## Features

- **Multiple Document Loaders**: Support for text files, web pages, and directories
- **Flexible Text Splitting**: Recursive and character-based text splitters
- **Multiple Embedding Providers**: OpenAI and HuggingFace embeddings
- **Vector Database Support**: ChromaDB and FAISS
- **Retrieval Strategies**: Similarity search, MMR, score threshold
- **Chain Types**: Stuff, map-reduce chains

## Installation

```bash
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
export OPENAI_API_KEY=your_api_key_here
```

## Quick Start

```python
from rag_app import create_rag_app

# Create the RAG application
app = create_rag_app()

# Load documents
app.load_documents("data/my_documents.txt")

# Process documents
app.process_documents()

# Create vector store
app.create_vector_store()

# Set up QA chain
app.setup_qa_chain()

# Query
answer = app.query("What is the content about?")
print(answer)
```

## Project Structure

```
rag-based_qa_system/
├── rag_app.py           # Main RAG application
├── rag_system.py        # Base RAG system class
├── document_loader.py   # Document loading utilities
├── text_splitter.py     # Text splitting utilities
├── embeddings.py        # Embedding providers
├── vector_store.py      # Vector database implementations
├── retrieval.py        # Retrieval strategies
├── generation.py       # LLM and chain generation
├── config.py           # Configuration management
├── utils.py            # Utility functions
├── demo.py             # Demo script
├── examples.py         # Usage examples
└── requirements.txt    # Python dependencies
```

## Usage Examples

### Loading Documents

```python
# From text file
app.load_documents("data/document.txt", loader_type="text")

# From web pages
app.load_web_pages(["https://example.com/article"])

# From directory
app.load_documents("data/", loader_type="directory")
```

### Different Retrieval Strategies

```python
# Standard similarity search
app.setup_qa_chain(k=4)

# With score threshold
from retrieval import SimilarityScoreThreshold
```

### Using Configuration

```python
from config import RAGConfig, get_default_config

config = get_default_config()
config.chunk_size = 500
config.embedding_model = "text-embedding-3-small"
```

## Demo

Run the demo:

```bash
python demo.py
```

Or with mock data (no API key required):

```bash
python demo.py --mock
```

Run examples:

```bash
python examples.py
```

## Configuration

Key configuration options:

- `chunk_size`: Size of text chunks (default: 1000)
- `chunk_overlap`: Overlap between chunks (default: 200)
- `embedding_model`: Embedding model (default: text-embedding-ada-002)
- `llm_model`: LLM model (default: gpt-3.5-turbo)
- `vector_store_type`: ChromaDB or FAISS

## Credits

Based on the LangChain RAG from Scratch tutorial:
- YouTube: https://www.youtube.com/watch?v=sVcwVQRHIc8
- GitHub: https://github.com/langchain-ai/rag-from-scratch
