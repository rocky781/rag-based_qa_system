# Constants for RAG system

# Default values
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_EMBEDDING_MODEL = "text-embedding-ada-002"
DEFAULT_LLM_MODEL = "gpt-3.5-turbo"
DEFAULT_LLM_TEMPERATURE = 0.0
DEFAULT_RETRIEVAL_K = 4
DEFAULT_VECTOR_STORE_TYPE = "chroma"

# File extensions
SUPPORTED_TEXT_EXTENSIONS = [".txt", ".md", ".csv", ".json"]
SUPPORTED_DOCUMENT_EXTENSIONS = [".pdf", ".doc", ".docx"]

# API limits
MAX_DOCUMENT_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_EMBEDDING_BATCH_SIZE = 1000

# Prompt templates
DEFAULT_SYSTEM_PROMPT = """You are a helpful AI assistant. 
Use the following context to answer the user's question.
If you don't know the answer based on the context, say so."""

DEFAULT_QUESTION_TEMPLATE = """Context:
{context}

Question: {question}

Answer:"""

# Vector store settings
CHROMA_COLLECTION_NAME = "langchain"
FAISS_INDEX_NAME = "faiss_index"

# Logging
DEFAULT_LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
