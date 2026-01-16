# Type hints for RAG system

from typing import TypeAlias

# Document types
Document: TypeAlias = "langchain_core.documents.Document"
DocumentList: TypeAlias = list[Document]

# Embedding types
Embeddings: TypeAlias = "langchain_core.embeddings.Embeddings"
EmbeddingVector: TypeAlias = list[float]
EmbeddingMatrix: TypeAlias = list[EmbeddingVector]

# Vector store types
VectorStore: TypeAlias = "langchain_core.vectorstores.VectorStore"

# LLM types
LLM: TypeAlias = "langchain_core.language_models.llms.BaseLLM"
BaseChatModel: TypeAlias = "langchain_core.chat_models.BaseChatModel"

# Chain types
Chain: TypeAlias = "langchain_core.runnables.Runnable"

# Config types
ConfigDict: TypeAlias = dict[str, any]
