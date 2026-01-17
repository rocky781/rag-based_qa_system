"""
Vector Store Module
Handles storing and retrieving document embeddings.
"""

from typing import List, Optional, Any
from langchain_community.vectorstores import Chroma, FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class VectorStore:
    """Base class for vector stores."""
    
    def __init__(self, embeddings: Embeddings):
        self.embeddings = embeddings
    
    def add_documents(self, documents: List[Document]):
        """Add documents to the vector store."""
        pass
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents."""
        pass
    
    def similarity_search_with_score(
        self, query: str, k: int = 4
    ) -> List[tuple]:
        """Search for similar documents with scores."""
        pass


class ChromaVectorStore(VectorStore):
    """
    Chroma vector store implementation.
    """
    
    def __init__(
        self,
        embeddings: Embeddings,
        persist_directory: Optional[str] = None,
        collection_name: str = "langchain"
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        kwargs = {"embedding_function": embeddings}
        
        if persist_directory:
            kwargs["persist_directory"] = persist_directory
        
        self.vector_store = Chroma(**kwargs)
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to the vector store."""
        self.vector_store.add_documents(documents)
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents."""
        return self.vector_store.similarity_search(query, k=k)
    
    def similarity_search_with_score(
        self, query: str, k: int = 4
    ) -> List[tuple]:
        """Search for similar documents with scores."""
        return self.vector_store.similarity_search_with_score(query, k=k)
    
    def as_retriever(self, search_type: str = "similarity", k: int = 4):
        """Return vector store as a retriever."""
        return self.vector_store.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k}
        )
    
    def persist(self) -> None:
        """Persist the vector store to disk."""
        if self.persist_directory:
            self.vector_store.persist()


class FAISSVectorStore(VectorStore):
    """
    FAISS vector store implementation.
    """
    
    def __init__(
        self,
        embeddings: Embeddings,
        index_path: Optional[str] = None
    ):
        self.index_path = index_path
        self.vector_store = None
        self._embeddings = embeddings
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to the vector store."""
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        self.vector_store = FAISS.from_texts(
            texts=texts,
            embedding=self._embeddings,
            metadatas=metadatas
        )
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents."""
        return self.vector_store.similarity_search(query, k=k)
    
    def similarity_search_with_score(
        self, query: str, k: int = 4
    ) -> List[tuple]:
        """Search for similar documents with scores."""
        return self.vector_store.similarity_search_with_score(query, k=k)
    
    def as_retriever(self, search_type: str = "similarity", k: int = 4):
        """Return vector store as a retriever."""
        return self.vector_store.as_retriever(search_kwargs={"k": k})
    
    def save_local(self, path: str) -> None:
        """Save the vector store to disk."""
        self.vector_store.save_local(path)
    
    @staticmethod
    def load_local(path: str, embeddings: Embeddings) -> "FAISSVectorStore":
        """Load a vector store from disk."""
        vector_store = FAISSVectorStore(embeddings=embeddings)
        vector_store.vector_store = FAISS.load_local(path, embeddings)
        return vector_store


def create_vector_store(
    store_type: str = "chroma",
    embeddings: Optional[Embeddings] = None,
    **kwargs
) -> VectorStore:
    """
    Factory function to create vector stores.
    
    Args:
        store_type: Type of vector store ("chroma", "faiss")
        embeddings: Embeddings provider
        **kwargs: Additional arguments for the vector store
    
    Returns:
        VectorStore instance
    """
    if embeddings is None:
        raise ValueError("embeddings is required")
    
    if store_type == "chroma":
        return ChromaVectorStore(embeddings=embeddings, **kwargs)
    elif store_type == "faiss":
        return FAISSVectorStore(embeddings=embeddings, **kwargs)
    else:
        raise ValueError(f"Unknown store type: {store_type}")
