"""
Retrieval Module
Handles retrieving relevant documents from the vector store.
"""

from typing import List, Optional, Any, Callable
from langchain_core.documents import Document
from langchain_core.retrievers import RetrieverLike


class RetrievalStrategy:
    """Base class for retrieval strategies."""
    
    def __init__(self, vector_store: Any, k: int = 4):
        self.vector_store = vector_store
        self.k = k
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Get relevant documents for a query."""
        pass


class SimilaritySearch(RetrievalStrategy):
    """
    Standard similarity search retrieval.
    Returns the most similar documents based on cosine similarity.
    """
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Get relevant documents using similarity search."""
        return self.vector_store.similarity_search(query, k=self.k)


class SimilarityScoreThreshold(RetrievalStrategy):
    """
    Similarity search with score threshold.
    Only returns documents above a certain similarity threshold.
    """
    
    def __init__(
        self,
        vector_store: Any,
        k: int = 4,
        score_threshold: float = 0.5
    ):
        super().__init__(vector_store, k)
        self.score_threshold = score_threshold
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Get relevant documents above the score threshold."""
        docs_with_scores = self.vector_store.similarity_search_with_score(
            query, k=self.k
        )
        
        filtered_docs = [
            doc for doc, score in docs_with_scores
            if score < (1 - self.score_threshold)
        ]
        
        return filtered_docs


class MMRRetrieval(RetrievalStrategy):
    """
    Maximum Marginal Relevance retrieval.
    Balances relevance with diversity in the results.
    """
    
    def __init__(
        self,
        vector_store: Any,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5
    ):
        super().__init__(vector_store, k)
        self.fetch_k = fetch_k
        self.lambda_mult = lambda_mult
    
    def get_relevant_documents(self) -> List[Document]:
        """Get relevant documents using MMR."""
        return self.vector_store.search(
            query="",
            search_type="mmr",
            k=self.k,
            fetch_k=self.fetch_k,
            lambda_mult=self.lambda_mult
        )


class EnsembleRetrieval:
    """
    Ensemble retrieval combining multiple retrievers.
    """
    
    def __init__(self, retrievers: List[RetrievalStrategy], weights: Optional[List[float]] = None):
        self.retrievers = retrievers
        
        if weights is None:
            weights = [1.0 / len(retrievers)] * len(retrievers)
        
        self.weights = weights
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Get relevant documents from ensemble of retrievers."""
        all_docs = []
        
        for retriever, weight in zip(self.retrievers, self.weights):
            docs = retriever.get_relevant_documents(query)
            for doc in docs:
                doc.metadata["weight"] = weight
            all_docs.extend(docs)
        
        unique_docs = {}
        for doc in all_docs:
            source = doc.metadata.get("source", "")
            if source not in unique_docs:
                unique_docs[source] = doc
        
        return list(unique_docs.values())


class SelfQueryRetrieval(RetrievalStrategy):
    """
    Self-querying retrieval using LLM to extract filters.
    """
    
    def __init__(
        self,
        vector_store: Any,
        llm: Any,
        k: int = 4,
        metadata_field_info: Optional[List[dict]] = None
    ):
        super().__init__(vector_store, k)
        self.llm = llm
        self.metadata_field_info = metadata_field_info or []
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Get relevant documents using self-querying."""
        from langchain.retrievers import SelfQueryRetriever
        from langchain.chains.query_constructor.base import AttributeInfo
        
        field_info = [
            AttributeInfo(**field) for field in self.metadata_field_info
        ]
        
        retriever = SelfQueryRetriever.from_llm(
            self.llm,
            self.vector_store,
            field_info,
            enable_limit=True
        )
        
        return retriever.invoke(query)


def create_retriever(
    vector_store: Any,
    strategy: str = "similarity",
    k: int = 4,
    **kwargs
) -> RetrievalStrategy:
    """
    Factory function to create retrievers.
    
    Args:
        vector_store: The vector store to use
        strategy: Retrieval strategy ("similarity", "mmr", "score_threshold")
        k: Number of documents to retrieve
        **kwargs: Additional arguments for specific strategy
    
    Returns:
        RetrievalStrategy instance
    """
    if strategy == "similarity":
        return SimilaritySearch(vector_store, k=k)
    elif strategy == "mmr":
        return MMRRetrieval(vector_store, k=k, **kwargs)
    elif strategy == "score_threshold":
        return SimilarityScoreThreshold(vector_store, k=k, **kwargs)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
