"""
Main RAG Application
Complete RAG-based Q&A System implementation.
"""

import os
from typing import List, Optional, Dict, Any
from document_loader import load_documents, TextLoader, WebBaseLoader
from text_splitter import create_text_splitter
from embeddings import create_embeddings_provider
from vector_store import create_vector_store
from retrieval import create_retriever
from generation import OpenAIProvider, PromptTemplateBuilder, RAGChain


class RAGApplication:
    """
    Complete RAG-based Q&A System.
    """
    
    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        embedding_model: str = "text-embedding-ada-002",
        llm_model: str = "gpt-3.5-turbo",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        vector_store_type: str = "chroma",
        persist_directory: Optional[str] = None
    ):
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vector_store_type = vector_store_type
        self.persist_directory = persist_directory
        
        self.documents = []
        self.splits = []
        self.vector_store = None
        self.llm = None
        self.chain = None
        
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize the core components."""
        self.embeddings = create_embeddings_provider(
            "openai",
            model_name=self.embedding_model,
            api_key=self.openai_api_key
        )
        
        self.text_splitter = create_text_splitter(
            "recursive",
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
    
    def load_documents(self, source: str, loader_type: str = "text") -> None:
        """
        Load documents from a source.
        
        Args:
            source: Path or URL
            loader_type: Type of loader ("text", "web", "directory")
        """
        self.documents = load_documents(source, loader_type)
        print(f"Loaded {len(self.documents)} documents")
    
    def load_web_pages(self, urls: List[str]) -> None:
        """
        Load documents from web pages.
        
        Args:
            urls: List of URLs to load
        """
        loader = WebBaseLoader(urls)
        self.documents = loader.load()
        print(f"Loaded {len(self.documents)} web pages")
    
    def process_documents(self) -> None:
        """Split documents into chunks."""
        if not self.documents:
            raise ValueError("No documents loaded. Call load_documents first.")
        
        self.splits = self.text_splitter.split_documents(self.documents)
        print(f"Split into {len(self.splits)} chunks")
    
    def create_vector_store(self, persist: bool = True) -> None:
        """
        Create vector store from document chunks.
        
        Args:
            persist: Whether to persist the vector store
        """
        if not self.splits:
            raise ValueError("No document splits. Call process_documents first.")
        
        if persist and self.persist_directory:
            self.vector_store = create_vector_store(
                self.vector_store_type,
                self.embeddings,
                persist_directory=self.persist_directory
            )
        else:
            self.vector_store = create_vector_store(
                self.vector_store_type,
                self.embeddings
            )
        
        self.vector_store.add_documents(self.splits)
        print(f"Created vector store with {len(self.splits)} embeddings")
    
    def load_vector_store(self) -> None:
        """Load an existing vector store from disk."""
        if not self.persist_directory:
            raise ValueError("No persist directory specified")
        
        if self.vector_store_type == "chroma":
            from vector_store import ChromaVectorStore
            self.vector_store = ChromaVectorStore(
                embeddings=self.embeddings,
                persist_directory=self.persist_directory
            )
        elif self.vector_store_type == "faiss":
            from vector_store import FAISSVectorStore
            self.vector_store = FAISSVectorStore.load_local(
                self.persist_directory,
                self.embeddings
            )
    
    def setup_qa_chain(
        self,
        chain_type: str = "stuff",
        k: int = 4,
        custom_prompt: Optional[Any] = None
    ) -> None:
        """
        Set up the QA chain.
        
        Args:
            chain_type: Type of chain ("stuff", "map_reduce")
            k: Number of documents to retrieve
            custom_prompt: Optional custom prompt
        """
        if not self.vector_store:
            raise ValueError("No vector store. Create or load one first.")
        
        retriever = self.vector_store.as_retriever(k=k)
        
        self.llm = OpenAIProvider(
            model_name=self.llm_model,
            api_key=self.openai_api_key
        )
        
        if custom_prompt:
            self.chain = RAGChain(retriever, self.llm.get_llm(), custom_prompt)
        else:
            self.chain = RAGChain(retriever, self.llm.get_llm())
        
        self.chain.build_stuff_chain()
        print(f"Set up {chain_type} QA chain")
    
    def query(self, question: str) -> str:
        """
        Query the RAG system.
        
        Args:
            question: The question to ask
        
        Returns:
            The generated answer
        """
        if not self.chain:
            raise ValueError("QA chain not set up. Call setup_qa_chain first.")
        
        return self.chain.invoke(question)
    
    def get_retrieved_documents(self, question: str, k: int = 4) -> List[Any]:
        """
        Get retrieved documents for a question.
        
        Args:
            question: The question
            k: Number of documents to retrieve
        
        Returns:
            List of retrieved documents
        """
        if not self.vector_store:
            raise ValueError("No vector store. Create or load one first.")
        
        return self.vector_store.similarity_search(question, k=k)


def create_rag_app(
    openai_api_key: Optional[str] = None,
    embedding_model: str = "text-embedding-ada-002",
    llm_model: str = "gpt-3.5-turbo",
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> RAGApplication:
    """
    Factory function to create a RAG application.
    
    Args:
        openai_api_key: OpenAI API key
        embedding_model: Embedding model name
        llm_model: LLM model name
        chunk_size: Chunk size for text splitting
        chunk_overlap: Chunk overlap for text splitting
    
    Returns:
        RAGApplication instance
    """
    return RAGApplication(
        openai_api_key=openai_api_key,
        embedding_model=embedding_model,
        llm_model=llm_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )


if __name__ == "__main__":
    print("RAG-based Q&A System")
    print("A Retrieval Augmented Generation system with vector databases.")
    
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("\nWarning: OPENAI_API_KEY not set in environment.")
        print("Please set it or pass it when creating the RAG application.")
