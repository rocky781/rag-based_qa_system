"""
Document Loader Module
Handles loading documents from various sources.
"""

from typing import List, Any, Optional
from abc import ABC, abstractmethod


class DocumentLoader(ABC):
    """Abstract base class for document loaders."""
    
    @abstractmethod
    def load(self, source: str) -> List[Any]:
        """Load documents from a source."""
        pass


class WebBaseLoader(DocumentLoader):
    """Load documents from web pages."""
    
    def __init__(self, urls: List[str]):
        self.urls = urls
    
    def load(self) -> List[Any]:
        """Load documents from web URLs."""
        from langchain_community.document_loaders import WebBaseLoader as LangChainWebBaseLoader
        
        loader = LangChainWebBaseLoader(web_paths=self.urls)
        documents = loader.load()
        return documents


class TextLoader(DocumentLoader):
    """Load documents from text files."""
    
    def __init__(self, file_path: str, encoding: str = "utf-8"):
        self.file_path = file_path
        self.encoding = encoding
    
    def load(self) -> List[Any]:
        """Load documents from a text file."""
        from langchain_core.documents import Document
        
        with open(self.file_path, "r", encoding=self.encoding) as f:
            content = f.read()
        
        doc = Document(page_content=content, metadata={"source": self.file_path})
        return [doc]


class DirectoryLoader(DocumentLoader):
    """Load all documents from a directory."""
    
    def __init__(self, directory: str, glob_pattern: str = "**/*.txt"):
        self.directory = directory
        self.glob_pattern = glob_pattern
    
    def load(self) -> List[Any]:
        """Load all documents from a directory."""
        import os
        from langchain_core.documents import Document
        
        documents = []
        for root, _, files in os.walk(self.directory):
            for file in files:
                if file.endswith('.txt'):
                    file_path = os.path.join(root, file)
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    doc = Document(page_content=content, metadata={"source": file_path})
                    documents.append(doc)
        
        return documents


def load_documents(source: str, loader_type: str = "text") -> List[Any]:
    """
    Convenience function to load documents.
    
    Args:
        source: Path or URL
        loader_type: Type of loader ("text", "web", "directory")
    
    Returns:
        List of documents
    """
    if loader_type == "text":
        loader = TextLoader(source)
    elif loader_type == "web":
        loader = WebBaseLoader([source])
    elif loader_type == "directory":
        loader = DirectoryLoader(source)
    else:
        raise ValueError(f"Unknown loader type: {loader_type}")
    
    return loader.load()
