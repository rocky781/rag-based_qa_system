"""
Text Splitter Module
Handles splitting documents into chunks for embedding.
"""

from typing import List, Any, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.text_splitter import CharacterTextSplitter
from langchain_core.documents import Document


class TextSplitter:
    """Base class for text splitters."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        pass


class RecursiveTextSplitter(TextSplitter):
    """
    Split text recursively by characters.
    This is the recommended text splitter for generic text.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None,
        keep_separator: bool = True
    ):
        super().__init__(chunk_size, chunk_overlap)
        
        if separators is None:
            separators = [
                "\n\n",
                "\n",
                " ",
                ".",
                ",",
                "",
            ]
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            keep_separator=keep_separator
        )
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        return self.splitter.split_documents(documents)


class CharacterTextSplitter_(TextSplitter):
    """
    Split text by characters.
    Simple but effective for basic use cases.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separator: str = "\n"
    ):
        super().__init__(chunk_size, chunk_overlap)
        self.separator = separator
        
        self.splitter = CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator=separator
        )
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        return self.splitter.split_documents(documents)


def create_text_splitter(
    splitter_type: str = "recursive",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    **kwargs
) -> TextSplitter:
    """
    Factory function to create text splitters.
    
    Args:
        splitter_type: Type of splitter ("recursive", "character")
        chunk_size: Size of each chunk
        chunk_overlap: Overlap between chunks
        **kwargs: Additional arguments for specific splitter
    
    Returns:
        TextSplitter instance
    """
    if splitter_type == "recursive":
        return RecursiveTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            **kwargs
        )
    elif splitter_type == "character":
        return CharacterTextSplitter_(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown splitter type: {splitter_type}")
