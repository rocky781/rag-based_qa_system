"""
Generation Module
Handles generating answers using LLM with retrieved context.
"""

from typing import List, Optional, Any, Dict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnablePassthrough


class LLMProvider:
    """Base class for LLM providers."""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", temperature: float = 0.0):
        self.model_name = model_name
        self.temperature = temperature
    
    def generate(self, prompt: str) -> str:
        """Generate text from prompt."""
        pass


class OpenAIProvider(LLMProvider):
    """
    OpenAI LLM provider.
    """
    
    def __init__(
        self,
        model_name: str = "gpt-3.5-turbo",
        temperature: float = 0.0,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        max_tokens: Optional[int] = None
    ):
        super().__init__(model_name, temperature)
        
        kwargs = {
            "model": model_name,
            "temperature": temperature
        }
        
        if api_key:
            kwargs["openai_api_key"] = api_key
        if api_base:
            kwargs["openai_api_base"] = api_base
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        
        self.llm = ChatOpenAI(**kwargs)
    
    def generate(self, prompt: str) -> str:
        """Generate text from prompt."""
        return self.llm.invoke(prompt).content
    
    def get_llm(self) -> ChatOpenAI:
        """Get the underlying LLM object."""
        return self.llm


class PromptTemplateBuilder:
    """Build prompts for RAG question answering."""
    
    @staticmethod
    def build_qa_prompt(
        system_message: Optional[str] = None,
        question_template: Optional[str] = None
    ) -> ChatPromptTemplate:
        """
        Build a standard QA prompt.
        
        Args:
            system_message: System message defining the assistant's role
            question_template: Template for the question with context
        
        Returns:
            ChatPromptTemplate
        """
        if system_message is None:
            system_message = (
                "You are a helpful AI assistant. "
                "Use the following context to answer the user's question. "
                "If you don't know the answer based on the context, say so."
            )
        
        if question_template is None:
            question_template = (
                "Context:\n{context}\n\n"
                "Question: {question}\n\n"
                "Answer:"
            )
        
        messages = [
            ("system", system_message),
            ("human", question_template)
        ]
        
        return ChatPromptTemplate.from_messages(messages)
    
    @staticmethod
    def build_condense_prompt(
        system_message: Optional[str] = None
    ) -> PromptTemplate:
        """
        Build a prompt for condensing chat history.
        
        Args:
            system_message: System message for the condense prompt
        
        Returns:
            PromptTemplate
        """
        if system_message is None:
            system_message = (
                "Given the following conversation and a follow up question, "
                "rephrase the follow up question to be a standalone question."
            )
        
        template = (
            "{chat_history}\n\n"
            "Follow Up Question: {question}\n\n"
            "Standalone Question:"
        )
        
        return PromptTemplate.from_template(template)
    
    @staticmethod
    def build_stuff_prompt() -> ChatPromptTemplate:
        """
        Build a 'stuff' chain prompt that includes all context.
        
        Returns:
            ChatPromptTemplate
        """
        template = """Answer the question based on the context below.

Context:
{context}

Question: {question}

Answer:"""
        
        return PromptTemplate.from_template(template)


class RAGChain:
    """
    RAG chain that combines retrieval and generation.
    """
    
    def __init__(
        self,
        retriever: Any,
        llm: Any,
        prompt: Optional[ChatPromptTemplate] = None
    ):
        self.retriever = retriever
        self.llm = llm
        self.prompt = prompt or PromptTemplateBuilder.build_stuff_prompt()
        self.chain = None
    
    def build_stuff_chain(self) -> Runnable:
        """
        Build a 'stuff' chain that includes all retrieved docs in context.
        
        Returns:
            Runnable chain
        """
        def format_docs(docs: List[Any]) -> str:
            return "\n\n".join(doc.page_content for doc in docs)
        
        self.chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        
        return self.chain
    
    def build_map_reduce_chain(self) -> Runnable:
        """
        Build a 'map-reduce' chain that processes docs individually.
        
        Returns:
            Runnable chain
        """
        from langchain.chains import map_reduce
        
        def format_docs(docs: List[Any]) -> str:
            return "\n\n".join(doc.page_content for doc in docs)
        
        self.chain = (
            {"context": self.retriever, "question": RunnablePassthrough()}
            | map_reduce
        )
        
        return self.chain
    
    def invoke(self, question: str) -> str:
        """Invoke the chain with a question."""
        if self.chain is None:
            self.build_stuff_chain()
        
        return self.chain.invoke(question)
    
    def get_chain(self) -> Runnable:
        """Get the underlying chain."""
        if self.chain is None:
            self.build_stuff_chain()
        return self.chain


def create_rag_chain(
    retriever: Any,
    llm: Any,
    chain_type: str = "stuff",
    prompt: Optional[ChatPromptTemplate] = None
) -> RAGChain:
    """
    Factory function to create RAG chains.
    
    Args:
        retriever: The retriever to use
        llm: The LLM to use
        chain_type: Type of chain ("stuff", "map_reduce", "refine")
        prompt: Optional custom prompt
    
    Returns:
        RAGChain instance
    """
    chain = RAGChain(retriever, llm, prompt)
    
    if chain_type == "stuff":
        chain.build_stuff_chain()
    elif chain_type == "map_reduce":
        chain.build_map_reduce_chain()
    else:
        raise ValueError(f"Unknown chain type: {chain_type}")
    
    return chain
