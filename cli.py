"""
Command-line interface for RAG system.
"""

import argparse
import os
import sys


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="RAG-based Q&A System CLI"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Create command
    create_parser = subparsers.add_parser("create", help="Create a new RAG app")
    create_parser.add_argument(
        "--name",
        default="my_rag_app",
        help="Name of the RAG application"
    )
    create_parser.add_argument(
        "--embeddings",
        default="openai",
        choices=["openai", "huggingface"],
        help="Embedding provider"
    )
    
    # Query command
    query_parser = subparsers.add_parser("query", help="Query the RAG system")
    query_parser.add_argument(
        "question",
        help="Question to ask"
    )
    query_parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="Number of documents to retrieve"
    )
    
    # Index command
    index_parser = subparsers.add_parser("index", help="Index documents")
    index_parser.add_argument(
        "path",
        help="Path to documents"
    )
    index_parser.add_argument(
        "--type",
        default="text",
        choices=["text", "web", "directory"],
        help="Document type"
    )
    
    args = parser.parse_args()
    
    if args.command == "create":
        print(f"Creating RAG app: {args.name}")
        print(f"Using embeddings: {args.embeddings}")
    
    elif args.command == "query":
        if not os.environ.get("OPENAI_API_KEY"):
            print("Error: OPENAI_API_KEY not set")
            sys.exit(1)
        
        print(f"Question: {args.question}")
        print(f"Retrieving {args.k} documents...")
        print("(Query execution requires setup)")
    
    elif args.command == "index":
        print(f"Indexing documents from: {args.path}")
        print(f"Document type: {args.type}")
        print("(Indexing requires setup)")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
