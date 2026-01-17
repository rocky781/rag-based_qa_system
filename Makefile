# Makefile for RAG System

.PHONY: help install test run clean

help:
	@echo "RAG System - Available Commands"
	@echo "==============================="
	@echo "make install    - Install dependencies"
	@echo "make test       - Run tests"
	@echo "make run        - Run demo"
	@echo "make examples   - Run examples"
	@echo "make clean      - Clean generated files"
	@echo "make setup      - Run setup script"

install:
	pip install -r requirements.txt

test:
	python -m pytest test_rag.py -v

run:
	python demo.py

run-mock:
	python demo.py --mock

examples:
	python examples.py

setup:
	python setup.py

clean:
	rm -rf __pycache__/
	rm -rf .pytest_cache/
	rm -rf chroma_db/
	rm -rf data/*.db
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

lint:
	python -m pylint **/*.py || true

format:
	python -m black *.py || true
