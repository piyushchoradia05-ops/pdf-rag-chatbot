# PDF Q&A / RAG Chatbot

Local-first Retrieval-Augmented Generation (RAG) chatbot built with Streamlit, LangChain, FAISS, and Ollama (llama3.2 + nomic-embed-text).

## Features
- Multi-PDF ingestion with page and filename metadata
- Recursive chunking with adjustable size and overlap
- Semantic search via FAISS with metadata filtering
- Grounded streaming answers with source citations

## Run Locally
1. pip install -r requirements.txt
2. ollama pull llama3.2
3. ollama pull nomic-embed-text
4. streamlit run app.py
