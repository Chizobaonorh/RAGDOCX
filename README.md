# 📘 RAG Chatbot with DOCX Support

This project is a Retrieval-Augmented Generation (RAG) chatbot that allows users to upload and query .docx files. The system:

Reads and chunks .docx documents

Vectorizes the chunks using OpenAI embeddings

Stores vectors in a ChromaDB vector database

Retrieves relevant chunks at query time

Feeds retrieved context into an OpenAI chat model

Returns accurate, context-aware answers

## ✨ Features

📂 Supports .docx documents

📊 Vector storage via ChromaDB

🔍 Top-k semantic search on documents

🤖 Chat interface powered by Gradio

🧠 Context-aware answers strictly based on the document content