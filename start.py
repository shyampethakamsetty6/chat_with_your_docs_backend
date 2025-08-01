#!/usr/bin/env python3
"""
Chat with Your Docs - Backend Server
FastAPI backend for document Q&A using Groq LLM and ChromaDB
"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app", 
        host="0.0.0.0", 
        port=8000,
        reload=True
    ) 