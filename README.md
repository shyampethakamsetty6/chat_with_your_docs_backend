# Chat with Your Docs - Backend API

FastAPI backend for document Q&A using Groq LLM and ChromaDB.

## Features

- **Document Processing**: Upload and process PDF, DOCX, TXT, MD files
- **Vector Search**: Semantic search using ChromaDB and embeddings
- **AI Responses**: Generate answers using Groq LLM
- **User Isolation**: Separate document collections per user
- **RESTful API**: Clean, documented API endpoints

## Quick Start

### Prerequisites
- Python 3.9+
- Groq API key (free at [console.groq.com](https://console.groq.com))

### Installation

1. **Install dependencies**
   ```bash
   uv sync
   ```

2. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env and add your GROQ_API_KEY
   ```

3. **Start the server**
   ```bash
   ./start.sh
   ```

The API will be available at:
- **API**: http://localhost:8000
- **Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

## API Endpoints

### Upload
- `POST /api/upload` - Upload and process documents
- `GET /api/upload/documents/{user_id}` - Get user's documents
- `DELETE /api/upload/documents/{user_id}` - Delete user's documents
- `GET /api/upload/stats` - Get vector store statistics

### Query
- `POST /api/query` - Query documents with AI
- `POST /api/query/stream` - Stream query responses
- `GET /api/health/llm` - Check LLM service health
- `GET /api/health/embedder` - Check embedding service health
- `GET /api/health/vectorstore` - Check vector store health

## Configuration

Environment variables in `.env`:

```env
# Groq API Configuration
GROQ_API_KEY=your_groq_api_key_here

# ChromaDB Configuration
CHROMA_PERSIST_DIRECTORY=chroma_store

# Upload Configuration
UPLOAD_DIR=uploads
MAX_FILE_SIZE=10485760

# Embedding Configuration
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# LLM Configuration
GROQ_MODEL=llama3-8b-8192
MAX_TOKENS=2048
TEMPERATURE=0.1

# Vector Search Configuration
TOP_K_RESULTS=5
```

## Development

```bash
# Install dependencies
uv sync

# Start development server
uv run python start.py

# Run with auto-reload
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Production Deployment

### Using Docker
```bash
docker build -t chatwithdocs-backend .
docker run -p 8000:8000 --env-file .env chatwithdocs-backend
```

### Manual Deployment
```bash
# Install Gunicorn
uv add gunicorn

# Start production server
uv run gunicorn app.main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   FastAPI       │    │   ChromaDB      │    │   Groq LLM      │
│   Backend       │◄──►│   Vector Store  │    │   API           │
│                 │    │                 │    │                 │
│ - Document Proc.│    │ - Embeddings    │    │ - Text          │
│ - API Endpoints │    │ - Similarity    │    │   Generation    │
│ - User Mgmt     │    │   Search        │    │ - Context Aware │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## CORS Configuration

The backend is configured to accept requests from any origin (`allow_origins=["*"]`) to support separate frontend deployment. For production, consider restricting this to specific domains.

## Health Checks

Monitor the health of your services:

```bash
# Overall health
curl http://localhost:8000/health

# LLM service
curl http://localhost:8000/api/health/llm

# Embedding service
curl http://localhost:8000/api/health/embedder

# Vector store
curl http://localhost:8000/api/health/vectorstore
``` 