from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import uuid

from app.services.embedder import Embedder
from app.services.vectorstore import ChromaVectorStore
from app.services.llm import GroqLLM

router = APIRouter()

# Initialize services
embedder = Embedder()
vectorstore = ChromaVectorStore()
llm = GroqLLM()

class QueryRequest(BaseModel):
    user_id: str
    query: str
    doc_ids: Optional[List[str]] = None
    top_k: Optional[int] = None

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    query_id: str
    user_id: str

@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query documents and get AI-generated response."""
    try:
        # Generate query ID for tracking
        query_id = str(uuid.uuid4())
        
        # Create embedding for the query
        query_embedding = embedder.embed_text(request.query)
        
        # Build filter for search - always filter by user_id first
        filter_dict = {"user_id": request.user_id}
        
        # Search for relevant documents
        search_results = vectorstore.search(
            query_embedding=query_embedding,
            n_results=request.top_k or 5,
            filter_dict=filter_dict
        )
        
        if not search_results or not search_results.get('documents'):
            return QueryResponse(
                answer="I couldn't find any relevant information in your documents to answer this question.",
                sources=[],
                query_id=query_id,
                user_id=request.user_id
            )
        
        # Process search results
        relevant_docs = []
        relevant_metadatas = []
        relevant_distances = []
        
        # Ensure search_results is a dictionary
        if not isinstance(search_results, dict):
            search_results = {
                'documents': search_results if isinstance(search_results, list) else [],
                'metadatas': [],
                'distances': [],
                'ids': []
            }
        
        # Extract documents and metadata - handle nested lists from ChromaDB
        documents = search_results.get('documents', [])
        metadatas = search_results.get('metadatas', [])
        distances = search_results.get('distances', [])
        
        # Flatten nested lists if needed
        if metadatas and isinstance(metadatas[0], list):
            metadatas = metadatas[0]
        if documents and isinstance(documents[0], list):
            documents = documents[0]
        if distances and isinstance(distances[0], list):
            distances = distances[0]
        
        # Filter by specific document IDs if requested
        if request.doc_ids:
            for i, metadata in enumerate(metadatas):
                if metadata and isinstance(metadata, dict):
                    doc_id = metadata.get('doc_id')
                    if doc_id in request.doc_ids:
                        # Extract the actual document text
                        doc_text = documents[i] if i < len(documents) else ""
                        relevant_docs.append(doc_text)
                        relevant_metadatas.append(metadata)
                        if distances and i < len(distances):
                            relevant_distances.append(distances[i])
                        else:
                            relevant_distances.append(0.0)
        else:
            # Use all search results
            for i, doc in enumerate(documents):
                relevant_docs.append(doc)
                
                # Extract metadata
                metadata = metadatas[i] if i < len(metadatas) else {}
                relevant_metadatas.append(metadata)
                
                # Extract distance
                if distances and i < len(distances):
                    relevant_distances.append(distances[i])
                else:
                    relevant_distances.append(0.0)
        
        if not relevant_docs:
            return QueryResponse(
                answer="I couldn't find any relevant information in the specified documents to answer this question.",
                sources=[],
                query_id=query_id,
                user_id=request.user_id
            )
        
        # Generate response using LLM
        try:
            answer = llm.generate_response(
                query=request.query,
                context=relevant_docs
            )
        except Exception as llm_error:
            answer = "I'm having trouble generating a response right now. Please try again later."
        
        # Prepare sources information
        sources = []
        for i, metadata in enumerate(relevant_metadatas):
            source = {
                "filename": metadata.get('filename', 'Unknown'),
                "doc_id": metadata.get('doc_id', ''),
                "chunk_index": metadata.get('chunk_index', 0),
                "text": relevant_docs[i][:200] + "..." if len(relevant_docs[i]) > 200 else relevant_docs[i],
                "similarity": 1 - relevant_distances[i] if relevant_distances and i < len(relevant_distances) else None
            }
            sources.append(source)
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            query_id=query_id,
            user_id=request.user_id
        )
        
    except Exception as e:
        # Return a proper error response instead of raising HTTPException
        return QueryResponse(
            answer=f"Sorry, I encountered an error while processing your query: {str(e)}",
            sources=[],
            query_id=str(uuid.uuid4()),
            user_id=request.user_id
        )

@router.post("/query/stream")
async def query_documents_stream(request: QueryRequest):
    """Stream query response (for real-time chat)."""
    try:
        # Create embedding for the query
        query_embedding = embedder.embed_text(request.query)
        
        # Build filter for search - always filter by user_id first
        filter_dict = {"user_id": request.user_id}
        
        # Search for relevant documents
        search_results = vectorstore.search(
            query_embedding=query_embedding,
            n_results=request.top_k or 5,
            filter_dict=filter_dict
        )
        
        # Ensure search_results is a dictionary
        if not isinstance(search_results, dict):
            search_results = {
                'documents': search_results if isinstance(search_results, list) else [],
                'metadatas': [],
                'distances': [],
                'ids': []
            }
        
        if not search_results or not search_results.get('documents'):
            return {
                "answer": "I couldn't find any relevant information in your documents to answer this question.",
                "sources": []
            }
        
        # Process search results - handle nested lists from ChromaDB
        documents = search_results.get('documents', [])
        metadatas = search_results.get('metadatas', [])
        relevant_docs = []
        relevant_metadatas = []
        
        # Flatten nested lists if needed
        if metadatas and isinstance(metadatas[0], list):
            metadatas = metadatas[0]
        if documents and isinstance(documents[0], list):
            documents = documents[0]
        
        # Filter by specific document IDs if requested
        if request.doc_ids:
            for i, metadata in enumerate(metadatas):
                if metadata and isinstance(metadata, dict) and metadata.get('doc_id') in request.doc_ids:
                    # Extract the actual document text
                    doc_text = documents[i] if i < len(documents) else ""
                    relevant_docs.append(doc_text)
                    relevant_metadatas.append(metadata)
        else:
            # Use all search results
            for i, doc in enumerate(documents):
                relevant_docs.append(doc)
                
                # Extract metadata
                metadata = metadatas[i] if i < len(metadatas) else {}
                relevant_metadatas.append(metadata)
        
        if not relevant_docs:
            return {
                "answer": "I couldn't find any relevant information in the specified documents to answer this question.",
                "sources": []
            }
        
        # Generate streaming response
        streaming_response = llm.generate_streaming_response(
            query=request.query,
            context=relevant_docs
        )
        
        # Prepare sources information
        sources = []
        for i, metadata in enumerate(relevant_metadatas):
            source = {
                "filename": metadata.get('filename', 'Unknown'),
                "doc_id": metadata.get('doc_id', ''),
                "chunk_index": metadata.get('chunk_index', 0),
                "text": relevant_docs[i][:200] + "..." if len(relevant_docs[i]) > 200 else relevant_docs[i]
            }
            sources.append(source)
        
        return {
            "stream": streaming_response,
            "sources": sources
        }
        
    except Exception as e:
        return {
            "answer": f"Error processing query: {str(e)}",
            "sources": []
        }

@router.get("/health/llm")
async def check_llm_health():
    """Check if LLM service is healthy."""
    try:
        is_healthy = llm.test_connection()
        return {
            "service": "llm",
            "status": "healthy" if is_healthy else "unhealthy",
            "model": llm.model
        }
    except Exception as e:
        return {
            "service": "llm",
            "status": "error",
            "error": str(e)
        }

@router.get("/health/embedder")
async def check_embedder_health():
    """Check if embedder service is healthy."""
    try:
        # Test embedding generation
        test_embedding = embedder.embed_text("test")
        return {
            "service": "embedder",
            "status": "healthy",
            "model": embedder.model_name,
            "embedding_dimension": len(test_embedding)
        }
    except Exception as e:
        return {
            "service": "embedder",
            "status": "error",
            "error": str(e)
        }

@router.get("/health/vectorstore")
async def check_vectorstore_health():
    """Check if vector store is healthy."""
    try:
        stats = vectorstore.get_collection_stats()
        return {
            "service": "vectorstore",
            "status": "healthy",
            "stats": stats
        }
    except Exception as e:
        return {
            "service": "vectorstore",
            "status": "error",
            "error": str(e)
        } 