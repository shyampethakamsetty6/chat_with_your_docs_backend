from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
import os
import uuid
from typing import Optional
import aiofiles

from app.utils.parser import FileParser
from app.services.chunker import TextChunker
from app.services.embedder import Embedder
from app.services.vectorstore import ChromaVectorStore
from app.config import settings

router = APIRouter()

# Initialize services
chunker = TextChunker()
embedder = Embedder()
vectorstore = ChromaVectorStore()

@router.post("/upload")
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user_id: str = Form(...)
):
    """Upload and index a document."""
    try:
        # Validate file type
        if not FileParser.is_supported_file(file.filename):
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type. Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}"
            )
        
        # Validate file size
        if file.size and file.size > settings.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Maximum size: {settings.MAX_FILE_SIZE / 1024 / 1024}MB"
            )
        
        # Create upload directory if it doesn't exist
        os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
        
        # Generate unique filename
        file_extension = os.path.splitext(file.filename)[1]
        unique_filename = f"{uuid.uuid4()}{file_extension}"
        file_path = os.path.join(settings.UPLOAD_DIR, unique_filename)
        
        # Save uploaded file
        async with aiofiles.open(file_path, 'wb') as f:
            content = await file.read()
            await f.write(content)
        
        # Process file in background
        background_tasks.add_task(
            process_and_index_file,
            file_path,
            file.filename,
            user_id
        )
        
        return JSONResponse(
            status_code=202,
            content={
                "message": "File uploaded successfully. Processing in background.",
                "filename": file.filename,
                "user_id": user_id,
                "status": "processing"
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

async def process_and_index_file(file_path: str, original_filename: str, user_id: str):
    """Process and index the uploaded file."""
    try:
        # Extract text from file
        text = FileParser.extract_text(file_path)
        
        if not text.strip():
            raise Exception("No text content found in file")
        
        # Chunk the text
        chunks = chunker.chunk_text(text)
        
        if not chunks:
            raise Exception("No valid chunks created from text")
        
        # Create embeddings for chunks
        embeddings = embedder.embed_batch(chunks)
        
        # Prepare metadata for each chunk
        doc_id = str(uuid.uuid4())
        metadatas = []
        for i, chunk in enumerate(chunks):
            metadata = {
                "doc_id": doc_id,
                "filename": original_filename,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "user_id": user_id,
                "file_path": file_path
            }
            metadatas.append(metadata)
        
        # Add to vector store
        vectorstore.add_documents(
            texts=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )
        
        # Clean up uploaded file
        if os.path.exists(file_path):
            os.remove(file_path)
            
    except Exception as e:
        print(f"Error processing file {original_filename}: {str(e)}")
        # Clean up uploaded file on error
        if os.path.exists(file_path):
            os.remove(file_path)

@router.get("/upload/documents/{user_id}")
async def get_user_documents(user_id: str):
    """Get all documents for a specific user."""
    try:
        # Get all documents from ChromaDB
        all_results = vectorstore.collection.get()

        if not all_results or not all_results.get('metadatas'):
            return {
                "user_id": user_id,
                "documents": [],
                "total_documents": 0
            }

        # Filter documents by user_id manually
        user_documents = []
        user_metadatas = []
        user_ids = []

        for i, metadata in enumerate(all_results['metadatas']):
            if metadata.get('user_id') == user_id:
                user_documents.append(all_results['documents'][i])
                user_metadatas.append(metadata)
                user_ids.append(all_results['ids'][i])

        # Group by document
        documents = {}
        for i, metadata in enumerate(user_metadatas):
            doc_id = metadata['doc_id']
            if doc_id not in documents:
                documents[doc_id] = {
                    "doc_id": doc_id,
                    "filename": metadata['filename'],
                    "chunks": [],
                    "total_chunks": metadata['total_chunks']
                }

            documents[doc_id]["chunks"].append({
                "chunk_index": metadata['chunk_index'],
                "text": user_documents[i],
                "id": user_ids[i]
            })

        result = {
            "user_id": user_id,
            "documents": list(documents.values()),
            "total_documents": len(documents)
        }

        return result

    except Exception as e:
        print(f"Error getting documents for user {user_id}: {str(e)}")
        return {
            "user_id": user_id,
            "documents": [],
            "total_documents": 0
        }

@router.delete("/upload/documents/{user_id}")
async def delete_user_documents(user_id: str):
    """Delete all documents for a specific user."""
    try:
        success = vectorstore.delete_documents_by_user(user_id)
        
        if success:
            return {"message": f"All documents for user {user_id} deleted successfully"}
        else:
            raise HTTPException(status_code=500, detail="Failed to delete documents")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete documents: {str(e)}")

@router.get("/upload/stats")
async def get_stats():
    """Get vector store statistics."""
    try:
        stats = vectorstore.get_collection_stats()
        return stats
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}") 