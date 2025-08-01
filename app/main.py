from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import routes
from app.routes import upload, query

app = FastAPI(
    title="Chat with Your Docs API",
    description="A FastAPI backend for document Q&A using Groq LLM and ChromaDB",
    version="1.0.0"
)

# Configure CORS for separate frontend deployment
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for separate frontend deployment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for uploads (optional, for serving uploaded files)
if os.path.exists("uploads"):
    app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# Include routes
app.include_router(upload.router, prefix="/api", tags=["upload"])
app.include_router(query.router, prefix="/api", tags=["query"])

@app.get("/")
async def root():
    return {"message": "Chat with Your Docs API is running!"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "message": "API is operational"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 