from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np
from app.config import settings

class Embedder:
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model."""
        try:
            self.model = SentenceTransformer(self.model_name)
        except Exception as e:
            raise Exception(f"Failed to load embedding model: {str(e)}")
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        try:
            if not self.model:
                self._load_model()
            
            embedding = self.model.encode(text)
            return embedding.tolist()
            
        except Exception as e:
            raise Exception(f"Error generating embedding: {str(e)}")
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts."""
        try:
            if not self.model:
                self._load_model()
            
            embeddings = self.model.encode(texts)
            return embeddings.tolist()
            
        except Exception as e:
            raise Exception(f"Error generating batch embeddings: {str(e)}")
    
    def calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings."""
        try:
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # Calculate cosine similarity
            similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
            return float(similarity)
            
        except Exception as e:
            raise Exception(f"Error calculating similarity: {str(e)}") 