import chromadb
from typing import List, Dict, Any, Optional
from app.config import settings

class ChromaVectorStore:
    def __init__(self, persist_directory: str = None):
        self.persist_directory = persist_directory or settings.CHROMA_PERSIST_DIRECTORY
        self.client = None
        self.collection = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize ChromaDB client and collection."""
        try:
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            self.collection = self.client.get_or_create_collection(
                name="documents",
                metadata={"hnsw:space": "cosine"}
            )
            
        except Exception as e:
            raise Exception(f"Failed to initialize ChromaDB: {str(e)}")
    
    def add_documents(self, 
                     texts: List[str], 
                     embeddings: List[List[float]], 
                     metadatas: List[Dict[str, Any]]) -> List[str]:
        """Add documents to the vector store."""
        try:
            if not self.collection:
                self._initialize_client()
            
            # Generate unique IDs for documents
            doc_ids = [f"doc_{i}_{hash(text)}" for i, text in enumerate(texts)]
            
            # Add documents to collection
            self.collection.add(
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=doc_ids
            )
            
            return doc_ids
            
        except Exception as e:
            raise Exception(f"Error adding documents to vector store: {str(e)}")
    
    def search(self, 
               query_embedding: List[float], 
               n_results: int = None,
               filter_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Search for similar documents."""
        try:
            if not self.collection:
                self._initialize_client()
            
            # Perform search
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=filter_dict
            )
            
            # Ensure we return a proper dictionary structure
            if isinstance(results, dict):
                # Ensure all expected keys exist
                return {
                    "documents": results.get("documents", []),
                    "metadatas": results.get("metadatas", []),
                    "distances": results.get("distances", []),
                    "ids": results.get("ids", [])
                }
            elif isinstance(results, list):
                # If results is a list, convert to expected format
                return {
                    "documents": results,
                    "metadatas": [],
                    "distances": [],
                    "ids": []
                }
            else:
                # Fallback
                return {
                    "documents": [],
                    "metadatas": [],
                    "distances": [],
                    "ids": []
                }
            
        except Exception as e:
            print(f"Error searching vector store: {str(e)}")
            return {
                "documents": [],
                "metadatas": [],
                "distances": [],
                "ids": []
            }
    
    def get_documents_by_user(self, user_id: str) -> List[Dict[str, Any]]:
        """Get all documents for a specific user."""
        try:
            if not self.collection:
                self._initialize_client()
            
            # Try to get documents with user_id filter
            try:
                results = self.collection.get(
                    where={"user_id": user_id}
                )
                return results
            except Exception as filter_error:
                print(f"Filter query failed, trying without filter: {str(filter_error)}")
                # If filtering fails, get all documents and filter manually
                all_results = self.collection.get()
                if not all_results or not all_results.get('metadatas'):
                    return {"metadatas": [], "documents": [], "ids": []}
                
                # Filter manually
                filtered_metadatas = []
                filtered_documents = []
                filtered_ids = []
                
                for i, metadata in enumerate(all_results['metadatas']):
                    if metadata.get('user_id') == user_id:
                        filtered_metadatas.append(metadata)
                        filtered_documents.append(all_results['documents'][i])
                        filtered_ids.append(all_results['ids'][i])
                
                return {
                    "metadatas": filtered_metadatas,
                    "documents": filtered_documents,
                    "ids": filtered_ids
                }
            
        except Exception as e:
            print(f"Error getting documents by user: {str(e)}")
            return {"metadatas": [], "documents": [], "ids": []}
    
    def get_documents_by_ids(self, doc_ids: List[str]) -> List[Dict[str, Any]]:
        """Get documents by their IDs."""
        try:
            if not self.collection:
                self._initialize_client()
            
            results = self.collection.get(
                ids=doc_ids
            )
            
            return results
            
        except Exception as e:
            raise Exception(f"Error getting documents by IDs: {str(e)}")
    
    def delete_documents(self, doc_ids: List[str]) -> bool:
        """Delete documents by their IDs."""
        try:
            if not self.collection:
                self._initialize_client()
            
            self.collection.delete(ids=doc_ids)
            return True
            
        except Exception as e:
            raise Exception(f"Error deleting documents: {str(e)}")
    
    def delete_documents_by_user(self, user_id: str) -> bool:
        """Delete all documents for a specific user."""
        try:
            if not self.collection:
                self._initialize_client()
            
            # First get all documents for the user
            results = self.get_documents_by_user(user_id)
            
            if results and results.get('ids'):
                self.collection.delete(ids=results['ids'])
            
            return True
            
        except Exception as e:
            raise Exception(f"Error deleting documents by user: {str(e)}")
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection."""
        try:
            if not self.collection:
                self._initialize_client()
            
            count = self.collection.count()
            
            return {
                "total_documents": count,
                "collection_name": "documents",
                "persist_directory": self.persist_directory
            }
            
        except Exception as e:
            raise Exception(f"Error getting collection stats: {str(e)}")
    
    def reset_collection(self) -> bool:
        """Reset the entire collection (delete all documents)."""
        try:
            if not self.collection:
                self._initialize_client()
            
            self.collection.delete(where={})
            return True
            
        except Exception as e:
            raise Exception(f"Error resetting collection: {str(e)}") 