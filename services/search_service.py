from pinecone import Pinecone
import os
from sentence_transformers import SentenceTransformer
from config import Settings

settings = Settings()

class SearchService:
    def __init__(self):
        # Initialize Pinecone client
        self.pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index = self.pc.Index(settings.PINECONE_INDEX_NAME)
        # Initialize the same embedding model used for indexing
        self.model = SentenceTransformer('multi-qa-MiniLM-L6-dot-v1')
    
    def get_embedding(self, text):
        """Generate embeddings using Sentence Transformers."""
        try:
            embedding = self.model.encode(text)
            return embedding.tolist()
        except Exception as e:
            print(f"Error generating embedding: {str(e)}")
            return None

    def vector_search(self, query: str, top_k: int = 5):
        try:
            # Generate query embedding
            query_embedding = self.get_embedding(query)
            if not query_embedding:
                return []

            # Search Pinecone
            search_results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )

            results = []
            for match in search_results.matches:
                results.append({
                    "title": match.metadata.get("title", ""),
                    "url": match.metadata.get("firebase_url", ""),  # URL where the PDF is stored
                    "content": match.metadata.get("text", ""),
                    "relevance_score": match.score,
                    "source_type": "document",
                    "act_type": match.metadata.get("act_type_full", ""),
                    "approval_date": match.metadata.get("approval_date", ""),
                    "act_number": match.metadata.get("act_number", "")
                })

            return results
            
        except Exception as e:
            print(f"Search error: {str(e)}")
            return []
        
    def vector_search_template(self, query: str, top_k: int = 5):
        try:
            # Generate query embedding
            query_embedding = self.get_embedding(query)
            if not query_embedding:
                return []

            # Search Pinecone
            search_results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )

            results = []
            for match in search_results.matches:
                results.append({
                    "title": match.metadata.get("title", ""),
                    "id": match.metadata.get("id", ""), 
                    "content": match.metadata.get("content", ""),
                    "relevance_score": match.score,  
                    "description": match.metadata.get("description", ""),
                    
                })

            return results
            
        except Exception as e:
            print(f"Search error: {str(e)}")
            return []   