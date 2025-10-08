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
        self.template_index = self.pc.Index(settings.PINECONE_INDEX_NAME_TEMPLATES)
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
        
    # def vector_search_template(self, query: str, top_k: int = 5):
    #     try:
    #         # Generate query embedding
    #         query_embedding = self.get_embedding(query)
    #         if not query_embedding:
    #             return []

    #         # Search Pinecone
    #         search_results = self.template_index.query(
    #             vector=query_embedding,
    #             top_k=top_k,
    #             include_metadata=True
    #         )

    #         results = []
    #         for match in search_results.matches:
    #             results.append({
    #                 "title": match.metadata.get("title", ""),
    #                 "id": match.metadata.get("id", ""), 
    #                 "content": match.metadata.get("content", ""),
    #                 "relevance_score": match.score,  
    #                 "description": match.metadata.get("description", ""),
                    
    #             })
    #         print(results)
    #         return results
            
    #     except Exception as e:
    #         print(f"Search error: {str(e)}")
    #         return []   
    # def vector_search_template(self, query: str, top_k: int = 10):
    #     """Search for templates using metadata matching as primary method"""
    #     try:
    #         # Prepare query for metadata search
    #         query_lower = query.lower()
    #         keywords = query_lower.split()
            
    #         # Filter keywords - remove common words
    #         stop_words = {"a", "an", "the", "and", "or", "but", "for", "with", "of", "to", "in", "on", "at"}
    #         keywords = [word for word in keywords if word not in stop_words and len(word) > 2]
            
    #         # Identify common legal document phrases
    #         phrases = []
    #         common_templates = [
    #             "deed of aboslute sale", 'deed of donation' "employment contract", "lease agreement", 
    #             "power of attorney", "affidavit", "will testament", 
    #             "non disclosure", "loan agreement", "contract"
    #         ]
            
    #         for template in common_templates:
    #             if template in query_lower:
    #                 phrases.append(template)
            
    #         # If no phrases found, add individual significant words
    #         if not phrases and len(keywords) > 0:
    #             legal_keywords = ["deed", "contract", "agreement", "affidavit", "lease", 
    #                             "sale", "employment", "attorney", "loan", "will"]
    #             for keyword in keywords:
    #                 if keyword in legal_keywords:
    #                     phrases.append(keyword)
            
    #         results = []
    #         template_ids = []
            
    #         try:
    #             # Fetch all templates (assuming collection is reasonable size)
    #             fetch_results = self.index.fetch(ids=None)
                
    #             print(f"Searching templates with phrases: {phrases} and keywords: {keywords}")
                
    #             # First pass: Look for metadata matches
    #             for vector_id, vector_data in fetch_results.vectors.items():
    #                 metadata = vector_data.metadata
                    
    #                 # Skip if no metadata
    #                 if not metadata:
    #                     continue
                    
    #                 # Skip non-template vectors by checking metadata fields
    #                 if not ("title" in metadata and "content" in metadata):
    #                     continue
                        
    #                 title = metadata.get("title", "").lower()
    #                 description = metadata.get("description", "").lower()
                    
    #                 # Check for phrase matches first (strongest)
    #                 phrase_match = False
    #                 for phrase in phrases:
    #                     if phrase in title or phrase in description:
    #                         match_score = 1.0  # Max score for exact phrase match
    #                         results.append({
    #                             "title": metadata.get("title", ""),
    #                             "id": metadata.get("id", vector_id), 
    #                             "content": metadata.get("content", ""),
    #                             "relevance_score": match_score,
    #                             "description": metadata.get("description", ""),
    #                             "search_method": "phrase_match"
    #                         })
    #                         template_ids.append(vector_id)
    #                         phrase_match = True
    #                         break
                    
    #                 # If no phrase match, check for keyword matches
    #                 if not phrase_match:
    #                     matches = 0
    #                     for keyword in keywords:
    #                         if keyword in title or keyword in description:
    #                             matches += 1
                        
    #                     if matches > 0:
    #                         match_score = min(0.95, matches / len(keywords) * 0.9)
    #                         results.append({
    #                             "title": metadata.get("title", ""),
    #                             "id": metadata.get("id", vector_id), 
    #                             "content": metadata.get("content", ""),
    #                             "relevance_score": match_score,
    #                             "description": metadata.get("description", ""),
    #                             "search_method": "keyword_match"
    #                         })
    #                         template_ids.append(vector_id)
                
    #             # If we didn't find enough results through metadata, supplement with vector search
    #             if len(results) < top_k:
    #                 query_embedding = self.get_embedding(query)
    #                 if query_embedding:
    #                     # Exclude already found templates
    #                     search_results = self.index.query(
    #                         vector=query_embedding,
    #                         top_k=top_k,
    #                         include_metadata=True,
    #                         id_filter={"$nin": template_ids} if template_ids else None
    #                     )
                        
    #                     for match in search_results.matches:
    #                         metadata = match.metadata
                            
    #                         # Skip non-template vectors
    #                         if not ("title" in metadata and "content" in metadata):
    #                             continue
                                
    #                         results.append({
    #                             "title": metadata.get("title", ""),
    #                             "id": metadata.get("id", match.id), 
    #                             "content": metadata.get("content", ""),
    #                             "relevance_score": match.score * 0.8,  # Reduce vector search score slightly
    #                             "description": metadata.get("description", ""),
    #                             "search_method": "vector"
    #                         })
                
    #             # Sort by relevance score
    #             sorted_results = sorted(results, key=lambda x: x["relevance_score"], reverse=True)
                
    #             print(f"Found {len(sorted_results)} templates matching: {query}")
                
    #             # Return top results
    #             return sorted_results[:top_k]
                    
    #         except Exception as e:
    #             print(f"Error in template metadata search: {e}")
    #             # Fall back to vector search if metadata search fails
    #             return self._fallback_vector_search(query, top_k)
                    
    #     except Exception as e:
    #         print(f"Template search error: {str(e)}")
    #         return []
            
    # def _fallback_vector_search(self, query: str, top_k: int = 5):
    #     """Simple vector search fallback"""
    #     try:
    #         query_embedding = self.get_embedding(query)
    #         if not query_embedding:
    #             return []
                
    #         search_results = self.index.query(
    #             vector=query_embedding,
    #             top_k=top_k,
    #             include_metadata=True
    #         )
            
    #         results = []
    #         for match in search_results.matches:
    #             metadata = match.metadata
    #             if "title" in metadata and "content" in metadata:
    #                 results.append({
    #                     "title": metadata.get("title", ""),
    #                     "id": metadata.get("id", match.id), 
    #                     "content": metadata.get("content", ""),
    #                     "relevance_score": match.score,
    #                     "description": metadata.get("description", ""),
    #                     "search_method": "vector_fallback"
    #                 })
                    
    #         return results
    #     except Exception as e:
    #         print(f"Fallback search error: {e}")
    #         return []

    def vector_search_template(self, query: str, top_k: int = 10):
        """Search for templates using metadata matching in the templates index"""
        try:
            # Prepare query for metadata search
            query_lower = query.lower()
            keywords = query_lower.split()
            
            # Filter keywords - remove common words
            stop_words = {"a", "an", "the", "and", "or", "but", "for", "with", "of", "to", "in", "on", "at"}
            keywords = [word for word in keywords if word not in stop_words and len(word) > 2]
            
            # Identify common legal document phrases
            phrases = []
            common_templates = [
                "deed of absolute sale", "deed of donation", "employment contract", 
                "lease agreement", "power of attorney", "affidavit", 
                "will testament", "non disclosure", "loan agreement", "contract"
            ]
            
            for template in common_templates:
                if template in query_lower:
                    phrases.append(template)
            
            # If no phrases found, add individual significant words
            if not phrases and len(keywords) > 0:
                legal_keywords = ["deed", "contract", "agreement", "affidavit", "lease", 
                                "sale", "employment", "attorney", "loan", "will"]
                for keyword in keywords:
                    if keyword in legal_keywords:
                        phrases.append(keyword)
            
            results = []
            template_ids = []
            
            try:
                # Fetch all templates from the template index
                fetch_results = self.template_index.fetch(ids=None)
                
                print(f"Searching templates with phrases: {phrases} and keywords: {keywords}")
                
                # First pass: Look for metadata matches
                for vector_id, vector_data in fetch_results.vectors.items():
                    metadata = vector_data.metadata
                    
                    # Skip if no metadata
                    if not metadata:
                        continue
                    
                    # Skip non-template vectors by checking metadata fields
                    if not ("title" in metadata and "content" in metadata):
                        continue
                        
                    title = metadata.get("title", "").lower()
                    description = metadata.get("description", "").lower()
                    
                    # Check for phrase matches first (strongest)
                    phrase_match = False
                    for phrase in phrases:
                        if phrase in title or phrase in description:
                            match_score = 1.0  # Max score for exact phrase match
                            results.append({
                                "title": metadata.get("title", ""),
                                "id": metadata.get("id", vector_id), 
                                "content": metadata.get("content", ""),
                                "relevance_score": match_score,
                                "description": metadata.get("description", ""),
                                "search_method": "phrase_match"
                            })
                            template_ids.append(vector_id)
                            phrase_match = True
                            break
                    
                    # If no phrase match, check for keyword matches
                    if not phrase_match:
                        matches = 0
                        for keyword in keywords:
                            if keyword in title or keyword in description:
                                matches += 1
                        
                        if matches > 0:
                            match_score = min(0.95, matches / len(keywords) * 0.9)
                            results.append({
                                "title": metadata.get("title", ""),
                                "id": metadata.get("id", vector_id), 
                                "content": metadata.get("content", ""),
                                "relevance_score": match_score,
                                "description": metadata.get("description", ""),
                                "search_method": "keyword_match"
                            })
                            template_ids.append(vector_id)
                
                # If we didn't find enough results through metadata, supplement with vector search
                if len(results) < top_k:
                    query_embedding = self.get_embedding(query)
                    if query_embedding:
                        # Exclude already found templates
                        search_results = self.template_index.query(
                            vector=query_embedding,
                            top_k=top_k,
                            include_metadata=True,
                            id_filter={"$nin": template_ids} if template_ids else None
                        )
                        
                        for match in search_results.matches:
                            metadata = match.metadata
                            
                            # Skip non-template vectors
                            if not ("title" in metadata and "content" in metadata):
                                continue
                                
                            results.append({
                                "title": metadata.get("title", ""),
                                "id": metadata.get("id", match.id), 
                                "content": metadata.get("content", ""),
                                "relevance_score": match.score * 0.8,  # Reduce vector search score slightly
                                "description": metadata.get("description", ""),
                                "search_method": "vector"
                            })
                
                # Sort by relevance score
                sorted_results = sorted(results, key=lambda x: x["relevance_score"], reverse=True)
                
                print(f"Found {len(sorted_results)} templates matching: {query}")
                
                # Return top results
                return sorted_results[:top_k]
                    
            except Exception as e:
                print(f"Error in template metadata search: {e}")
                # Fall back to vector search if metadata search fails
                return self._fallback_vector_search_template(query, top_k)
                    
        except Exception as e:
            print(f"Template search error: {str(e)}")
            return []
            
    def _fallback_vector_search_template(self, query: str, top_k: int = 5):
        """Simple vector search fallback for templates"""
        try:
            query_embedding = self.get_embedding(query)
            if not query_embedding:
                return []
                
            search_results = self.template_index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )
            
            results = []
            for match in search_results.matches:
                metadata = match.metadata
                if "title" in metadata and "content" in metadata:
                    results.append({
                        "title": metadata.get("title", ""),
                        "id": metadata.get("id", match.id), 
                        "content": metadata.get("content", ""),
                        "relevance_score": match.score,
                        "description": metadata.get("description", ""),
                        "search_method": "vector_fallback"
                    })
                    
            return results
        except Exception as e:
            print(f"Fallback template search error: {e}")
            return []