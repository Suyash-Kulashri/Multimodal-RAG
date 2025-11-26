"""
Multimodal Retriever for RAG system
"""

from typing import List, Dict, Any, Optional
import numpy as np
from .embedder import MultimodalEmbedder
from .milvus_db import MilvusDB


class MultimodalRetriever:
    """Retriever for multimodal content using CLIP and Milvus"""
    
    def __init__(self, embedder: MultimodalEmbedder, milvus_db: MilvusDB):
        """
        Initialize retriever
        
        Args:
            embedder: MultimodalEmbedder instance
            milvus_db: MilvusDB instance
        """
        self.embedder = embedder
        self.milvus_db = milvus_db
    
    def retrieve(self,
                 query: str,
                 top_k: int = 10,
                 content_types: Optional[List[str]] = None,
                 source_url: Optional[str] = None,
                 rerank: bool = True) -> List[Dict[str, Any]]:
        """
        Retrieve relevant content for a query
        
        Args:
            query: Text query
            top_k: Number of results to return
            content_types: Filter by content types (['text', 'table', 'image'])
            source_url: Filter by source URL
            rerank: Whether to rerank results (get more and filter)
            
        Returns:
            List of retrieved results with scores
        """
        # Embed query
        query_embedding = self.embedder.embed_text(query)[0]
        
        # If reranking, get more results
        search_k = top_k * 3 if rerank else top_k
        
        # Search for each content type if specified
        if content_types:
            all_results = []
            for content_type in content_types:
                results = self.milvus_db.search(
                    query_embedding=query_embedding,
                    top_k=search_k,
                    content_type_filter=content_type,
                    source_url_filter=source_url
                )
                all_results.extend(results)
            
            # Sort by score and take top_k
            all_results.sort(key=lambda x: x['score'], reverse=True)
            results = all_results[:top_k]
        else:
            # Search all content types
            results = self.milvus_db.search(
                query_embedding=query_embedding,
                top_k=search_k,
                source_url_filter=source_url
            )
            
            if rerank:
                results = results[:top_k]
        
        return results
    
    def retrieve_multimodal(self,
                           query: str,
                           top_k_text: int = 5,
                           top_k_table: int = 3,
                           top_k_image: int = 2,
                           source_url: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
        """
        Retrieve multimodal content with separate limits for each type
        
        Args:
            query: Text query
            top_k_text: Number of text results
            top_k_table: Number of table results
            top_k_image: Number of image results
            source_url: Filter by source URL
            
        Returns:
            Dictionary with results by content type
        """
        query_embedding = self.embedder.embed_text(query)[0]
        
        results = {
            'text': [],
            'table': [],
            'image': []
        }
        
        # Retrieve text
        text_results = self.milvus_db.search(
            query_embedding=query_embedding,
            top_k=top_k_text,
            content_type_filter='text',
            source_url_filter=source_url
        )
        results['text'] = text_results
        
        # Retrieve tables
        table_results = self.milvus_db.search(
            query_embedding=query_embedding,
            top_k=top_k_table,
            content_type_filter='table',
            source_url_filter=source_url
        )
        results['table'] = table_results
        
        # Retrieve images
        image_results = self.milvus_db.search(
            query_embedding=query_embedding,
            top_k=top_k_image,
            content_type_filter='image',
            source_url_filter=source_url
        )
        results['image'] = image_results
        
        return results
    
    def retrieve_by_image(self,
                         image_base64: str,
                         top_k: int = 10,
                         content_types: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Retrieve content using an image query
        
        Args:
            image_base64: Base64 encoded image
            top_k: Number of results
            content_types: Filter by content types
            
        Returns:
            List of retrieved results
        """
        # Embed image
        query_embedding = self.embedder.embed_image(image_base64)[0]
        
        # Search
        if content_types:
            all_results = []
            for content_type in content_types:
                results = self.milvus_db.search(
                    query_embedding=query_embedding,
                    top_k=top_k,
                    content_type_filter=content_type
                )
                all_results.extend(results)
            
            all_results.sort(key=lambda x: x['score'], reverse=True)
            return all_results[:top_k]
        else:
            return self.milvus_db.search(
                query_embedding=query_embedding,
                top_k=top_k
            )

