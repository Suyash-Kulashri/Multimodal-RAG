"""
Main communication layer between Streamlit UI and general folder
"""

from general.orchestrator import MultimodalRAGOrchestrator
from general.llm_service import LLMService
from typing import List, Dict, Any, Optional
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class RAGService:
    """Service layer for RAG operations"""
    
    def __init__(self):
        """Initialize the RAG orchestrator"""
        # Configuration from environment or defaults
        milvus_host = os.getenv('MILVUS_HOST', 'localhost')
        milvus_port = int(os.getenv('MILVUS_PORT', '19530'))
        collection_name = os.getenv('MILVUS_COLLECTION', 'multimodal_rag')
        clip_model = os.getenv('CLIP_MODEL', 'ViT-B/32')
        
        self.orchestrator = MultimodalRAGOrchestrator(
            milvus_host=milvus_host,
            milvus_port=milvus_port,
            collection_name=collection_name,
            clip_model=clip_model
        )
    
    def ingest_urls(self, urls: List[str]) -> Dict[str, Any]:
        """
        Ingest PDFs from URLs
        
        Args:
            urls: List of PDF URLs
            
        Returns:
            Ingestion results
        """
        return self.orchestrator.ingest_urls(urls)
    
    def query(self,
              query_text: str,
              top_k: int = 10,
              content_types: Optional[List[str]] = None,
              source_url: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Query the RAG system
        
        Args:
            query_text: User query
            top_k: Number of results
            content_types: Filter by content types
            source_url: Filter by source URL
            
        Returns:
            Query results
        """
        return self.orchestrator.query(
            query_text=query_text,
            top_k=top_k,
            content_types=content_types,
            source_url=source_url
        )
    
    def query_multimodal(self,
                        query_text: str,
                        top_k_text: int = 5,
                        top_k_table: int = 3,
                        top_k_image: int = 2,
                        source_url: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
        """
        Query with multimodal results
        
        Args:
            query_text: User query
            top_k_text: Number of text results
            top_k_table: Number of table results
            top_k_image: Number of image results
            source_url: Filter by source URL
            
        Returns:
            Multimodal results
        """
        return self.orchestrator.query_multimodal(
            query_text=query_text,
            top_k_text=top_k_text,
            top_k_table=top_k_table,
            top_k_image=top_k_image,
            source_url=source_url
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        return self.orchestrator.get_stats()
    
    def delete_source(self, source_url: str):
        """Delete vectors from a source"""
        self.orchestrator.delete_source(source_url)
    
    def query_with_llm(self,
                      query_text: str,
                      conversation_history: Optional[List[Dict[str, str]]] = None,
                      top_k_text: int = 5,
                      top_k_table: int = 3,
                      top_k_image: int = 2,
                      source_url: Optional[str] = None) -> Dict[str, Any]:
        """
        Query RAG system and generate LLM response
        
        Args:
            query_text: User query
            conversation_history: Previous conversation messages
            top_k_text: Number of text results
            top_k_table: Number of table results
            top_k_image: Number of image results
            source_url: Filter by source URL
            
        Returns:
            Dictionary with LLM response and retrieved content
        """
        # Initialize LLM service
        llm_service = LLMService()
        
        # Query RAG system
        rag_results = self.orchestrator.query_multimodal(
            query_text=query_text,
            top_k_text=top_k_text,
            top_k_table=top_k_table,
            top_k_image=top_k_image,
            source_url=source_url
        )
        
        # Generate LLM response
        llm_response = llm_service.generate_response_with_multimodal(
            query=query_text,
            results=rag_results,
            conversation_history=conversation_history
        )
        
        return llm_response


# Global service instance
_rag_service = None


def get_rag_service() -> RAGService:
    """Get or create RAG service instance"""
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service

