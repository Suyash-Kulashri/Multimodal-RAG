"""
Main orchestrator for the multimodal RAG pipeline
Handles ingestion and retrieval workflows
"""

from typing import List, Dict, Any, Optional
import numpy as np
from .pdf_processor import PDFProcessor
from .embedder import MultimodalEmbedder
from .milvus_db import MilvusDB
from .chunker import HierarchicalChunker
from .retriever import MultimodalRetriever
import json
import hashlib


class MultimodalRAGOrchestrator:
    """Orchestrates the complete multimodal RAG pipeline"""
    
    def __init__(self,
                 milvus_host: str = "localhost",
                 milvus_port: int = 19530,
                 collection_name: str = "multimodal_rag",
                 clip_model: str = "ViT-B/32"):
        """
        Initialize the orchestrator with all components
        
        Args:
            milvus_host: Milvus server host
            milvus_port: Milvus server port
            collection_name: Milvus collection name
            clip_model: CLIP model name
        """
        print("Initializing Multimodal RAG Orchestrator...")
        
        # Initialize components
        self.pdf_processor = PDFProcessor()
        self.embedder = MultimodalEmbedder(model_name=clip_model)
        self.milvus_db = MilvusDB(
            host=milvus_host,
            port=milvus_port,
            collection_name=collection_name,
            embedding_dim=self.embedder.get_embedding_dim()
        )
        self.chunker = HierarchicalChunker(
            chunk_size=1000,
            chunk_overlap=200
        )
        self.retriever = MultimodalRetriever(
            embedder=self.embedder,
            milvus_db=self.milvus_db
        )
        
        print("Multimodal RAG Orchestrator initialized successfully!")
    
    def _compute_content_hash(self, pdf_content) -> str:
        """Compute SHA256 hash of PDF content for deduplication"""
        # Create a hash from the content structure
        content_str = json.dumps({
            'text_count': len(pdf_content.text_chunks),
            'table_count': len(pdf_content.tables),
            'image_count': len(pdf_content.images),
            'total_pages': pdf_content.metadata.get('total_pages', 0),
            # Include first and last text chunks for content verification
            'first_text': pdf_content.text_chunks[0]['content'][:100] if pdf_content.text_chunks else '',
            'last_text': pdf_content.text_chunks[-1]['content'][:100] if pdf_content.text_chunks else ''
        }, sort_keys=True)
        return hashlib.sha256(content_str.encode()).hexdigest()
    
    def _compute_chunk_hash(self, chunk: Dict[str, Any], content_type: str) -> str:
        """Compute hash for individual chunk"""
        if content_type == 'text':
            content_str = chunk.get('content', '')
        elif content_type == 'table':
            content_str = json.dumps(chunk.get('content', {}), sort_keys=True)
        elif content_type == 'image':
            # For images, hash the metadata (not the full base64)
            content_str = json.dumps({
                'format': chunk.get('format'),
                'width': chunk.get('width'),
                'height': chunk.get('height'),
                'size': chunk.get('size_bytes', 0)
            }, sort_keys=True)
        else:
            content_str = str(chunk)
        return hashlib.sha256(content_str.encode()).hexdigest()
    
    def ingest_urls(self, urls: List[str], force_update: bool = False) -> Dict[str, Any]:
        """
        Process and ingest PDFs from URLs with deduplication
        
        Args:
            urls: List of PDF URLs to process
            force_update: If True, force re-ingestion even if content hasn't changed
            
        Returns:
            Dictionary with ingestion statistics
        """
        results = {
            'successful': [],
            'failed': [],
            'skipped': [],
            'updated': [],
            'total_vectors': 0
        }
        
        for url in urls:
            try:
                print(f"Processing URL: {url}")
                
                # Check if source already exists
                source_exists = self.milvus_db.source_exists(url)
                
                if source_exists and not force_update:
                    print(f"⚠️  Source already exists: {url}")
                    print(f"   Checking if content changed...")
                    
                    # Process PDF to compute new hash
                    pdf_content = self.pdf_processor.process_url(url)
                    new_hash = self._compute_content_hash(pdf_content)
                    
                    # Try to get existing hashes (may not work for old collections)
                    try:
                        existing_hashes = set(self.milvus_db.get_source_hashes(url))
                        if existing_hashes and new_hash in existing_hashes:
                            # Content hash matches, skip
                            results['skipped'].append({
                                'url': url,
                                'reason': 'Content unchanged (hash match)'
                            })
                            print(f"⏭️  Skipped {url}: Content unchanged (hash match)")
                            continue
                    except:
                        # Old collection without content_hash field
                        # For now, if URL exists, we'll update it
                        # In production, you might want to compare content more thoroughly
                        print(f"   Note: Using URL-based deduplication (old schema)")
                        # Continue to update
                
                # Process PDF (or re-process if updating)
                pdf_content = self.pdf_processor.process_url(url)
                
                # If source exists and we're updating, delete old vectors
                if source_exists:
                    print(f"🔄 Updating existing source: {url}")
                    self.milvus_db.delete_by_source(url)
                    results['updated'].append({'url': url})
                
                # Chunk content
                chunked = self.chunker.chunk_all(
                    text_blocks=pdf_content.text_chunks,
                    tables=pdf_content.tables,
                    images=pdf_content.images
                )
                
                # Prepare embeddings and data for insertion
                embeddings_list = []
                content_types = []
                contents = []
                content_hashes = []
                source_urls = []
                pages = []
                chunk_indices = []
                metadata_list = []
                
                # Process text chunks
                for chunk in chunked['text']:
                    embedding = self.embedder.embed_text(chunk['content'])[0]
                    embeddings_list.append(embedding)
                    content_types.append('text')
                    chunk_content = {
                        'text': chunk['content'],
                        'bbox': chunk.get('bbox', [])
                    }
                    contents.append(chunk_content)
                    content_hashes.append(self._compute_chunk_hash(chunk_content, 'text'))
                    source_urls.append(url)
                    pages.append(chunk.get('page', 0))
                    chunk_indices.append(chunk.get('chunk_index', 0))
                    metadata_list.append(chunk.get('metadata', {}))
                
                # Process table chunks
                for chunk in chunked['table']:
                    # Embed table text representation
                    table_text = chunk.get('table_text', '')
                    embedding = self.embedder.embed_text(table_text)[0]
                    embeddings_list.append(embedding)
                    content_types.append('table')
                    chunk_content = chunk['content']
                    contents.append(chunk_content)
                    content_hashes.append(self._compute_chunk_hash(chunk_content, 'table'))
                    source_urls.append(url)
                    pages.append(chunk.get('page', 0))
                    chunk_indices.append(chunk.get('chunk_index', 0))
                    metadata_list.append(chunk.get('metadata', {}))
                
                # Process image chunks
                for chunk in chunked['image']:
                    # Embed image
                    image_base64 = chunk['content']
                    embedding = self.embedder.embed_image(image_base64)[0]
                    embeddings_list.append(embedding)
                    content_types.append('image')
                    chunk_content = {
                        'image_base64': image_base64,
                        'format': chunk.get('format'),
                        'width': chunk.get('width'),
                        'height': chunk.get('height')
                    }
                    contents.append(chunk_content)
                    content_hashes.append(self._compute_chunk_hash(chunk_content, 'image'))
                    source_urls.append(url)
                    pages.append(chunk.get('page', 0))
                    chunk_indices.append(chunk.get('chunk_index', 0))
                    metadata_list.append(chunk.get('metadata', {}))
                
                # Insert into Milvus
                if embeddings_list:
                    embeddings_array = np.array(embeddings_list)
                    self.milvus_db.insert(
                        embeddings=embeddings_array,
                        content_types=content_types,
                        contents=contents,
                        source_urls=source_urls,
                        content_hashes=content_hashes,
                        pages=pages,
                        chunk_indices=chunk_indices,
                        metadata_list=metadata_list
                    )
                    
                    num_vectors = len(embeddings_list)
                    results['total_vectors'] += num_vectors
                    action = "updated" if source_exists else "ingested"
                    results['successful'].append({
                        'url': url,
                        'vectors_inserted': num_vectors,
                        'text_chunks': len(chunked['text']),
                        'table_chunks': len(chunked['table']),
                        'image_chunks': len(chunked['image']),
                        'action': action
                    })
                    print(f"✅ Successfully {action} {url}: {num_vectors} vectors")
                else:
                    raise Exception("No content extracted from PDF")
                    
            except Exception as e:
                error_msg = str(e)
                results['failed'].append({
                    'url': url,
                    'error': error_msg
                })
                print(f"❌ Failed to ingest {url}: {error_msg}")
        
        return results
    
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
            List of retrieved results
        """
        return self.retriever.retrieve(
            query=query_text,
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
        Query with separate limits for each content type
        
        Args:
            query_text: User query
            top_k_text: Number of text results
            top_k_table: Number of table results
            top_k_image: Number of image results
            source_url: Filter by source URL
            
        Returns:
            Dictionary with results by type
        """
        return self.retriever.retrieve_multimodal(
            query=query_text,
            top_k_text=top_k_text,
            top_k_table=top_k_table,
            top_k_image=top_k_image,
            source_url=source_url
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        return self.milvus_db.get_collection_stats()
    
    def delete_source(self, source_url: str):
        """Delete all vectors from a source URL"""
        self.milvus_db.delete_by_source(source_url)
    
    def close(self):
        """Close connections"""
        self.milvus_db.close()

