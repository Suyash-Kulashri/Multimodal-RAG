"""
Milvus Vector Database Integration
"""

from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    MilvusException
)
from typing import List, Dict, Optional, Any
import numpy as np
from datetime import datetime


class MilvusDB:
    """Milvus vector database manager"""
    
    def __init__(self, 
                 host: str = "localhost",
                 port: int = 19530,
                 collection_name: str = "multimodal_rag",
                 embedding_dim: int = 512):
        """
        Initialize Milvus connection
        
        Args:
            host: Milvus host
            port: Milvus port
            collection_name: Name of the collection
            embedding_dim: Dimension of embeddings (CLIP default is 512 for ViT-B/32)
        """
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.collection = None
        
        # Connect to Milvus
        self._connect()
        
        # Create or load collection
        self._setup_collection()
    
    def _connect(self):
        """Connect to Milvus server"""
        try:
            connections.connect(
                alias="default",
                host=self.host,
                port=self.port
            )
            print(f"Connected to Milvus at {self.host}:{self.port}")
        except Exception as e:
            raise Exception(f"Failed to connect to Milvus: {str(e)}")
    
    def _setup_collection(self):
        """Create or load collection with schema"""
        # Check if collection exists
        if utility.has_collection(self.collection_name):
            print(f"Loading existing collection: {self.collection_name}")
            self.collection = Collection(self.collection_name)
            # Note: If collection exists with old schema, it will work but new fields won't be available
            # For production, you'd want to add migration logic here
        else:
            print(f"Creating new collection: {self.collection_name}")
            self._create_collection()
    
    def _create_collection(self):
        """Create collection with multimodal schema"""
        # Define schema
        # Note: Milvus VARCHAR max_length is 65535, so we need to handle large content
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim),
            FieldSchema(name="content_type", dtype=DataType.VARCHAR, max_length=20),  # text, table, image
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),  # JSON string (truncated if needed)
            FieldSchema(name="source_url", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="content_hash", dtype=DataType.VARCHAR, max_length=64),  # SHA256 hash for deduplication
            FieldSchema(name="page", dtype=DataType.INT64),
            FieldSchema(name="chunk_index", dtype=DataType.INT64),
            FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=65535),  # JSON string
            FieldSchema(name="created_at", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="updated_at", dtype=DataType.VARCHAR, max_length=50)
        ]
        
        schema = CollectionSchema(
            fields=fields,
            description="Multimodal RAG collection with text, tables, and images"
        )
        
        # Create collection
        self.collection = Collection(
            name=self.collection_name,
            schema=schema
        )
        
        # Create index for vector search
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 1024}
        }
        
        self.collection.create_index(
            field_name="embedding",
            index_params=index_params
        )
        
        print(f"Collection {self.collection_name} created with index")
    
    def insert(self, 
               embeddings: np.ndarray,
               content_types: List[str],
               contents: List[Dict[str, Any]],
               source_urls: List[str],
               content_hashes: List[str],
               pages: List[int],
               chunk_indices: List[int],
               metadata_list: List[Dict[str, Any]]):
        """
        Insert embeddings and metadata into Milvus
        
        Args:
            embeddings: Array of embeddings
            content_types: List of content types ('text', 'table', 'image')
            contents: List of content dictionaries
            source_urls: List of source URLs
            content_hashes: List of content hashes for deduplication
            pages: List of page numbers
            chunk_indices: List of chunk indices
            metadata_list: List of metadata dictionaries
        """
        import json
        
        # Truncate large content to fit Milvus VARCHAR limit (65535)
        MAX_CONTENT_LENGTH = 60000  # Leave some buffer
        truncated_contents = []
        for content in contents:
            content_json = json.dumps(content)
            if len(content_json) > MAX_CONTENT_LENGTH:
                # For large content, store a truncated version with a note
                if isinstance(content, dict):
                    # Try to preserve structure while truncating
                    truncated = content.copy()
                    if 'text' in truncated:
                        max_text_len = MAX_CONTENT_LENGTH - 200  # Reserve space for JSON structure
                        truncated['text'] = truncated['text'][:max_text_len] + "... [TRUNCATED]"
                    elif 'dataframe_html' in truncated:
                        truncated['dataframe_html'] = truncated['dataframe_html'][:MAX_CONTENT_LENGTH - 200] + "... [TRUNCATED]"
                        # Keep dataframe_json for structure
                    elif 'image_base64' in truncated:
                        # For images, we can't truncate base64 easily, so store metadata only
                        truncated = {
                            'image_metadata': True,
                            'format': truncated.get('format'),
                            'width': truncated.get('width'),
                            'height': truncated.get('height'),
                            'note': 'Large image - base64 data truncated, use image_base64 from original source'
                        }
                    content_json = json.dumps(truncated)
                    if len(content_json) > MAX_CONTENT_LENGTH:
                        content_json = content_json[:MAX_CONTENT_LENGTH]
                else:
                    content_json = str(content)[:MAX_CONTENT_LENGTH]
            truncated_contents.append(content_json)
        
        # Prepare data
        now = datetime.now().isoformat()
        
        # Check if collection has new fields (for backward compatibility)
        try:
            schema = self.collection.schema
            field_names = [field.name for field in schema.fields]
            has_content_hash = 'content_hash' in field_names
            has_updated_at = 'updated_at' in field_names
        except:
            # If we can't check, assume old schema (no new fields)
            has_content_hash = False
            has_updated_at = False
        
        # Build data list - must match schema field order exactly
        # Old schema order: id, embedding, content_type, content, source_url, page, chunk_index, metadata, created_at
        # New schema order: id, embedding, content_type, content, source_url, content_hash, page, chunk_index, metadata, created_at, updated_at
        
        if has_content_hash and has_updated_at:
            # New schema with all fields
            data = [
                embeddings.tolist(),
                content_types,
                truncated_contents,
                source_urls,
                content_hashes,
                pages,
                chunk_indices,
                [json.dumps(meta) for meta in metadata_list],
                [now] * len(embeddings),  # created_at
                [now] * len(embeddings)   # updated_at
            ]
        elif has_content_hash:
            # Schema has content_hash but not updated_at
            data = [
                embeddings.tolist(),
                content_types,
                truncated_contents,
                source_urls,
                content_hashes,
                pages,
                chunk_indices,
                [json.dumps(meta) for meta in metadata_list],
                [now] * len(embeddings)  # created_at
            ]
        else:
            # Old schema - no content_hash or updated_at
            # Use empty strings for content_hashes to maintain compatibility
            # But actually, we can't insert into fields that don't exist
            # So we need to match the old schema exactly
            data = [
                embeddings.tolist(),
                content_types,
                truncated_contents,
                source_urls,
                pages,
                chunk_indices,
                [json.dumps(meta) for meta in metadata_list],
                [now] * len(embeddings)  # created_at
            ]
        
        # Insert
        try:
            self.collection.insert(data)
            self.collection.flush()
            print(f"Inserted {len(embeddings)} vectors into Milvus")
        except Exception as e:
            raise Exception(f"Error inserting into Milvus: {str(e)}")
    
    def search(self,
               query_embedding: np.ndarray,
               top_k: int = 10,
               content_type_filter: Optional[str] = None,
               source_url_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Search for similar vectors
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            content_type_filter: Filter by content type ('text', 'table', 'image')
            source_url_filter: Filter by source URL
            
        Returns:
            List of search results with metadata
        """
        import json
        
        # Load collection into memory
        self.collection.load()
        
        # Build filter expression
        expr = None
        if content_type_filter:
            expr = f'content_type == "{content_type_filter}"'
        if source_url_filter:
            url_expr = f'source_url == "{source_url_filter}"'
            expr = url_expr if expr is None else f'{expr} && {url_expr}'
        
        # Search parameters
        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 10}
        }
        
        # Get available fields (check schema to see which fields exist)
        try:
            schema = self.collection.schema
            field_names = [field.name for field in schema.fields]
            
            # Build output_fields list based on what exists
            output_fields = ["content_type", "content", "source_url", "page", 
                           "chunk_index", "metadata", "created_at"]
            
            # Add optional fields if they exist
            if 'content_hash' in field_names:
                output_fields.insert(3, 'content_hash')  # Insert after source_url
            if 'updated_at' in field_names:
                output_fields.append('updated_at')
        except Exception as e:
            # Fallback to basic fields if schema check fails
            output_fields = ["content_type", "content", "source_url", "page", 
                           "chunk_index", "metadata", "created_at"]
        
        # Perform search
        results = self.collection.search(
            data=[query_embedding.tolist()],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=output_fields
        )
        
        # Format results
        formatted_results = []
        for hits in results:
            for hit in hits:
                result = {
                    'id': hit.id,
                    'score': hit.score,
                    'content_type': hit.entity.get('content_type'),
                    'content': json.loads(hit.entity.get('content', '{}')),
                    'source_url': hit.entity.get('source_url'),
                    'page': hit.entity.get('page'),
                    'chunk_index': hit.entity.get('chunk_index'),
                    'metadata': json.loads(hit.entity.get('metadata', '{}'))
                }
                formatted_results.append(result)
        
        return formatted_results
    
    def delete_by_source(self, source_url: str):
        """Delete all vectors from a specific source URL"""
        try:
            self.collection.load()
            
            # Milvus has a query limit of 16384, so we need to batch
            MAX_QUERY_LIMIT = 16384
            expr = f'source_url == "{source_url}"'
            all_ids = []
            offset = 0
            
            # Query in batches to get all IDs
            while True:
                results = self.collection.query(
                    expr=expr,
                    output_fields=["id"],
                    limit=MAX_QUERY_LIMIT,
                    offset=offset
                )
                
                if not results:
                    break
                
                batch_ids = [r['id'] for r in results]
                all_ids.extend(batch_ids)
                
                # If we got fewer results than the limit, we've reached the end
                if len(results) < MAX_QUERY_LIMIT:
                    break
                
                offset += MAX_QUERY_LIMIT
            
            if not all_ids:
                print(f"No vectors found for source: {source_url}")
                return
            
            # Delete by primary keys (IDs)
            # pymilvus delete() only accepts expr, so we build an expression with IDs
            if not all_ids:
                print(f"No vectors to delete for source: {source_url}")
                return
            
            # Build expression: id in [id1, id2, ...]
            # Delete in batches to avoid expression length limits
            BATCH_SIZE = 10000
            total_deleted = 0
            
            for i in range(0, len(all_ids), BATCH_SIZE):
                batch = all_ids[i:i + BATCH_SIZE]
                # Build expression: id in [1, 2, 3, ...]
                ids_str = ', '.join(str(id_val) for id_val in batch)
                delete_expr = f"id in [{ids_str}]"
                
                self.collection.delete(expr=delete_expr)
                total_deleted += len(batch)
            
            self.collection.flush()
            print(f"Deleted {total_deleted} vectors from source: {source_url}")
        except Exception as e:
            raise Exception(f"Error deleting from Milvus: {str(e)}")
    
    def get_source_hashes(self, source_url: str) -> List[str]:
        """Get all content hashes for a source URL"""
        try:
            self.collection.load()
            
            # Check if content_hash field exists
            schema = self.collection.schema
            field_names = [field.name for field in schema.fields]
            if 'content_hash' not in field_names:
                # Old schema - return empty list
                return []
            
            expr = f'source_url == "{source_url}"'
            MAX_QUERY_LIMIT = 16384
            all_hashes = []
            offset = 0
            
            # Query in batches
            while True:
                results = self.collection.query(
                    expr=expr,
                    output_fields=["content_hash"],
                    limit=MAX_QUERY_LIMIT,
                    offset=offset
                )
                
                if not results:
                    break
                
                batch_hashes = [r.get('content_hash') for r in results if r.get('content_hash')]
                all_hashes.extend(batch_hashes)
                
                if len(results) < MAX_QUERY_LIMIT:
                    break
                
                offset += MAX_QUERY_LIMIT
            
            # Return unique hashes
            return list(set(all_hashes))
        except Exception as e:
            # If field doesn't exist or other error, return empty
            return []
    
    def source_exists(self, source_url: str) -> bool:
        """Check if a source URL exists in the collection"""
        try:
            self.collection.load()
            expr = f'source_url == "{source_url}"'
            results = self.collection.query(
                expr=expr,
                output_fields=["id"],
                limit=1
            )
            return len(results) > 0
        except Exception as e:
            print(f"Error checking if source exists: {str(e)}")
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        if not self.collection:
            return {}
        
        try:
            self.collection.load()
            num_entities = self.collection.num_entities
            return {
                'collection_name': self.collection_name,
                'num_entities': num_entities,
                'embedding_dim': self.embedding_dim
            }
        except Exception as e:
            print(f"Error getting collection stats: {str(e)}")
            return {}
    
    def close(self):
        """Close Milvus connection"""
        try:
            connections.disconnect("default")
            print("Disconnected from Milvus")
        except Exception as e:
            print(f"Error disconnecting from Milvus: {str(e)}")

