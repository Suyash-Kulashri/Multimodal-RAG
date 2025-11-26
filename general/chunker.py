"""
Hierarchical and Contextual Chunking for Text and Tables
"""

from typing import List, Dict, Any
import re


class RecursiveCharacterTextSplitter:
    """Simple recursive text splitter implementation"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, 
                 separators: List[str] = None, length_function=None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]
        self.length_function = length_function or len
    
    def split_text(self, text: str) -> List[str]:
        """Split text into chunks recursively"""
        if self.length_function(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        current_chunk = ""
        
        for separator in self.separators:
            if not current_chunk:
                # Try to split by this separator
                splits = text.split(separator) if separator else list(text)
                
                for split in splits:
                    split_text = split if separator == "" else split + separator
                    
                    # If adding this split would exceed chunk size
                    if current_chunk and self.length_function(current_chunk + split_text) > self.chunk_size:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        
                        # If the split itself is too large, split it further
                        if self.length_function(split_text) > self.chunk_size:
                            # Recursively split large pieces
                            sub_chunks = self._split_large_text(split_text)
                            chunks.extend(sub_chunks[:-1])  # Add all but last
                            current_chunk = sub_chunks[-1] if sub_chunks else ""
                        else:
                            current_chunk = split_text
                    else:
                        current_chunk += split_text
                
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                # If we successfully split, break
                if len(chunks) > 1 or (chunks and self.length_function(chunks[0]) <= self.chunk_size):
                    break
                
                # Otherwise, try next separator
                current_chunk = ""
        
        # If still no chunks, force split by character
        if not chunks:
            chunks = [text[i:i+self.chunk_size] for i in range(0, len(text), self.chunk_size - self.chunk_overlap)]
        
        # Add overlap between chunks
        final_chunks = []
        for i, chunk in enumerate(chunks):
            if i > 0 and self.chunk_overlap > 0:
                # Add overlap from previous chunk
                prev_chunk = chunks[i-1]
                overlap_text = prev_chunk[-self.chunk_overlap:] if len(prev_chunk) > self.chunk_overlap else prev_chunk
                chunk = overlap_text + chunk
            
            if chunk.strip():
                final_chunks.append(chunk.strip())
        
        return final_chunks if final_chunks else [text]
    
    def _split_large_text(self, text: str) -> List[str]:
        """Split text that's too large even for the smallest separator"""
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunks.append(text[i:i+self.chunk_size])
        return chunks


class HierarchicalChunker:
    """Hierarchical chunking strategy for preserving context and structure"""
    
    def __init__(self, 
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200,
                 separators: List[str] = None):
        """
        Initialize chunker
        
        Args:
            chunk_size: Target size of chunks
            chunk_overlap: Overlap between chunks
            separators: List of separators for splitting (priority order)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        if separators is None:
            separators = [
                "\n\n\n",  # Paragraph breaks
                "\n\n",    # Section breaks
                "\n",      # Line breaks
                ". ",      # Sentences
                " ",       # Words
                ""         # Characters
            ]
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len
        )
    
    def chunk_text_blocks(self, text_blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Chunk text blocks with hierarchical context
        
        Args:
            text_blocks: List of text blocks from PDF
            
        Returns:
            List of chunked text blocks with metadata
        """
        chunked_blocks = []
        
        for block_idx, block in enumerate(text_blocks):
            content = block.get('content', '')
            if not content.strip():
                continue
            
            # Split into chunks
            chunks = self.text_splitter.split_text(content)
            
            for chunk_idx, chunk in enumerate(chunks):
                chunked_block = {
                    'content': chunk,
                    'type': 'text',
                    'page': block.get('page'),
                    'original_block_index': block_idx,
                    'chunk_index': chunk_idx,
                    'total_chunks': len(chunks),
                    'bbox': block.get('bbox', []),
                    'metadata': {
                        'chunk_size': len(chunk),
                        'is_first_chunk': chunk_idx == 0,
                        'is_last_chunk': chunk_idx == len(chunks) - 1
                    }
                }
                chunked_blocks.append(chunked_block)
        
        return chunked_blocks
    
    def chunk_table(self, table: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Chunk table with structure preservation
        
        Args:
            table: Table dictionary with structured data
            
        Returns:
            List of table chunks (can be whole table or row groups)
        """
        table_content = table.get('content', {})
        table_text = table.get('table_text', '')
        
        # For complex tables, we can chunk by rows or keep as whole
        # Strategy: Keep small tables whole, chunk large tables by row groups
        
        num_rows = table.get('num_rows', 0)
        num_cols = table.get('num_cols', 0)
        
        # If table is small, keep it whole
        if num_rows <= 20 and num_cols <= 10:
            return [{
                'content': table_content,
                'type': 'table',
                'page': table.get('page'),
                'table_index': table.get('table_index'),
                'chunk_index': 0,
                'total_chunks': 1,
                'bbox': table.get('bbox', []),
                'table_text': table_text,
                'num_rows': num_rows,
                'num_cols': num_cols,
                'metadata': {
                    'chunk_strategy': 'whole_table',
                    'is_complete': True
                }
            }]
        
        # For large tables, chunk by row groups
        rows = table_content.get('rows', [])
        headers = table_content.get('headers', [])
        chunk_size = 10  # Rows per chunk
        
        chunks = []
        for i in range(0, len(rows), chunk_size):
            row_group = rows[i:i + chunk_size]
            
            # Create chunk with headers + row group
            chunk_content = {
                'headers': headers,
                'rows': row_group,
                'dataframe_json': [
                    dict(zip(headers, row)) for row in row_group
                ]
            }
            
            # Create text representation
            chunk_text = f"Table Headers: {' | '.join(str(h) for h in headers)}\n"
            for idx, row in enumerate(row_group):
                chunk_text += f"Row {i + idx}: {' | '.join(str(val) for val in row)}\n"
            
            chunks.append({
                'content': chunk_content,
                'type': 'table',
                'page': table.get('page'),
                'table_index': table.get('table_index'),
                'chunk_index': i // chunk_size,
                'total_chunks': (len(rows) + chunk_size - 1) // chunk_size,
                'bbox': table.get('bbox', []),
                'table_text': chunk_text.strip(),
                'num_rows': len(row_group),
                'num_cols': num_cols,
                'metadata': {
                    'chunk_strategy': 'row_group',
                    'row_start': i,
                    'row_end': min(i + chunk_size, len(rows)),
                    'is_complete': False
                }
            })
        
        return chunks
    
    def chunk_tables(self, tables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Chunk multiple tables
        
        Args:
            tables: List of table dictionaries
            
        Returns:
            List of chunked tables
        """
        chunked_tables = []
        
        for table in tables:
            chunks = self.chunk_table(table)
            chunked_tables.extend(chunks)
        
        return chunked_tables
    
    def chunk_images(self, images: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Images are typically kept whole, but we can add metadata
        
        Args:
            images: List of image dictionaries
            
        Returns:
            List of image chunks (typically one chunk per image)
        """
        chunked_images = []
        
        for img_idx, image in enumerate(images):
            chunked_image = {
                'content': image.get('content'),  # Base64 image
                'type': 'image',
                'page': image.get('page'),
                'image_index': image.get('image_index'),
                'chunk_index': 0,
                'total_chunks': 1,
                'bbox': image.get('bbox', []),
                'format': image.get('format'),
                'width': image.get('width'),
                'height': image.get('height'),
                'size_bytes': image.get('size_bytes'),
                'metadata': {
                    'chunk_strategy': 'whole_image',
                    'is_complete': True
                }
            }
            chunked_images.append(chunked_image)
        
        return chunked_images
    
    def chunk_all(self, 
                  text_blocks: List[Dict[str, Any]],
                  tables: List[Dict[str, Any]],
                  images: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Chunk all content types
        
        Args:
            text_blocks: List of text blocks
            tables: List of tables
            images: List of images
            
        Returns:
            Dictionary with chunked content by type
        """
        return {
            'text': self.chunk_text_blocks(text_blocks),
            'table': self.chunk_tables(tables),
            'image': self.chunk_images(images)
        }

