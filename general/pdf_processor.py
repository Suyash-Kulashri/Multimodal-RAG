"""
PDF Processor for extracting text, tables, and images from technical documents
Uses PyMuPDF for PDF parsing and table extraction
"""

import fitz  # PyMuPDF
import io
import base64
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import pandas as pd
from PIL import Image
import requests
from pathlib import Path


@dataclass
class PDFContent:
    """Structure to hold extracted PDF content"""
    text_chunks: List[Dict[str, any]]
    tables: List[Dict[str, any]]
    images: List[Dict[str, any]]
    metadata: Dict[str, any]


class PDFProcessor:
    """Process PDFs to extract text, tables, and images with structure preservation"""
    
    def __init__(self):
        self.supported_formats = ['.pdf']
    
    def process_url(self, url: str) -> PDFContent:
        """Download and process PDF from URL"""
        try:
            # Add headers to mimic a browser request
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(url, timeout=30, headers=headers, stream=True)
            response.raise_for_status()
            pdf_bytes = io.BytesIO(response.content)
            pdf_bytes.seek(0)  # Ensure we're at the beginning
            return self.process_pdf(pdf_bytes, source_url=url)
        except Exception as e:
            raise Exception(f"Error downloading PDF from {url}: {str(e)}")
    
    def process_pdf(self, pdf_input: io.BytesIO, source_url: Optional[str] = None) -> PDFContent:
        """Process PDF file and extract content"""
        doc = None
        try:
            # Ensure we're at the beginning of the stream
            pdf_input.seek(0)
            
            # Read the content into bytes
            pdf_bytes = pdf_input.read()
            
            # Open the PDF document from bytes
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            
            # Store total pages BEFORE processing (in case of errors)
            total_pages = len(doc)
            
            text_chunks = []
            tables = []
            images = []
            
            # Process each page
            for page_num in range(total_pages):
                try:
                    page = doc[page_num]
                    
                    # Extract text with structure
                    text_content = self._extract_text_structured(page, page_num)
                    text_chunks.extend(text_content)
                    
                    # Extract tables
                    page_tables = self._extract_tables(page, page_num)
                    tables.extend(page_tables)
                    
                    # Extract images
                    page_images = self._extract_images(page, page_num)
                    images.extend(page_images)
                except Exception as e:
                    print(f"Warning: Error processing page {page_num}: {str(e)}")
                    continue
            
            # Create metadata BEFORE closing document
            metadata = {
                'source_url': source_url,
                'total_pages': total_pages,
                'num_text_chunks': len(text_chunks),
                'num_tables': len(tables),
                'num_images': len(images)
            }
            
            # Close document
            if doc:
                doc.close()
            
            return PDFContent(
                text_chunks=text_chunks,
                tables=tables,
                images=images,
                metadata=metadata
            )
        except Exception as e:
            # Ensure document is closed even on error
            if doc:
                try:
                    doc.close()
                except:
                    pass
            raise Exception(f"Error processing PDF: {str(e)}")
    
    def _extract_text_structured(self, page, page_num: int) -> List[Dict[str, any]]:
        """Extract text with structure preservation (blocks, paragraphs)"""
        text_blocks = []
        
        # Get text blocks with position information
        blocks = page.get_text("dict")
        
        for block in blocks.get("blocks", []):
            if "lines" in block:  # Text block
                block_text = ""
                for line in block["lines"]:
                    for span in line["spans"]:
                        block_text += span["text"] + " "
                
                block_text = block_text.strip()
                if block_text:
                    text_blocks.append({
                        'content': block_text,
                        'page': page_num,
                        'type': 'text',
                        'bbox': block.get('bbox', []),
                        'block_type': 'paragraph'
                    })
        
        return text_blocks
    
    def _extract_tables(self, page, page_num: int) -> List[Dict[str, any]]:
        """Extract tables with structure preservation using PyMuPDF tables"""
        tables = []
        
        try:
            # Use PyMuPDF's table extraction
            tabs = page.find_tables()
            
            for tab_idx, tab in enumerate(tabs):
                try:
                    # Extract table as pandas DataFrame to preserve structure
                    df = tab.to_pandas()
                    
                    # Convert DataFrame to structured format
                    table_data = {
                        'headers': df.columns.tolist(),
                        'rows': df.values.tolist(),
                        'dataframe_html': df.to_html(),
                        'dataframe_json': df.to_dict('records')
                    }
                    
                    # Get table bounding box
                    bbox = tab.bbox
                    
                    tables.append({
                        'content': table_data,
                        'page': page_num,
                        'type': 'table',
                        'table_index': tab_idx,
                        'bbox': list(bbox),
                        'num_rows': len(df),
                        'num_cols': len(df.columns),
                        'table_text': self._table_to_text(df)  # Text representation for embedding
                    })
                except Exception as e:
                    print(f"Error extracting table {tab_idx} on page {page_num}: {str(e)}")
                    continue
        except Exception as e:
            print(f"Error finding tables on page {page_num}: {str(e)}")
        
        return tables
    
    def _table_to_text(self, df: pd.DataFrame) -> str:
        """Convert DataFrame to structured text representation"""
        text_parts = []
        
        # Add headers
        headers = " | ".join(str(col) for col in df.columns)
        text_parts.append(f"Table Headers: {headers}")
        
        # Add rows
        for idx, row in df.iterrows():
            row_text = " | ".join(str(val) for val in row.values)
            text_parts.append(f"Row {idx}: {row_text}")
        
        return "\n".join(text_parts)
    
    def _extract_images(self, page, page_num: int) -> List[Dict[str, any]]:
        """Extract images from PDF page"""
        images = []
        
        try:
            image_list = page.get_images()
            
            for img_idx, img in enumerate(image_list):
                try:
                    xref = img[0]
                    base_image = page.parent.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    
                    # Convert to PIL Image
                    pil_image = Image.open(io.BytesIO(image_bytes))
                    
                    # Get image position on page
                    image_rects = page.get_image_rects(xref)
                    bbox = list(image_rects[0]) if image_rects else []
                    
                    # Encode image to base64 for storage
                    buffered = io.BytesIO()
                    pil_image.save(buffered, format=image_ext.upper() if image_ext else 'PNG')
                    img_base64 = base64.b64encode(buffered.getvalue()).decode()
                    
                    images.append({
                        'content': img_base64,
                        'page': page_num,
                        'type': 'image',
                        'image_index': img_idx,
                        'bbox': bbox,
                        'format': image_ext,
                        'width': pil_image.width,
                        'height': pil_image.height,
                        'size_bytes': len(image_bytes)
                    })
                except Exception as e:
                    print(f"Error extracting image {img_idx} on page {page_num}: {str(e)}")
                    continue
        except Exception as e:
            print(f"Error finding images on page {page_num}: {str(e)}")
        
        return images

