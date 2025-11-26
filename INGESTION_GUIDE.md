# Document Ingestion Guide

This guide explains how to embed your PDF documents into the vector database.

## Prerequisites

1. **Milvus is running**: Make sure your Milvus database is up
   ```bash
   docker ps --filter "name=dea-general"
   ```

2. **Dependencies installed**: Install all required packages
   ```bash
   pip install -r requirements.txt
   ```

## Method 1: Using the Streamlit UI (Recommended for beginners)

1. **Start the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

2. **Navigate to "Ingest Documents" page** (in the sidebar)

3. **Enter PDF URLs** (one per line) in the text area:
   ```
   https://example.com/document1.pdf
   https://example.com/document2.pdf
   ```

4. **Click "Process and Ingest"**

5. **Wait for processing** - The system will:
   - Download PDFs from URLs
   - Extract text, tables, and images
   - Chunk the content
   - Generate embeddings using CLIP
   - Store vectors in Milvus

6. **View results** - You'll see:
   - Number of vectors inserted
   - Text chunks, table chunks, and image chunks count
   - Any errors if ingestion failed

## Method 2: Using the Command-Line Script

### Ingest from command line arguments:

```bash
python ingest_documents.py https://example.com/doc1.pdf https://example.com/doc2.pdf
```

### Ingest from a file:

1. Create a file `urls.txt` with one URL per line:
   ```
   https://example.com/document1.pdf
   https://example.com/document2.pdf
   https://example.com/document3.pdf
   ```

2. Run the script:
   ```bash
   python ingest_documents.py --file urls.txt
   ```

## Method 3: Using Python Script Directly

```python
from main import get_rag_service

# Get the RAG service
rag_service = get_rag_service()

# List of PDF URLs to ingest
urls = [
    "https://example.com/document1.pdf",
    "https://example.com/document2.pdf"
]

# Ingest documents
results = rag_service.ingest_urls(urls)

# Check results
print(f"Successful: {len(results['successful'])}")
print(f"Failed: {len(results['failed'])}")
print(f"Total vectors: {results['total_vectors']}")
```

## What Gets Embedded?

The system extracts and embeds:

1. **Text Content**: 
   - Paragraphs and text blocks
   - Preserves structure and context
   - Hierarchical chunking for better retrieval

2. **Tables**:
   - Complete table structure preserved
   - Headers and rows maintained
   - Both structured data and text representation stored

3. **Images**:
   - Product images
   - Performance graphs
   - Efficiency charts
   - Any other images in the PDF

## Embedding Model

Currently using **CLIP (ViT-B/32)** for embeddings:
- Unified embeddings for text and images
- 512-dimensional vectors
- Cosine similarity for retrieval

To change the model, set in `.env`:
```
CLIP_MODEL=ViT-L/14  # or ViT-B/16, RN50, etc.
```

## Verification

After ingestion, verify in the Streamlit UI:

1. Go to **"System Stats"** page
2. Click **"Refresh Stats"**
3. Check the **"Total Vectors"** count

Or query the documents:

1. Go to **"Query Documents"** page
2. Enter a test query
3. Verify results are returned

## Troubleshooting

### "Connection Error" to Milvus
- Ensure Milvus is running: `docker ps --filter "name=dea-general"`
- Check if port 19530 is accessible
- Verify `.env` has correct `MILVUS_HOST` and `MILVUS_PORT`

### "Error downloading PDF"
- Verify URLs are accessible
- Check if PDFs require authentication
- Ensure PDFs are not corrupted

### "No content extracted"
- PDF might be image-based (scanned)
- Consider OCR preprocessing for scanned PDFs
- Check if PDF is password-protected

### Slow processing
- Large PDFs take time to process
- CLIP model loading takes time on first run
- Consider processing in batches for many documents

## Next Steps

After ingestion:
1. **Query your documents** using the Streamlit UI
2. **Test retrieval** with various queries
3. **Fine-tune chunking** if needed (modify `chunker.py`)
4. **Adjust embedding model** if retrieval quality is poor

