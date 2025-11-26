# Multimodal RAG System Setup Guide

## Prerequisites

1. **Python 3.8+**
2. **Milvus Server** - Install and run Milvus (Docker recommended)

## Installation

### 1. Install Milvus

Using Docker Compose (Recommended):
```bash
docker-compose up -d
```

This will start:
- **dea-general**: Milvus server (ports 19530, 9091)
- **dea-general-etcd**: etcd for metadata storage
- **dea-general-minio**: MinIO for object storage

To stop:
```bash
docker-compose down
```

To view logs:
```bash
docker-compose logs -f dea-general
```

Or follow the [official Milvus installation guide](https://milvus.io/docs/install_standalone-docker.md).

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

Note: CLIP installation may take some time as it downloads the model weights.

### 3. Environment Variables (Optional)

Create a `.env` file:
```
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION=multimodal_rag
CLIP_MODEL=ViT-B/32
```

## Usage

### Start the Streamlit App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Workflow

1. **Ingest Documents**: 
   - Go to "Ingest Documents" page
   - Enter PDF URLs (one per line)
   - Click "Process and Ingest"
   - Wait for processing to complete

2. **Query Documents**:
   - Go to "Query Documents" page
   - Enter your query
   - Adjust filters and options
   - Click "Search"
   - View results (text, tables, images)

3. **System Stats**:
   - View collection statistics
   - Check total vectors stored

## Features

- **Multimodal Processing**: Handles text, tables, and images
- **Structure Preservation**: Tables maintain their structure
- **CLIP Embeddings**: Uses CLIP for accurate text-image retrieval
- **Hierarchical Chunking**: Preserves context in chunks
- **Milvus Vector DB**: Fast and scalable vector search

## Troubleshooting

- **Milvus Connection Error**: Ensure Milvus is running on the specified host/port
- **CLIP Model Download**: First run will download model weights (may take time)
- **Memory Issues**: Use smaller CLIP models (ViT-B/32) or reduce batch sizes
- **PDF Processing Errors**: Ensure PDFs are accessible and not corrupted

