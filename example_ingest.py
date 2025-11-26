"""
Example script showing how to ingest documents
"""

from main import get_rag_service

# Example: Ingest documents from URLs
if __name__ == "__main__":
    # Get the RAG service
    rag_service = get_rag_service()
    
    # Replace with your actual PDF URLs
    pdf_urls = [
        # "https://example.com/technical-doc1.pdf",
        # "https://example.com/technical-doc2.pdf",
    ]
    
    if pdf_urls:
        print("Starting ingestion...")
        results = rag_service.ingest_urls(pdf_urls)
        
        print(f"\n✅ Successfully ingested: {len(results['successful'])} documents")
        print(f"❌ Failed: {len(results['failed'])} documents")
        print(f"📦 Total vectors: {results['total_vectors']}")
    else:
        print("Please add PDF URLs to the pdf_urls list above")

