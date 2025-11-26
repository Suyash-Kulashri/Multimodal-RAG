"""
Script to ingest PDF documents into the vector database
Usage: python ingest_documents.py <url1> <url2> ... or python ingest_documents.py --file urls.txt
"""

import sys
import argparse
from main import get_rag_service
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def ingest_from_urls(urls):
    """Ingest documents from a list of URLs"""
    print(f"\n🚀 Starting ingestion of {len(urls)} document(s)...\n")
    
    rag_service = get_rag_service()
    
    try:
        results = rag_service.ingest_urls(urls)
        
        # Print results
        print("\n" + "="*60)
        print("📊 INGESTION RESULTS")
        print("="*60)
        
        print(f"\n✅ Successful: {len(results['successful'])}")
        print(f"🔄 Updated: {len(results.get('updated', []))}")
        print(f"⏭️  Skipped: {len(results.get('skipped', []))}")
        print(f"❌ Failed: {len(results['failed'])}")
        print(f"📦 Total Vectors Inserted: {results['total_vectors']}")
        
        if results.get('skipped'):
            print("\n⏭️  Skipped Documents (unchanged):")
            for skipped in results['skipped']:
                print(f"\n  📄 {skipped['url']}")
                print(f"     Reason: {skipped['reason']}")
        
        if results.get('updated'):
            print("\n🔄 Updated Documents:")
            for updated in results['updated']:
                print(f"\n  📄 {updated['url']}")
        
        if results['successful']:
            print("\n✅ Successfully Ingested Documents:")
            for success in results['successful']:
                action = success.get('action', 'ingested')
                print(f"\n  📄 {success['url']} ({action})")
                print(f"     - Vectors: {success['vectors_inserted']}")
                print(f"     - Text chunks: {success['text_chunks']}")
                print(f"     - Table chunks: {success['table_chunks']}")
                print(f"     - Image chunks: {success['image_chunks']}")
        
        if results['failed']:
            print("\n❌ Failed Documents:")
            for failure in results['failed']:
                print(f"\n  📄 {failure['url']}")
                print(f"     Error: {failure['error']}")
        
        print("\n" + "="*60)
        print("✅ Ingestion complete!")
        print("="*60 + "\n")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Error during ingestion: {str(e)}\n")
        return None


def main():
    parser = argparse.ArgumentParser(
        description='Ingest PDF documents into the vector database'
    )
    parser.add_argument(
        'urls',
        nargs='*',
        help='PDF URLs to ingest (space-separated)'
    )
    parser.add_argument(
        '--file',
        type=str,
        help='File containing URLs (one per line)'
    )
    
    args = parser.parse_args()
    
    urls = []
    
    # Get URLs from file if provided
    if args.file:
        try:
            with open(args.file, 'r') as f:
                urls = [line.strip() for line in f if line.strip()]
            print(f"📄 Loaded {len(urls)} URL(s) from {args.file}")
        except FileNotFoundError:
            print(f"❌ Error: File '{args.file}' not found")
            sys.exit(1)
        except Exception as e:
            print(f"❌ Error reading file: {str(e)}")
            sys.exit(1)
    
    # Add URLs from command line arguments
    urls.extend(args.urls)
    
    if not urls:
        print("❌ No URLs provided!")
        print("\nUsage:")
        print("  python ingest_documents.py <url1> <url2> ...")
        print("  python ingest_documents.py --file urls.txt")
        print("\nExample:")
        print("  python ingest_documents.py https://example.com/doc1.pdf https://example.com/doc2.pdf")
        sys.exit(1)
    
    # Remove duplicates while preserving order
    seen = set()
    unique_urls = []
    for url in urls:
        if url not in seen:
            seen.add(url)
            unique_urls.append(url)
    
    if len(unique_urls) < len(urls):
        print(f"⚠️  Removed {len(urls) - len(unique_urls)} duplicate URL(s)")
    
    # Ingest documents
    ingest_from_urls(unique_urls)


if __name__ == "__main__":
    main()

