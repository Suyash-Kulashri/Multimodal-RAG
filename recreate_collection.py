"""
Script to recreate Milvus collection with new schema (includes content_hash for deduplication)
WARNING: This will delete all existing data in the collection!
"""

from general.milvus_db import MilvusDB
from general.embedder import MultimodalEmbedder
import sys

def recreate_collection():
    """Recreate collection with new schema"""
    print("⚠️  WARNING: This will DELETE all existing data in the collection!")
    response = input("Are you sure you want to continue? (yes/no): ")
    
    if response.lower() != 'yes':
        print("Cancelled.")
        return
    
    try:
        # Initialize embedder to get embedding dimension
        embedder = MultimodalEmbedder()
        embedding_dim = embedder.get_embedding_dim()
        
        # Connect to Milvus
        db = MilvusDB(embedding_dim=embedding_dim)
        
        # Delete existing collection
        if db.collection:
            collection_name = db.collection_name
            print(f"\n🗑️  Deleting existing collection: {collection_name}")
            from pymilvus import utility
            utility.drop_collection(collection_name)
            print(f"✅ Collection deleted")
        
        # Create new collection with updated schema
        print(f"\n🆕 Creating new collection with updated schema...")
        db._create_collection()
        print(f"✅ Collection recreated successfully!")
        print(f"\n📝 New schema includes:")
        print(f"   - content_hash field for deduplication")
        print(f"   - updated_at field for tracking updates")
        print(f"   - Improved content truncation for large documents")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    recreate_collection()

