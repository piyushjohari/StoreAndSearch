"""Script to view and explore ChromaDB database contents"""

import chromadb
from chromadb.config import DEFAULT_DATABASE, DEFAULT_TENANT
import os

def view_chromadb(db_path="chroma_db"):
    """View contents of ChromaDB database"""
    
    if not os.path.exists(db_path):
        print(f"ChromaDB directory '{db_path}' does not exist!")
        return
    
    print("=" * 60)
    print(f"Exploring ChromaDB at: {db_path}")
    print("=" * 60)
    
    # Connect to ChromaDB
    client = chromadb.PersistentClient(path=db_path)
    
    # List all collections
    print("\n📁 Collections in database:")
    print("-" * 60)
    try:
        collections = client.list_collections()
        if not collections:
            print("No collections found in the database.")
            return
        
        for i, collection in enumerate(collections, 1):
            print(f"\n{i}. Collection: '{collection.name}'")
            print(f"   ID: {collection.id}")
            
            # Get collection count
            count = collection.count()
            print(f"   Number of documents: {count}")
            
            # Get all items from collection
            if count > 0:
                results = collection.get(include=["documents", "embeddings", "metadatas"])
                
                print(f"\n   Documents in '{collection.name}':")
                print("   " + "-" * 56)
                
                for idx, (doc_id, doc, embedding) in enumerate(
                    zip(
                        results["ids"],
                        results["documents"],
                        results["embeddings"]
                    ),
                    1
                ):
                    print(f"\n   [{idx}] ID: {doc_id}")
                    print(f"       Document: {doc[:80]}{'...' if len(doc) > 80 else ''}")
                    print(f"       Embedding dimension: {len(embedding)}")
                    print(f"       Embedding (first 5 values): {embedding[:5]}")
                
                # Show metadatas if they exist
                if results.get("metadatas"):
                    print(f"\n   Metadata:")
                    for idx, metadata in enumerate(results["metadatas"], 1):
                        if metadata:
                            print(f"   [{idx}] {metadata}")
                            
    except Exception as e:
        print(f"Error reading collections: {e}")
    
    # Show directory structure
    print("\n\n📂 ChromaDB Directory Structure:")
    print("-" * 60)
    try:
        for root, dirs, files in os.walk(db_path):
            level = root.replace(db_path, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f'{indent}{os.path.basename(root)}/')
            subindent = ' ' * 2 * (level + 1)
            for file in files:
                file_path = os.path.join(root, file)
                file_size = os.path.getsize(file_path)
                print(f'{subindent}{file} ({file_size} bytes)')
    except Exception as e:
        print(f"Error reading directory structure: {e}")


def query_collection(db_path="chroma_db", collection_name="sentences", query_text=None, n_results=3):
    """Query a collection to find similar documents"""
    
    client = chromadb.PersistentClient(path=db_path)
    
    try:
        collection = client.get_collection(name=collection_name)
        print(f"\n🔍 Querying collection: '{collection_name}'")
        print("-" * 60)
        
        if query_text:
            # Generate embedding for query (using sentence-transformers)
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            query_embedding = model.encode(query_text).tolist()
            
            # Query using embedding
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results
            )
            
            print(f"Query: '{query_text}'")
            print(f"\nTop {n_results} similar documents:")
            for i, (doc_id, doc, distance) in enumerate(
                zip(results["ids"][0], results["documents"][0], results["distances"][0]),
                1
            ):
                print(f"\n  {i}. ID: {doc_id}")
                print(f"     Document: {doc}")
                print(f"     Distance: {distance:.4f}")
        else:
            # Just get all documents
            results = collection.get()
            print(f"All documents in collection:")
            for i, (doc_id, doc) in enumerate(zip(results["ids"], results["documents"]), 1):
                print(f"  {i}. ID: {doc_id} | Document: {doc}")
                
    except Exception as e:
        print(f"Error querying collection: {e}")


if __name__ == "__main__":
    # View database contents
    view_chromadb()
    
    # Query example (uncomment to use)
    # query_collection(query_text="programming language", n_results=2)

