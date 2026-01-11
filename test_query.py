"""Test query to check what's in ChromaDB and query correctly"""

from sentence_transformers import SentenceTransformer
import chromadb

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="chroma_db")

# Check all collections
print("=" * 60)
print("Collections in ChromaDB:")
print("=" * 60)
collections = client.list_collections()
for col in collections:
    count = col.count()
    print(f"Collection: '{col.name}' - {count} documents")

# Try querying 'sentence' collection (singular) - this has data
print("\n" + "=" * 60)
print("Querying 'sentence' collection (has data):")
print("=" * 60)
try:
    collection = client.get_collection(name="sentence")
    results = collection.query(
        query_embeddings=[model.encode("what is my name?").tolist()],
        n_results=1
    )
    print("✅ Results found:")
    print(f"   IDs: {results['ids']}")
    print(f"   Documents: {results['documents']}")
    print(f"   Distances: {results['distances']}")
except Exception as e:
    print(f"❌ Error: {e}")

# Try querying 'sentences' collection (plural) - this is empty
print("\n" + "=" * 60)
print("Querying 'sentences' collection (empty):")
print("=" * 60)
try:
    collection = client.get_collection(name="sentences")
    count = collection.count()
    print(f"Collection has {count} documents")
    if count > 0:
        results = collection.query(
            query_embeddings=[model.encode("what is my name?").tolist()],
            n_results=1
        )
        print("✅ Results found:")
        print(f"   IDs: {results['ids']}")
        print(f"   Documents: {results['documents']}")
    else:
        print("❌ No documents in this collection - that's why you get no results!")
except Exception as e:
    print(f"❌ Error: {e}")

