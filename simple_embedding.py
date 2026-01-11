"""Simple script to generate embeddings for multiple sentences and store in ChromaDB"""

from sentence_transformers import SentenceTransformer
import chromadb

# Generate embeddings for multiple sentences
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# # Multiple sentences (5-word sentences)
# sentences = [
#     "I love programming in Python",
#     "Machine learning is fascinating",
#     "Data science requires statistics",
#     "Web development uses JavaScript",
#     "Python is great for data analysis"
# ]

# # Generate embeddings for all sentences
# embeddings = model.encode(sentences)

# print(f"Generated embeddings for {len(sentences)} sentences:")
# for i, sentence in enumerate(sentences, 1):
#     print(f"  {i}. {sentence}")
#     print(f"     Embedding dimension: {len(embeddings[i-1])}\n")

# Store in ChromaDB (using new API)
client = chromadb.PersistentClient(path="chroma_db")

# IMPORTANT: Use the SAME collection name as where you stored data!
# Based on view_chromadb output, your data is in "sentence" (singular), not "sentences" (plural)
collection = client.get_or_create_collection(name="sentence")  # Changed to "sentence" (singular)

# Check if collection has data
count = collection.count()
print(f"Collection 'sentence' has {count} documents\n")

# Query the collection
if count > 0:
    results = collection.query(
        query_embeddings=[model.encode("what is my name?").tolist()],
        n_results=1
    )
    print("Query Results:")
    print(f"  IDs: {results['ids']}")
    print(f"  Documents: {results['documents']}")
    print(f"  Distances: {results['distances']}")
else:
    print("⚠️  Collection is empty! No data to query.")
    print("\nTo add data, uncomment the storage code above.")