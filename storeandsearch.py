from fastapi import FastAPI, UploadFile, File, HTTPException
from sentence_transformers import SentenceTransformer
import chromadb
import uuid
# Asked in SAP
app = FastAPI()

@app.post("/uploadtext")
async def upload_text(file: UploadFile = File(...)):
    if not file.filename.endswith(".txt"):
        raise HTTPException(status_code = 400, detail="Not .txt file it is.")
    
    content_bytes = await file.read()
    sentence = content_bytes.decode("utf-8")  # Decode bytes to string
    
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # Generate embeddings for all sentence
    embedding = model.encode(sentence)

    # Store in ChromaDB (using new API)
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_or_create_collection(name="sentence")

    id = uuid.uuid4()
    collection.add(
    ids=str(id),
    documents=[sentence],
    embeddings=[embedding.tolist()]
    )

    print(f"✅ Successfully stored {len(sentence)} embeddings in ChromaDB!")
    print(f"Collection: 'sentence'")
    print(f"IDs stored: {id}")

    
    return f"Read file Successfully!! content {sentence}"


@app.post("/queryDB")
async def upload_text(query:str):
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_or_create_collection(name="sentence")

    results = collection.query(
            query_embeddings=[model.encode(query).tolist()],  # Use the query parameter instead of hardcoded text
            n_results=1
        )
    print(results)
    return "result is :"