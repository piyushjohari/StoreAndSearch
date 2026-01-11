# ChromaDB Sentence Embedding Project

This project demonstrates how to generate sentence embeddings using `sentence-transformers` and store/query them in ChromaDB. It includes scripts for embedding generation, storage, querying, and database exploration.

---

## Features
- **Generate Embeddings**: Use `sentence-transformers` to generate embeddings for sentences.
- **Store in ChromaDB**: Store embeddings in ChromaDB, either in-memory or persisted to disk.
- **Query ChromaDB**: Retrieve similar embeddings using vector similarity.
- **Explore ChromaDB**: View collections and their contents.

---

## Requirements

Install the required Python packages:
```bash
pip install sentence-transformers chromadb fastapi uvicorn
```

---

## Scripts Overview

### 1. `simple_embedding.py`
- Generates embeddings for multiple sentences.
- Stores embeddings in the `sentence` collection in ChromaDB.

#### Usage:
```bash
python simple_embedding.py
```

---

### 2. `storeandsearch.py`
- **Endpoints**:
  - `/uploadtext`: Uploads a `.txt` file, generates embeddings, and stores them in ChromaDB.
  - `/queryDB`: Queries ChromaDB for similar embeddings.

#### Usage:
Run the FastAPI server:
```bash
uvicorn storeandsearch:app --reload
```

Test the endpoints:
- Upload a `.txt` file to `/uploadtext`.
- Query the database using `/queryDB`.

---

### 3. `test_query.py`
- Queries ChromaDB collections to retrieve similar embeddings.
- Demonstrates querying both populated and empty collections.

#### Usage:
```bash
python test_query.py
```

---

### 4. `view_chromadb.py`
- Explores the contents of ChromaDB.
- Lists collections, document counts, and stored embeddings.

#### Usage:
```bash
python view_chromadb.py
```

---

## ChromaDB Configuration

- **In-Memory Mode**: Set `persist_directory=None` to run ChromaDB in memory.
- **Persistent Mode**: Set `persist_directory="chroma_db"` to store data on disk.

---

## Example Workflow

1. **Generate and Store Embeddings**:
   - Use `simple_embedding.py` or the `/uploadtext` endpoint.

2. **Query the Database**:
   - Use `test_query.py` or the `/queryDB` endpoint.

3. **Explore the Database**:
   - Use `view_chromadb.py` to inspect collections and their contents.

---

## Notes
- Ensure the `sentence-transformers` model (`all-MiniLM-L6-v2`) is downloaded before running the scripts.
- Use consistent collection names (e.g., `sentence`) across scripts to avoid confusion.

---

## License
This project is licensed under the MIT License.
