import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

BASE_DIR = Path("C:/Ministral_Project")
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "all_chunks.json"
CHROMA_DIR = str(BASE_DIR / "data" / "embeddings")

MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "campaign_chunks"


def main():
    if not CHUNKS_FILE.exists():
        print("chunks.json not found.")
        return

    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunk_data = json.load(f)

    chunks = chunk_data.get("chunks", [])
    if not chunks:
        print("No chunks found.")
        return

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("Opening ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(name=COLLECTION_NAME)

    ids = []
    documents = []
    metadatas = []
    embeddings = []

    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        text = chunk["text"]
        metadata = {
            "source_file": chunk["source_file"],
            "file_type": chunk["file_type"],
            "chunk_index": chunk["chunk_index"]
        }

        vector = model.encode(text).tolist()

        ids.append(chunk_id)
        documents.append(text)
        metadatas.append(metadata)
        embeddings.append(vector)

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    print(f"Embeddings stored successfully in ChromaDB.")
    print(f"Total embedded chunks: {len(ids)}")


if __name__ == "__main__":
    main()