from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

BASE_DIR = Path("C:/Ministral_Project")
CHROMA_DIR = str(BASE_DIR / "data" / "embeddings")

MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "campaign_chunks"


def main():
    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("Opening ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)

    query = input("Enter your search query: ").strip()
    if not query:
        print("No query entered.")
        return

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=10
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    print("\nTop matching chunks:\n")
    for i, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances), start=1):
        print("=" * 100)
        print(f"Result #{i}")
        print(f"Source File : {meta.get('source_file')}")
        print(f"File Type   : {meta.get('file_type')}")
        print(f"Chunk Index : {meta.get('chunk_index')}")
        print(f"Distance    : {dist}")
        print("-" * 100)
        print(doc[:1200])
        print()

if __name__ == "__main__":
    main()