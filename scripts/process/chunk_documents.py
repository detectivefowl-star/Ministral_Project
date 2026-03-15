import json
from pathlib import Path

BASE_DIR = Path("C:/Ministral_Project")
KNOWLEDGE_FILE = BASE_DIR / "data" / "processed" / "knowledge_base.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "chunks.json"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


def chunk_text(text, chunk_size=800, overlap=120):
    chunks = []
    start = 0
    text = text.strip()

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def main():
    if not KNOWLEDGE_FILE.exists():
        print("knowledge_base.json not found.")
        return

    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        kb = json.load(f)

    all_chunks = []
    chunk_id = 1

    for doc in kb.get("documents", []):
        source_file = doc.get("source_file", "")
        file_type = doc.get("file_type", "")
        extracted_text = doc.get("extracted_text", "")

        if source_file.lower().endswith(".csv"):
            print(f"Skipping dirty CSV for now: {source_file}")
            continue

        chunks = chunk_text(extracted_text, CHUNK_SIZE, CHUNK_OVERLAP)

        for index, chunk in enumerate(chunks, start=1):
            all_chunks.append({
                "chunk_id": f"chunk_{chunk_id}",
                "source_file": source_file,
                "file_type": file_type,
                "chunk_index": index,
                "text": chunk
            })
            chunk_id += 1

    output = {
        "total_chunks": len(all_chunks),
        "chunks": all_chunks
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Chunks created: {OUTPUT_FILE.name}")
    print(f"Total chunks: {len(all_chunks)}")


if __name__ == "__main__":
    main()