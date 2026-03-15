import json
from pathlib import Path

BASE_DIR = Path("C:/Ministral_Project")
DOC_CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks.json"
HOOK_CHUNKS_FILE = BASE_DIR / "data" / "processed" / "hook_chunks.json"
METADATA_CHUNKS_FILE = BASE_DIR / "data" / "processed" / "metadata_chunks.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "all_chunks.json"


def load_json(path: Path):
    if not path.exists():
        return {"total_chunks": 0, "chunks": []}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    doc_data = load_json(DOC_CHUNKS_FILE)
    hook_data = load_json(HOOK_CHUNKS_FILE)
    metadata_data = load_json(METADATA_CHUNKS_FILE)

    doc_chunks = doc_data.get("chunks", [])
    hook_chunks = hook_data.get("chunks", [])
    metadata_chunks = metadata_data.get("chunks", [])

    all_chunks = doc_chunks + hook_chunks + metadata_chunks

    output = {
        "total_chunks": len(all_chunks),
        "document_chunks": len(doc_chunks),
        "hook_chunks": len(hook_chunks),
        "metadata_chunks": len(metadata_chunks),
        "chunks": all_chunks
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Combined chunk file created: {OUTPUT_FILE.name}")
    print(f"Document chunks: {len(doc_chunks)}")
    print(f"Hook chunks: {len(hook_chunks)}")
    print(f"Metadata chunks: {len(metadata_chunks)}")
    print(f"Total combined chunks: {len(all_chunks)}")


if __name__ == "__main__":
    main()
