import json
from pathlib import Path

BASE_DIR = Path("C:/Ministral_Project")
KNOWLEDGE_FILE = BASE_DIR / "data" / "processed" / "knowledge_base.json"


def preview_text(text, length=300):
    text = text.replace("\n", " ").strip()
    return text[:length] + ("..." if len(text) > length else "")


def main():
    if not KNOWLEDGE_FILE.exists():
        print("knowledge_base.json not found.")
        return

    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        kb = json.load(f)

    print(f"Total documents: {kb.get('total_documents', 0)}")
    print("=" * 80)

    for i, doc in enumerate(kb.get("documents", []), start=1):
        source = doc.get("source_file", "Unknown")
        file_type = doc.get("file_type", "Unknown")
        extracted_text = doc.get("extracted_text", "")
        structured_data = doc.get("structured_data", {})

        print(f"[{i}] Source File : {source}")
        print(f"    File Type  : {file_type}")
        print(f"    Preview    : {preview_text(extracted_text)}")
        print(f"    Structure  : {structured_data}")
        print("-" * 80)


if __name__ == "__main__":
    main()