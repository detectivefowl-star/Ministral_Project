import json
import re
from pathlib import Path

BASE_DIR = Path("C:/Ministral_Project")
HOOK_JSON = BASE_DIR / "data" / "processed" / "Hook Library.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "hook_chunks.json"


def split_hook_entries(text: str):
    text = text.strip()

    # Split each hook entry starting at "Hook Name:"
    parts = re.split(r'(?=Hook Name:)', text)
    entries = []

    for part in parts:
        part = part.strip()
        if part and "Hook Name:" in part:
            entries.append(part)

    return entries


def extract_field(entry: str, field_name: str):
    pattern = rf"{re.escape(field_name)}\s*(.*)"
    match = re.search(pattern, entry)
    return match.group(1).strip() if match else ""


def main():
    if not HOOK_JSON.exists():
        print("Hook Library.json not found.")
        return

    with open(HOOK_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    text = data.get("extracted_text", "")
    if not text:
        print("No extracted_text found in Hook Library.json.")
        return

    entries = split_hook_entries(text)
    chunks = []

    for i, entry in enumerate(entries, start=1):
        hook_name = extract_field(entry, "Hook Name:")
        hook_family = extract_field(entry, "Hook Family:")

        chunks.append({
            "chunk_id": f"hook_chunk_{i}",
            "source_file": "Hook Library.docx",
            "file_type": "docx",
            "chunk_index": i,
            "hook_name": hook_name,
            "hook_family": hook_family,
            "text": entry
        })

    output = {
        "total_chunks": len(chunks),
        "chunks": chunks
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Hook chunks created: {OUTPUT_FILE.name}")
    print(f"Total hook chunks: {len(chunks)}")


if __name__ == "__main__":
    main()