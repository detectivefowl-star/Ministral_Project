import json
from pathlib import Path

BASE_DIR = Path("C:/Ministral_Project")
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "knowledge_base.json"


def load_json_files():
    records = []

    for file in PROCESSED_DIR.glob("*.json"):
        if file.name == "knowledge_base.json":
            continue

        try:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)
                records.append(data)
        except Exception as e:
            print(f"Error reading {file.name}: {e}")

    return records


def main():
    records = load_json_files()

    output = {
        "total_documents": len(records),
        "documents": records
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Knowledge base created: {OUTPUT_FILE.name}")
    print(f"Total documents merged: {len(records)}")


if __name__ == "__main__":
    main()