import json
import csv
from pathlib import Path

BASE_DIR = Path("C:/Ministral_Project")
RAW_METADATA_CSV = BASE_DIR / "data" / "raw" / "csv" / "campaign_metadata_map.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "metadata_chunks.json"


def safe_str(value):
    if value is None:
        return ""
    return str(value).strip()


def main():
    if not RAW_METADATA_CSV.exists():
        print("campaign_metadata_map.csv not found.")
        return

    chunks = []

    with open(RAW_METADATA_CSV, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for i, row in enumerate(reader, start=1):
            source_file = safe_str(row.get("source_file"))
            row_number = safe_str(row.get("row_number"))
            bot_name = safe_str(row.get("bot_name"))
            accent = safe_str(row.get("accent"))
            script_variant = safe_str(row.get("script_variant"))
            campaign_name = safe_str(row.get("campaign_name"))
            notes = safe_str(row.get("notes"))

            text = (
                f"Metadata Map Entry\n"
                f"Source File: {source_file}\n"
                f"Row Number: {row_number}\n"
                f"Bot Name: {bot_name}\n"
                f"Accent: {accent}\n"
                f"Script Variant: {script_variant}\n"
                f"Campaign Name: {campaign_name}\n"
                f"Notes: {notes}"
            )

            chunks.append({
                "chunk_id": f"metadata_chunk_{i}",
                "source_file": "campaign_metadata_map.csv",
                "file_type": "csv",
                "chunk_index": i,
                "row_number": row_number,
                "bot_name": bot_name,
                "accent": accent,
                "script_variant": script_variant,
                "campaign_name": campaign_name,
                "text": text
            })

    output = {
        "total_chunks": len(chunks),
        "chunks": chunks
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Metadata chunks created: {OUTPUT_FILE.name}")
    print(f"Total metadata chunks: {len(chunks)}")


if __name__ == "__main__":
    main()
