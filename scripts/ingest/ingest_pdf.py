import json
from pathlib import Path
import fitz

BASE_DIR = Path("C:/Ministral_Project")
RAW_PDF = BASE_DIR / "data" / "raw" / "pdf"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def extract_pdf_text(file_path: Path) -> str:
    text_parts = []
    doc = fitz.open(file_path)

    for page_num, page in enumerate(doc, start=1):
        page_text = page.get_text().strip()
        if page_text:
            text_parts.append(f"[Page {page_num}]")
            text_parts.append(page_text)

    doc.close()
    return "\n\n".join(text_parts)


def save_output(source_file: Path, extracted_text: str):
    output = {
        "source_file": source_file.name,
        "file_type": "pdf",
        "extracted_text": extracted_text,
        "structured_data": {
            "character_count": len(extracted_text),
            "line_count": len(extracted_text.splitlines())
        },
        "tags": []
    }

    output_file = PROCESSED_DIR / f"{source_file.stem}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Processed: {source_file.name} -> {output_file.name}")


def process_pdf_files():
    for file in RAW_PDF.glob("*.pdf"):
        try:
            extracted_text = extract_pdf_text(file)
            save_output(file, extracted_text)
        except Exception as e:
            print(f"Error processing PDF {file.name}: {e}")


if __name__ == "__main__":
    process_pdf_files()
    print("PDF ingestion complete.")