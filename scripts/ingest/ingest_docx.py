import json
from pathlib import Path
from docx import Document

BASE_DIR = Path("C:/Ministral_Project")
RAW_DOCX = BASE_DIR / "data" / "raw" / "docx"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def extract_docx_text(file_path: Path) -> str:
    doc = Document(file_path)
    paragraphs = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))

    return "\n".join(paragraphs)


def save_output(source_file: Path, extracted_text: str):
    output = {
        "source_file": source_file.name,
        "file_type": "docx",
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


def process_docx_files():
    for file in RAW_DOCX.glob("*.docx"):
        try:
            extracted_text = extract_docx_text(file)
            save_output(file, extracted_text)
        except Exception as e:
            print(f"Error processing DOCX {file.name}: {e}")


if __name__ == "__main__":
    process_docx_files()
    print("DOCX ingestion complete.")