import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path("C:/Ministral_Project")
RAW_CSV = BASE_DIR / "data" / "raw" / "csv"
RAW_EXCEL = BASE_DIR / "data" / "raw" / "excel"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def dataframe_to_text(df: pd.DataFrame) -> str:
    df = df.fillna("")
    lines = []

    lines.append("Columns: " + ", ".join([str(col) for col in df.columns]))

    for _, row in df.iterrows():
        row_parts = []
        for col in df.columns:
            value = str(row[col]).strip()
            if value:
                row_parts.append(f"{col}: {value}")
        if row_parts:
            lines.append(" | ".join(row_parts))

    return "\n".join(lines)


def save_output(source_file: Path, file_type: str, extracted_text: str, structured_data: dict):
    output = {
        "source_file": source_file.name,
        "file_type": file_type,
        "extracted_text": extracted_text,
        "structured_data": structured_data,
        "tags": []
    }

    output_file = PROCESSED_DIR / f"{source_file.stem}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Processed: {source_file.name} -> {output_file.name}")


def process_csv_files():
    for file in RAW_CSV.glob("*.csv"):
        try:
            df = pd.read_csv(file)
            extracted_text = dataframe_to_text(df)
            structured_data = {
                "rows": int(df.shape[0]),
                "columns": int(df.shape[1]),
                "column_names": [str(col) for col in df.columns]
            }
            save_output(file, "csv", extracted_text, structured_data)
        except Exception as e:
            print(f"Error processing CSV {file.name}: {e}")


def process_excel_files():
    for file in RAW_EXCEL.glob("*.xlsx"):
        try:
            excel_file = pd.ExcelFile(file)
            all_text = []
            sheet_summary = {}

            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file, sheet_name=sheet_name)
                sheet_text = dataframe_to_text(df)
                all_text.append(f"Sheet: {sheet_name}\n{sheet_text}")
                sheet_summary[sheet_name] = {
                    "rows": int(df.shape[0]),
                    "columns": int(df.shape[1]),
                    "column_names": [str(col) for col in df.columns]
                }

            extracted_text = "\n\n".join(all_text)
            structured_data = {
                "sheet_count": len(excel_file.sheet_names),
                "sheets": sheet_summary
            }
            save_output(file, "excel", extracted_text, structured_data)
        except Exception as e:
            print(f"Error processing Excel {file.name}: {e}")


if __name__ == "__main__":
    process_csv_files()
    process_excel_files()
    print("CSV and Excel ingestion complete.")