from pathlib import Path
from datetime import datetime
import json
import pandas as pd

BASE_DIR = Path("C:/Ministral_Project")
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs" / "analyses"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_processed_csv_json():
    records = []

    for file in PROCESSED_DIR.glob("*.json"):
        if file.name in ["knowledge_base.json", "chunks.json", "hook_chunks.json", "all_chunks.json"]:
            continue

        try:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if data.get("file_type") == "csv":
                records.append(data)
        except Exception as e:
            print(f"Error reading {file.name}: {e}")

    return records


def safe_to_number(value):
    try:
        if isinstance(value, str):
            value = value.replace("%", "").replace(",", "").strip()
        return float(value)
    except Exception:
        return 0.0


def parse_extracted_rows(extracted_text: str):
    lines = extracted_text.splitlines()
    data_rows = []

    for line in lines:
        if not line.startswith("Dialer:"):
            continue

        row = {}
        parts = [p.strip() for p in line.split("|")]

        for part in parts:
            if ":" in part:
                key, value = part.split(":", 1)
                row[key.strip()] = value.strip()

        data_rows.append(row)

    return data_rows


def build_row_level_table(records):
    row_output = []

    for record in records:
        source_file = record.get("source_file", "Unknown")
        extracted_text = record.get("extracted_text", "")
        parsed_rows = parse_extracted_rows(extracted_text)

        for idx, row in enumerate(parsed_rows, start=1):
            row_output.append({
                "source_file": source_file,
                "row_number": idx,
                "dialer_value": round(safe_to_number(row.get("Dialer", 0)), 4),
                "ri_value": round(safe_to_number(row.get("RI", 0)), 4),
                "raw_total_calls": row.get("Total Calls", ""),
                "raw_raxfer": row.get("RAXFER", "")
            })

    df = pd.DataFrame(row_output)

    if not df.empty:
        df = df.sort_values(by=["ri_value", "dialer_value"], ascending=[False, False]).reset_index(drop=True)

    return df


def build_file_summary(records):
    summary = []

    for record in records:
        source_file = record.get("source_file", "Unknown")
        structured_data = record.get("structured_data", {})
        rows = structured_data.get("rows", 0)
        columns = structured_data.get("columns", 0)
        column_names = structured_data.get("column_names", [])
        extracted_text = record.get("extracted_text", "")

        parsed_rows = parse_extracted_rows(extracted_text)

        total_dialers = len(parsed_rows)
        avg_ri = 0.0
        avg_dialer = 0.0
        best_ri = 0.0
        best_dialer = 0.0

        if parsed_rows:
            ri_values = [safe_to_number(r.get("RI", 0)) for r in parsed_rows]
            dialer_values = [safe_to_number(r.get("Dialer", 0)) for r in parsed_rows]
            avg_ri = sum(ri_values) / len(parsed_rows)
            avg_dialer = sum(dialer_values) / len(parsed_rows)
            best_ri = max(ri_values)
            best_dialer = max(dialer_values)

        summary.append({
            "source_file": source_file,
            "rows": rows,
            "columns": columns,
            "total_dialer_rows": total_dialers,
            "avg_dialer_value": round(avg_dialer, 4),
            "best_dialer_value": round(best_dialer, 4),
            "avg_ri_value": round(avg_ri, 4),
            "best_ri_value": round(best_ri, 4),
            "column_names": ", ".join(column_names)
        })

    return pd.DataFrame(summary)


def save_text_report(title: str, content: str, report_name: str):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = OUTPUT_DIR / f"{report_name}_{timestamp}.txt"

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(title + "\n")
        f.write("=" * 100 + "\n")
        f.write(content)

    print(f"Saved stats report to: {output_file}")


def main():
    print("Loading processed CSV records...")
    records = load_processed_csv_json()

    if not records:
        print("No processed CSV JSON files found.")
        return

    summary_df = build_file_summary(records)
    rows_df = build_row_level_table(records)

    print("=" * 100)
    print("CSV PERFORMANCE OVERVIEW")
    print("=" * 100)
    print(summary_df.to_string(index=False))
    print()

    print("=" * 100)
    print("ROW-LEVEL RANKING")
    print("=" * 100)
    print(rows_df.to_string(index=False))
    print()

    report_content = (
        "CSV PERFORMANCE OVERVIEW\n"
        + summary_df.to_string(index=False)
        + "\n\nROW-LEVEL RANKING\n"
        + rows_df.to_string(index=False)
    )

    save_text_report("CSV PERFORMANCE REPORT", report_content, "csv_performance_ranking")


if __name__ == "__main__":
    main()
