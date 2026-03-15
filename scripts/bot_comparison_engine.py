from pathlib import Path
from datetime import datetime
import json
import csv
import pandas as pd

BASE_DIR = Path("C:/Ministral_Project")
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_CSV_DIR = BASE_DIR / "data" / "raw" / "csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "analyses"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_to_number(value):
    try:
        if isinstance(value, str):
            value = value.replace("%", "").replace(",", "").strip()
        return float(value)
    except Exception:
        return 0.0


def load_processed_csv_json():
    records = []

    for file in PROCESSED_DIR.glob("*.json"):
        if file.name in ["knowledge_base.json", "chunks.json", "hook_chunks.json", "metadata_chunks.json", "all_chunks.json"]:
            continue

        try:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if data.get("file_type") == "csv" and data.get("source_file") != "campaign_metadata_map.csv":
                records.append(data)
        except Exception as e:
            print(f"Error reading {file.name}: {e}")

    return records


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


def build_performance_rows(records):
    output = []

    for record in records:
        source_file = record.get("source_file", "Unknown")
        extracted_text = record.get("extracted_text", "")
        parsed_rows = parse_extracted_rows(extracted_text)

        for idx, row in enumerate(parsed_rows, start=1):
            output.append({
                "source_file": source_file,
                "row_number": idx,
                "dialer_value": round(safe_to_number(row.get("Dialer", 0)), 4),
                "ri_value": round(safe_to_number(row.get("RI", 0)), 4),
                "raw_total_calls": row.get("Total Calls", ""),
                "raw_raxfer": row.get("RAXFER", "")
            })

    return pd.DataFrame(output)


def load_metadata_map():
    metadata_file = RAW_CSV_DIR / "campaign_metadata_map.csv"
    if not metadata_file.exists():
        return pd.DataFrame(columns=[
            "source_file", "row_number", "bot_name", "accent", "script_variant", "campaign_name", "notes"
        ])

    rows = []
    with open(metadata_file, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "source_file": str(row.get("source_file", "")).strip(),
                "row_number": int(str(row.get("row_number", "0")).strip() or 0),
                "bot_name": str(row.get("bot_name", "")).strip(),
                "accent": str(row.get("accent", "")).strip(),
                "script_variant": str(row.get("script_variant", "")).strip(),
                "campaign_name": str(row.get("campaign_name", "")).strip(),
                "notes": str(row.get("notes", "")).strip(),
            })

    return pd.DataFrame(rows)


def save_text_report(title: str, content: str, report_name: str):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = OUTPUT_DIR / f"{report_name}_{timestamp}.txt"

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(title + "\n")
        f.write("=" * 100 + "\n")
        f.write(content)

    print(f"Saved comparison report to: {output_file}")


def main():
    print("Loading performance rows...")
    perf_records = load_processed_csv_json()
    perf_df = build_performance_rows(perf_records)

    if perf_df.empty:
        print("No performance rows found.")
        return

    print("Loading metadata map...")
    meta_df = load_metadata_map()

    merged = perf_df.merge(
        meta_df,
        on=["source_file", "row_number"],
        how="left"
    )

    merged = merged.sort_values(by=["ri_value", "dialer_value"], ascending=[False, False]).reset_index(drop=True)

    print("=" * 100)
    print("ROW-LEVEL PERFORMANCE WITH METADATA")
    print("=" * 100)
    print(merged.to_string(index=False))
    print()

    if "bot_name" in merged.columns and merged["bot_name"].notna().any():
        bot_summary = (
            merged.groupby("bot_name", dropna=False)
            .agg(
                rows=("row_number", "count"),
                avg_ri=("ri_value", "mean"),
                best_ri=("ri_value", "max"),
                avg_dialer=("dialer_value", "mean")
            )
            .reset_index()
            .sort_values(by=["avg_ri", "best_ri"], ascending=[False, False])
        )

        print("=" * 100)
        print("BOT SUMMARY")
        print("=" * 100)
        print(bot_summary.to_string(index=False))
        print()
    else:
        bot_summary = pd.DataFrame()

    if "accent" in merged.columns and merged["accent"].notna().any():
        accent_summary = (
            merged.groupby("accent", dropna=False)
            .agg(
                rows=("row_number", "count"),
                avg_ri=("ri_value", "mean"),
                best_ri=("ri_value", "max"),
                avg_dialer=("dialer_value", "mean")
            )
            .reset_index()
            .sort_values(by=["avg_ri", "best_ri"], ascending=[False, False])
        )

        print("=" * 100)
        print("ACCENT SUMMARY")
        print("=" * 100)
        print(accent_summary.to_string(index=False))
        print()
    else:
        accent_summary = pd.DataFrame()

    report_parts = [
        "ROW-LEVEL PERFORMANCE WITH METADATA",
        merged.to_string(index=False)
    ]

    if not bot_summary.empty:
        report_parts.extend(["", "BOT SUMMARY", bot_summary.to_string(index=False)])

    if not accent_summary.empty:
        report_parts.extend(["", "ACCENT SUMMARY", accent_summary.to_string(index=False)])

    save_text_report(
        "BOT / ACCENT COMPARISON REPORT",
        "\n".join(report_parts),
        "bot_accent_comparison"
    )


if __name__ == "__main__":
    main()
