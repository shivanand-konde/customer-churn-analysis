"""Basic, reproducible profiling for a customer churn CSV dataset.

Place the source CSV at data/raw/customer_churn.csv.
This script does not train a model or claim predictive performance.
"""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "raw" / "customer_churn.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "customer_churn_cleaned.csv"

CHURN_CANDIDATES = ("Churn", "churn", "Exited", "exited", "IsChurn", "is_churn")


def find_churn_column(columns: pd.Index) -> str | None:
    """Return a likely churn target column, if one is present."""
    lookup = {str(column).strip().lower(): str(column) for column in columns}
    for candidate in CHURN_CANDIDATES:
        match = lookup.get(candidate.lower())
        if match:
            return match
    return None


def main() -> int:
    if not INPUT_FILE.exists():
        print(f"Dataset not found: {INPUT_FILE}")
        print("Add a permitted CSV dataset at data/raw/customer_churn.csv.")
        return 1

    try:
        df = pd.read_csv(INPUT_FILE)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        print(f"Could not read dataset: {exc}")
        return 1

    if df.empty:
        print("The CSV contains no rows. Please check the source file.")
        return 1

    print("\n=== Dataset overview ===")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")
    print("\nColumn types:")
    print(df.dtypes.to_string())
    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False).to_string())
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    churn_column = find_churn_column(df.columns)
    if churn_column:
        print(f"\nChurn distribution ({churn_column}):")
        print(df[churn_column].value_counts(dropna=False).to_string())
        print("\nChurn distribution (%):")
        print((df[churn_column].value_counts(normalize=True, dropna=False) * 100).round(2).to_string())
    else:
        print("\nNo commonly named churn target column found.")
        print("Set the target column explicitly after checking the dataset schema.")

    cleaned = df.drop_duplicates().copy()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved deduplicated data to: {OUTPUT_FILE.relative_to(ROOT)}")
    print(f"Rows removed as exact duplicates: {len(df) - len(cleaned):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
