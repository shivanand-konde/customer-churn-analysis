"""Prepare the IBM Telco sample CSV for analysis and modeling."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "raw" / "customer_churn.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "customer_churn_prepared.csv"


def main() -> int:
    if not INPUT_FILE.is_file():
        print("Dataset not found. Run: python src/download_data.py", file=sys.stderr)
        return 1

    try:
        df = pd.read_csv(INPUT_FILE)
        if df.empty:
            raise ValueError("The input CSV has no rows.")

        initial_rows = len(df)
        df.columns = [str(column).strip() for column in df.columns]

        if "customerID" in df.columns:
            df = df.drop(columns=["customerID"])

        # TotalCharges is numeric in meaning but may be stored as text because
        # empty values occur in the source sample.
        if "TotalCharges" in df.columns:
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

        if "Churn" not in df.columns:
            raise ValueError("Expected target column 'Churn' was not found.")

        df = df.drop_duplicates().copy()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUTPUT_FILE, index=False)

        print(f"Rows in source: {initial_rows:,}")
        print(f"Rows after duplicate removal: {len(df):,}")
        print(f"Rows removed: {initial_rows - len(df):,}")
        print(f"Missing values by column:\n{df.isna().sum().to_string()}")
        print(f"Churn distribution:\n{df['Churn'].value_counts(dropna=False).to_string()}")
        print(f"Prepared data saved to: {OUTPUT_FILE.relative_to(ROOT)}")
        return 0

    except (OSError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        print(f"Data preparation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
