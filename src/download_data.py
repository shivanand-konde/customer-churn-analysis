"""Download the IBM Telco Customer Churn sample CSV."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from urllib.request import Request, urlopen

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "raw" / "customer_churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the IBM Telco sample CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination CSV path.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing destination file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output.resolve()

    if output.exists() and not args.force:
        print(f"File already exists: {output}", file=sys.stderr)
        print("Use --force to replace it.", file=sys.stderr)
        return 2

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        request = Request(DATA_URL, headers={"User-Agent": "customer-churn-analysis"})
        with urlopen(request, timeout=60) as response:
            content = response.read()
        output.write_bytes(content)

        df = pd.read_csv(output)
        required = {"customerID", "TotalCharges", "Churn"}
        missing = sorted(required.difference(df.columns))
        if missing:
            raise ValueError(f"Downloaded CSV is missing expected columns: {missing}")
        if df.empty:
            raise ValueError("Downloaded CSV contains no rows.")

        print(f"Downloaded {len(df):,} rows and {len(df.columns):,} columns.")
        print(f"Saved to: {output}")
        return 0
    except (OSError, ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        if output.exists():
            output.unlink()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
