"""Generate reproducible exploratory analysis charts and summaries."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "customer_churn_prepared.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def save_figure(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> int:
    if not INPUT_FILE.is_file():
        print(f"Prepared dataset not found: {INPUT_FILE}", file=sys.stderr)
        print("Run: python src/download_data.py", file=sys.stderr)
        print("Then run: python src/prepare_data.py", file=sys.stderr)
        return 1

    try:
        df = pd.read_csv(INPUT_FILE)
        if df.empty:
            raise ValueError("Prepared dataset contains no rows.")
        if "Churn" not in df.columns:
            raise ValueError("Expected target column 'Churn' was not found.")

        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        for column in ["tenure", "MonthlyCharges", "TotalCharges"]:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        churn_counts = df["Churn"].value_counts(dropna=False)
        churn_rate = float(df["Churn"].eq("Yes").mean() * 100)
        numeric_columns = [
            column for column in ["tenure", "MonthlyCharges", "TotalCharges"]
            if column in df.columns
        ]

        sns.set_theme(style="whitegrid")
        ax = sns.barplot(x=churn_counts.index.astype(str), y=churn_counts.values)
        ax.set_title("Customer count by churn status")
        ax.set_xlabel("Churn")
        ax.set_ylabel("Customers")
        for bar, value in zip(ax.patches, churn_counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom")
        save_figure("eda_churn_distribution.png")

        missing = df.isna().sum().sort_values(ascending=False)
        missing = missing[missing > 0]
        if not missing.empty:
            ax = sns.barplot(x=missing.values, y=missing.index.astype(str), orient="h")
            ax.set_title("Missing values by column")
            ax.set_xlabel("Missing values")
            ax.set_ylabel("Column")
            save_figure("eda_missing_values.png")

        if numeric_columns:
            numeric_summary = df.groupby("Churn")[numeric_columns].agg(["count", "mean", "median", "std"])
            numeric_summary.to_csv(REPORTS_DIR / "numeric_by_churn.csv")

            melted = df.melt(
                id_vars="Churn",
                value_vars=numeric_columns,
                var_name="Feature",
                value_name="Value",
            )
            ax = sns.boxplot(data=melted, x="Feature", y="Value", hue="Churn")
            ax.set_title("Numerical features by churn status")
            ax.set_xlabel("Feature")
            ax.set_ylabel("Value")
            save_figure("eda_numeric_by_churn.png")

            numeric_corr = df[numeric_columns + ["Churn"]].copy()
            numeric_corr["ChurnYes"] = numeric_corr["Churn"].eq("Yes").astype(int)
            corr = numeric_corr[numeric_columns + ["ChurnYes"]].corr()
            ax = sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0)
            ax.set_title("Numerical feature correlation with churn")
            save_figure("eda_correlation_heatmap.png")

        segment_columns = [
            column for column in [
                "Contract",
                "InternetService",
                "PaymentMethod",
                "PaperlessBilling",
                "gender",
            ]
            if column in df.columns
        ]
        segment_rows = []
        for column in segment_columns:
            segment = (
                df.groupby(column, dropna=False)
                .agg(
                    customers=("Churn", "size"),
                    churned=("Churn", lambda values: values.eq("Yes").sum()),
                )
                .reset_index()
            )
            segment["churn_rate_percent"] = segment["churned"] / segment["customers"] * 100
            segment["feature"] = column
            segment.rename(columns={column: "segment"}, inplace=True)
            segment_rows.append(segment)

            ax = sns.barplot(data=segment, x="segment", y="churn_rate_percent")
            ax.set_title(f"Churn rate by {column}")
            ax.set_xlabel(column)
            ax.set_ylabel("Churn rate (%)")
            ax.tick_params(axis="x", rotation=25)
            save_figure(f"eda_churn_by_{column.lower()}.png")

        if segment_rows:
            pd.concat(segment_rows, ignore_index=True).to_csv(
                REPORTS_DIR / "segment_churn_rates.csv",
                index=False,
            )

        if "tenure" in df.columns:
            tenure_bins = [-1, 11, 23, 47, np.inf]
            tenure_labels = ["0-11 months", "12-23 months", "24-47 months", "48+ months"]
            df["tenure_group"] = pd.cut(
                df["tenure"],
                bins=tenure_bins,
                labels=tenure_labels,
            )
            tenure = (
                df.groupby("tenure_group", observed=True)
                .agg(
                    customers=("Churn", "size"),
                    churned=("Churn", lambda values: values.eq("Yes").sum()),
                )
                .reset_index()
            )
            tenure["churn_rate_percent"] = tenure["churned"] / tenure["customers"] * 100
            tenure.to_csv(REPORTS_DIR / "tenure_churn_rates.csv", index=False)

            ax = sns.barplot(data=tenure, x="tenure_group", y="churn_rate_percent")
            ax.set_title("Churn rate by tenure group")
            ax.set_xlabel("Tenure group")
            ax.set_ylabel("Churn rate (%)")
            save_figure("eda_churn_by_tenure.png")

        report = [
            "# Exploratory Data Analysis Summary",
            "",
            f"- Rows: {len(df):,}",
            f"- Columns: {len(df.columns):,}",
            f"- Churned customers (`Yes`): {int(churn_counts.get('Yes', 0)):,.0f}",
            f"- Overall churn rate: {churn_rate:.2f}%",
            f"- Missing `TotalCharges`: {int(df['TotalCharges'].isna().sum()) if 'TotalCharges' in df.columns else 'N/A'}",
            "",
            "Generated charts are in `reports/figures/`.",
            "Segment tables are in `reports/segment_churn_rates.csv`.",
            "These are descriptive findings, not causal evidence.",
            "",
        ]
        (REPORTS_DIR / "eda_summary.md").write_text(
            "\n".join(report),
            encoding="utf-8",
        )

        print(f"EDA complete: {len(df):,} rows.")
        print(f"Overall churn rate: {churn_rate:.2f}%")
        print(f"Charts and reports saved under: {REPORTS_DIR}")
        return 0
    except (OSError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        print(f"EDA failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
