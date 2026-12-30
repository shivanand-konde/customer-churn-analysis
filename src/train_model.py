"""Train and evaluate baseline churn classifiers on a CSV dataset.

Usage:
    python src/train_model.py --data data/raw/customer_churn.csv
    python src/train_model.py --data data/raw/customer_churn.csv --target Churn

Metrics and model artifacts are written to reports/. Use only with a dataset
whose source and permitted use are documented in the repository README.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "raw" / "customer_churn.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TARGET_CANDIDATES = ("churn", "exited", "ischurn", "is_churn")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline customer churn models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to input CSV.")
    parser.add_argument("--target", type=str, default=None, help="Target column name. Auto-detected if omitted.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction (default: 0.2).")
    parser.add_argument("--random-state", type=int, default=42, help="Reproducibility seed.")
    return parser.parse_args()


def find_target(columns: pd.Index, requested: str | None) -> str:
    if requested:
        if requested not in columns:
            raise ValueError(f"Target column '{requested}' not found. Available columns: {list(columns)}")
        return requested

    normalised = {str(col).strip().lower(): str(col) for col in columns}
    for candidate in TARGET_CANDIDATES:
        if candidate in normalised:
            return normalised[candidate]
    raise ValueError(
        "Could not identify the churn target column. Pass it explicitly with --target COLUMN."
    )


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [c for c in X.columns if c not in numeric_columns]

    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    if not transformers:
        raise ValueError("No usable feature columns remain after excluding the target and ID-like columns.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def main() -> int:
    args = parse_args()
    if not 0.1 <= args.test_size <= 0.5:
        print("Error: --test-size must be between 0.1 and 0.5.", file=sys.stderr)
        return 2
    if not args.data.is_file():
        print(f"Dataset not found: {args.data}", file=sys.stderr)
        print("Add a permitted CSV file or pass its path with --data.", file=sys.stderr)
        return 1

    try:
        df = pd.read_csv(args.data)
        if df.empty:
            raise ValueError("The input CSV has no rows.")

        target = find_target(df.columns, args.target)
        df = df.dropna(subset=[target]).drop_duplicates().copy()
        if len(df) < 10:
            raise ValueError("At least 10 labelled rows are required for a basic train/test split.")

        y_raw = df[target].astype(str).str.strip()
        if y_raw.nunique() != 2:
            raise ValueError(
                f"Expected a binary churn target, but '{target}' has {y_raw.nunique()} classes: "
                f"{y_raw.unique().tolist()[:10]}"
            )

        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw)
        if min(pd.Series(y).value_counts()) < 2:
            raise ValueError("Each target class needs at least two rows for stratified splitting.")

        X = df.drop(columns=[target]).copy()

        # Remove likely identifiers to reduce memorisation and accidental leakage.
        id_like = [
            col for col in X.columns
            if X[col].nunique(dropna=True) / max(len(X), 1) > 0.95
            and (str(col).lower().endswith("id") or str(col).lower() in {"id", "customerid", "customer_id"})
        ]
        if id_like:
            X = X.drop(columns=id_like)
            print(f"Excluded identifier-like columns: {id_like}")

        # Drop columns with no observed values.
        X = X.dropna(axis=1, how="all")
        if X.shape[1] == 0:
            raise ValueError("No feature columns remain after cleaning.")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=args.test_size,
            random_state=args.random_state,
            stratify=y,
        )

        models = {
            "logistic_regression": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=args.random_state,
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=args.random_state,
                n_jobs=-1,
            ),
        }

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        results = {}
        fitted = {}

        for name, estimator in models.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(X_train)),
                    ("classifier", estimator),
                ]
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)
            probabilities = pipeline.predict_proba(X_test)[:, 1]
            metrics = {
                "accuracy": float(accuracy_score(y_test, predictions)),
                "precision": float(precision_score(y_test, predictions, zero_division=0)),
                "recall": float(recall_score(y_test, predictions, zero_division=0)),
                "f1": float(f1_score(y_test, predictions, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, probabilities)),
                "classification_report": classification_report(
                    y_test,
                    predictions,
                    target_names=[str(v) for v in label_encoder.classes_],
                    output_dict=True,
                    zero_division=0,
                ),
            }
            results[name] = metrics
            fitted[name] = pipeline

            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(
                y_test,
                predictions,
                display_labels=label_encoder.classes_,
                cmap="Blues",
                colorbar=False,
                ax=ax,
            )
            ax.set_title(f"{name.replace('_', ' ').title()} — test set")
            fig.tight_layout()
            fig.savefig(FIGURES_DIR / f"{name}_confusion_matrix.png", dpi=150)
            plt.close(fig)

        best_name = max(results, key=lambda key: results[key]["f1"])
        joblib.dump(fitted[best_name], REPORTS_DIR / "best_churn_model.joblib")

        output = {
            "dataset": str(args.data),
            "target_column": target,
            "target_classes": [str(v) for v in label_encoder.classes_],
            "rows_used": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "excluded_identifier_columns": id_like,
            "selection_metric": "f1",
            "selected_model": best_name,
            "models": results,
            "note": "Metrics are from this dataset and split only; validate before business use.",
        }
        with (REPORTS_DIR / "model_metrics.json").open("w", encoding="utf-8") as file:
            json.dump(output, file, indent=2)

        print("\nModel comparison (held-out test set)")
        for name, metric in results.items():
            print(
                f"{name}: accuracy={metric['accuracy']:.3f}, "
                f"precision={metric['precision']:.3f}, recall={metric['recall']:.3f}, "
                f"F1={metric['f1']:.3f}, ROC-AUC={metric['roc_auc']:.3f}"
            )
        print(f"Selected model by F1: {best_name}")
        print(f"Saved metrics and model artifacts in: {REPORTS_DIR}")
        print(f"Saved confusion-matrix charts in: {FIGURES_DIR}")
        return 0

    except (OSError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
