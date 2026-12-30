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
import numpy as np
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
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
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
    parser.add_argument("--cv-folds", type=int, default=5, help="Stratified CV folds (default: 5).")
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
    if not 2 <= args.cv_folds <= 10:
        print("Error: --cv-folds must be between 2 and 10.", file=sys.stderr)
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
        df = df.dropna(subset=[target]).copy()
        if "customerID" in df.columns:
            duplicate_ids = df["customerID"].duplicated(keep=False)
            if duplicate_ids.any():
                conflicting_ids = []
                for customer_id, group in df.loc[duplicate_ids].groupby("customerID", sort=False):
                    if group.drop(columns=["customerID"]).drop_duplicates().shape[0] > 1:
                        conflicting_ids.append(customer_id)
                if conflicting_ids:
                    raise ValueError(
                        "Duplicate customerID values have conflicting feature rows: "
                        f"{conflicting_ids[:10]}"
                    )
                df = df.drop_duplicates(subset=["customerID"], keep="first").copy()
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

        cv = StratifiedKFold(
            n_splits=args.cv_folds,
            shuffle=True,
            random_state=args.random_state,
        )
        scoring = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
        }
        cv_summary = {}
        cv_fold_rows = []
        for name, estimator in models.items():
            cv_pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(X)),
                    ("classifier", estimator),
                ]
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cv_results = cross_validate(
                    cv_pipeline,
                    X,
                    y,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=-1,
                    return_train_score=False,
                )
            summary = {}
            for metric in scoring:
                values = cv_results[f"test_{metric}"]
                summary[metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "folds": [float(value) for value in values],
                }
                for fold, value in enumerate(values, start=1):
                    cv_fold_rows.append(
                        {
                            "model": name,
                            "fold": fold,
                            "metric": metric,
                            "value": float(value),
                        }
                    )
            cv_summary[name] = summary
        pd.DataFrame(cv_fold_rows).to_csv(REPORTS_DIR / "cross_validation_folds.csv", index=False)
        with (REPORTS_DIR / "cross_validation_metrics.json").open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "cv_folds": args.cv_folds,
                    "shuffle": True,
                    "random_state": args.random_state,
                    "models": cv_summary,
                },
                file,
                indent=2,
            )

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        results = {}
        fitted = {}
        threshold_rows = []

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

            for threshold in np.arange(0.10, 0.91, 0.05):
                threshold_predictions = (probabilities >= threshold).astype(int)
                threshold_rows.append(
                    {
                        "model": name,
                        "threshold": round(float(threshold), 2),
                        "precision": float(
                            precision_score(
                                y_test,
                                threshold_predictions,
                                zero_division=0,
                            )
                        ),
                        "recall": float(
                            recall_score(
                                y_test,
                                threshold_predictions,
                                zero_division=0,
                            )
                        ),
                        "f1": float(
                            f1_score(
                                y_test,
                                threshold_predictions,
                                zero_division=0,
                            )
                        ),
                        "predicted_yes": int(threshold_predictions.sum()),
                    }
                )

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

        fig, ax = plt.subplots(figsize=(6, 5))
        for name, pipeline in fitted.items():
            probabilities = pipeline.predict_proba(X_test)[:, 1]
            false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
            ax.plot(
                false_positive_rate,
                true_positive_rate,
                label=f"{name.replace('_', ' ').title()} (AUC={results[name]['roc_auc']:.3f})",
            )
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
        ax.set_title("ROC curves — held-out test set")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=150)
        plt.close(fig)

        threshold_df = pd.DataFrame(threshold_rows)
        threshold_df.to_csv(REPORTS_DIR / "threshold_analysis.csv", index=False)
        threshold_df.to_json(
            REPORTS_DIR / "threshold_analysis.json",
            orient="records",
            indent=2,
        )

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for name, model_thresholds in threshold_df.groupby("model"):
            axes[0].plot(
                model_thresholds["threshold"],
                model_thresholds["precision"],
                marker="o",
                label=name.replace("_", " ").title(),
            )
            axes[0].plot(
                model_thresholds["threshold"],
                model_thresholds["recall"],
                linestyle="--",
                marker="o",
                label=f"{name.replace('_', ' ').title()} recall",
            )
            axes[1].plot(
                model_thresholds["threshold"],
                model_thresholds["f1"],
                marker="o",
                label=name.replace("_", " ").title(),
            )
        axes[0].set_title("Precision and recall by threshold")
        axes[0].set_xlabel("Probability threshold")
        axes[0].set_ylabel("Score")
        axes[0].legend()
        axes[1].set_title("F1 by threshold")
        axes[1].set_xlabel("Probability threshold")
        axes[1].set_ylabel("F1")
        axes[1].legend()
        fig.suptitle("Threshold analysis — held-out test set")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "threshold_analysis.png", dpi=150)
        plt.close(fig)

        feature_rows = []
        for name, pipeline in fitted.items():
            preprocessor = pipeline.named_steps["preprocessor"]
            classifier = pipeline.named_steps["classifier"]
            feature_names = preprocessor.get_feature_names_out()
            if name == "logistic_regression":
                values = classifier.coef_[0]
                importance_type = "absolute_coefficient"
                raw_values = np.abs(values)
            else:
                values = classifier.feature_importances_
                importance_type = "feature_importance"
                raw_values = values
            for feature, value, raw_value in zip(feature_names, values, raw_values):
                feature_rows.append(
                    {
                        "model": name,
                        "feature": feature,
                        "value": float(value),
                        "importance": float(raw_value),
                        "importance_type": importance_type,
                    }
                )
        pd.DataFrame(feature_rows).sort_values(
            ["model", "importance"],
            ascending=[True, False],
        ).to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

        best_name = max(results, key=lambda key: results[key]["f1"])
        joblib.dump(fitted[best_name], REPORTS_DIR / "best_churn_model.joblib")
        for name, pipeline in fitted.items():
            joblib.dump(pipeline, REPORTS_DIR / f"{name}.joblib")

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
            "cross_validation": {
                "folds": args.cv_folds,
                "shuffle": True,
                "random_state": args.random_state,
                "models": cv_summary,
            },
            "note": "Metrics are from this dataset and split only; validate before business use.",
        }
        with (REPORTS_DIR / "model_metrics.json").open("w", encoding="utf-8") as file:
            json.dump(output, file, indent=2)

        report_lines = [
            "# Customer Churn Model Evaluation",
            "",
            "## Objective",
            "",
            "Evaluate Logistic Regression and Random Forest for binary churn prediction.",
            "",
            "## Data and methodology",
            "",
            f"- Dataset: `{args.data}`",
            f"- Target: `{target}` (`No` = stay, `Yes` = churn)",
            f"- Rows used: {len(df):,}",
            f"- Holdout split: {len(X_train):,} train / {len(X_test):,} test",
            f"- Stratified cross-validation: {args.cv_folds} folds, shuffled, random state {args.random_state}",
            "- Preparation deduplicates by `customerID`; distinct customers with identical feature values remain.",
            "- Positive class for precision/recall/F1: `Yes`",
            "- Class weighting: balanced",
            "- Model selection metric: F1 on the holdout test set",
            "",
            "## Held-out test metrics",
            "",
            "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, metric in results.items():
            report_lines.append(
                f"| {name} | {metric['accuracy']:.3f} | {metric['precision']:.3f} | "
                f"{metric['recall']:.3f} | {metric['f1']:.3f} | {metric['roc_auc']:.3f} |"
            )
        report_lines.extend(
            [
                "",
                "## Stratified cross-validation stability",
                "",
                "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, summary in cv_summary.items():
            report_lines.append(
                f"| {name} | "
                f"{summary['accuracy']['mean']:.3f} +/- {summary['accuracy']['std']:.3f} | "
                f"{summary['precision']['mean']:.3f} +/- {summary['precision']['std']:.3f} | "
                f"{summary['recall']['mean']:.3f} +/- {summary['recall']['std']:.3f} | "
                f"{summary['f1']['mean']:.3f} +/- {summary['f1']['std']:.3f} | "
                f"{summary['roc_auc']['mean']:.3f} +/- {summary['roc_auc']['std']:.3f} |"
            )
        report_lines.extend(
            [
                "",
                "## Interpretation",
                "",
                f"- Selected model by holdout F1: `{best_name}`",
                "- Precision answers how many predicted churners actually churned.",
                "- Recall answers how many actual churners the model caught.",
                "- F1 balances precision and recall for the positive `Yes` class.",
                "- ROC-AUC summarizes ranking ability across classification thresholds.",
                "",
                "## Threshold analysis",
                "",
                "- Thresholds from 0.10 to 0.90 in 0.05 steps were evaluated on the held-out test set.",
                "- Lower thresholds generally increase recall but reduce precision.",
                "- Higher thresholds generally increase precision but reduce recall.",
                "- No optimal threshold is selected because the business objective and retention-contact cost are not known.",
                "- A business decision should choose a threshold after defining the cost of missed churners and false alarms.",
                "- Full values are in `reports/threshold_analysis.csv` and `reports/threshold_analysis.json`.",
                "",
                "## Evidence-based business recommendations",
                "",
                "- Prioritize month-to-month customers: 42.71% churn rate, 1,655 churned customers.",
                "- Prioritize electronic-check customers: 45.29% churn rate, 1,071 churned customers.",
                "- Prioritize fiber-optic customers: 41.89% churn rate, 1,297 churned customers.",
                "- Prioritize paperless-billing customers: 33.57% churn rate, 1,400 churned customers.",
                "- Prioritize customers in tenure group 0-11 months: 48.28% churn rate, 999 churned customers.",
                "- Use retention offers and proactive outreach for these segments, but validate causal impact with controlled tests.",
                "",
                "## Hypothetical business-cost analysis",
                "",
                "The following is illustrative only and uses hypothetical assumptions:",
                "",
                "- Retention contact cost: $10 per contacted customer.",
                "- Value lost from an uncontacted churner: $300.",
                "- Successful retention rate from a contacted churner: 20%.",
                "- At these assumptions, one successfully retained churner has hypothetical value $60.",
                "- This does not establish a real business cost or expected return.",
                "- A real decision requires actual contact cost, customer lifetime value, retention success rate, and capacity constraints.",
                "",
                "## Limitations",
                "",
                "- These results are for this IBM educational sample and this exact split/CV seed.",
                "- Cross-validation checks stability on the same dataset; it is not external validation.",
                "- A production decision requires external validation, threshold tuning, and business-cost analysis.",
                "",
                "## Generated artifacts",
                "",
                "- `reports/model_metrics.json` — holdout metrics",
                "- `reports/cross_validation_metrics.json` — CV means, standard deviations, and fold values",
                "- `reports/cross_validation_folds.csv` — fold-level CV values",
                "- `reports/threshold_analysis.csv` — threshold precision/recall/F1 values",
                "- `reports/threshold_analysis.json` — threshold values in JSON",
                "- `reports/figures/threshold_analysis.png` — threshold trade-off chart",
                "- `reports/figures/logistic_regression_confusion_matrix.png`",
                "- `reports/figures/random_forest_confusion_matrix.png`",
                "- `reports/figures/roc_curves.png`",
                "",
            ]
        )
        (REPORTS_DIR / "MODEL_EVALUATION.md").write_text(
            "\n".join(report_lines),
            encoding="utf-8",
        )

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
