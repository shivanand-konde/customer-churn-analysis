"""Focused tests for the customer churn portfolio workflow."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from src import prepare_data, train_model


def configure_prepare_data(monkeypatch, tmp_path: Path, csv_path: Path) -> Path:
    root = tmp_path / "project"
    output_dir = root / "data" / "processed"
    output_file = output_dir / "customer_churn_prepared.csv"
    monkeypatch.setattr(prepare_data, "ROOT", root)
    monkeypatch.setattr(prepare_data, "INPUT_FILE", csv_path)
    monkeypatch.setattr(prepare_data, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(prepare_data, "OUTPUT_FILE", output_file)
    return output_file


def write_minimal_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_exact_repeated_customer_id_is_removed(monkeypatch, tmp_path):
    csv_path = tmp_path / "raw.csv"
    write_minimal_csv(
        csv_path,
        [
            {"customerID": "C1", "feature": 10, "TotalCharges": "100", "Churn": "Yes"},
            {"customerID": "C1", "feature": 10, "TotalCharges": "100", "Churn": "Yes"},
            {"customerID": "C2", "feature": 20, "TotalCharges": "200", "Churn": "No"},
        ],
    )
    output_file = configure_prepare_data(monkeypatch, tmp_path, csv_path)

    assert prepare_data.main() == 0
    prepared = pd.read_csv(output_file)
    assert len(prepared) == 2
    assert "customerID" not in prepared.columns
    assert prepared.loc[prepared["Churn"] == "Yes", "feature"].tolist() == [10]
    assert prepared.loc[prepared["Churn"] == "No", "feature"].tolist() == [20]


def test_distinct_customers_with_identical_features_are_preserved(monkeypatch, tmp_path):
    csv_path = tmp_path / "raw.csv"
    write_minimal_csv(
        csv_path,
        [
            {"customerID": "C1", "feature": 10, "TotalCharges": "100", "Churn": "Yes"},
            {"customerID": "C2", "feature": 10, "TotalCharges": "100", "Churn": "Yes"},
            {"customerID": "C3", "feature": 20, "TotalCharges": "200", "Churn": "No"},
        ],
    )
    output_file = configure_prepare_data(monkeypatch, tmp_path, csv_path)

    assert prepare_data.main() == 0
    prepared = pd.read_csv(output_file)
    assert len(prepared) == 3
    assert prepared.loc[prepared["Churn"] == "Yes", "feature"].tolist() == [10, 10]
    assert prepared.loc[prepared["Churn"] == "No", "feature"].tolist() == [20]


def test_conflicting_duplicate_customer_id_is_rejected(monkeypatch, tmp_path):
    csv_path = tmp_path / "raw.csv"
    write_minimal_csv(
        csv_path,
        [
            {"customerID": "C1", "feature": 10, "TotalCharges": "100", "Churn": "Yes"},
            {"customerID": "C1", "feature": 20, "TotalCharges": "100", "Churn": "Yes"},
        ],
    )
    output_file = configure_prepare_data(monkeypatch, tmp_path, csv_path)

    assert prepare_data.main() == 1
    assert not output_file.exists()


def test_exact_churn_target_detection():
    columns = pd.Index(["customerID", "feature", "Churn"])
    assert train_model.find_target(columns, "Churn") == "Churn"
    assert train_model.find_target(columns, None) == "Churn"

    with pytest.raises(ValueError, match="not found"):
        train_model.find_target(columns, "churn")


def test_auto_target_detection_returns_original_column_spelling():
    columns = pd.Index(["customerID", "feature", "churn"])
    assert train_model.find_target(columns, None) == "churn"


def test_missing_values_are_handled_and_missing_churn_rows_removed(monkeypatch, tmp_path):
    csv_path = tmp_path / "raw.csv"
    write_minimal_csv(
        csv_path,
        [
            {"customerID": "C1", "feature": 10, "TotalCharges": "", "Churn": "Yes"},
            {"customerID": "C2", "feature": 20, "TotalCharges": "200", "Churn": ""},
            {"customerID": "C3", "feature": 30, "TotalCharges": "300", "Churn": "No"},
        ],
    )
    output_file = configure_prepare_data(monkeypatch, tmp_path, csv_path)

    assert prepare_data.main() == 0
    prepared = pd.read_csv(output_file)
    assert len(prepared) == 2
    assert prepared["Churn"].tolist() == ["Yes", "No"]
    assert pd.isna(prepared.loc[prepared["Churn"] == "Yes", "TotalCharges"].iloc[0])
    assert prepared["TotalCharges"].notna().sum() == 1


def test_model_evaluation_and_threshold_reports_are_unique(monkeypatch, tmp_path):
    csv_path = tmp_path / "model.csv"
    rows = []
    for index in range(40):
        target = "Yes" if index < 20 else "No"
        rows.append(
            {
                "feature_numeric": index,
                "feature_category": "A" if index % 2 == 0 else "B",
                "Churn": target,
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    reports_dir = tmp_path / "reports"
    figures_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True)
    figures_dir.mkdir(parents=True)
    monkeypatch.setattr(train_model, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(train_model, "FIGURES_DIR", figures_dir)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_model.py",
            "--data",
            str(csv_path),
            "--target",
            "Churn",
            "--test-size",
            "0.2",
            "--random-state",
            "42",
            "--cv-folds",
            "2",
        ],
    )

    assert train_model.main() == 0

    metrics = json.loads((reports_dir / "model_metrics.json").read_text(encoding="utf-8"))
    assert metrics["target_column"] == "Churn"
    assert metrics["rows_used"] == 40
    assert metrics["train_rows"] == 32
    assert metrics["test_rows"] == 8
    assert set(metrics["models"]) == {"logistic_regression", "random_forest"}
    assert metrics["selected_model"] in {"logistic_regression", "random_forest"}

    threshold_csv = pd.read_csv(reports_dir / "threshold_analysis.csv")
    threshold_json = json.loads(
        (reports_dir / "threshold_analysis.json").read_text(encoding="utf-8")
    )
    assert len(threshold_csv) == 34
    assert len(threshold_json) == 34
    assert threshold_csv["model"].unique().tolist() == [
        "logistic_regression",
        "random_forest",
    ]
    assert threshold_csv["threshold"].nunique() == 17
    assert not threshold_csv.duplicated(["model", "threshold"]).any()
    assert len({(row["model"], row["threshold"]) for row in threshold_json}) == 34

    for model in ["logistic_regression", "random_forest"]:
        default_row = threshold_csv[
            (threshold_csv["model"] == model) & (threshold_csv["threshold"] == 0.5)
        ].iloc[0]
        holdout = metrics["models"][model]
        assert default_row["precision"] == holdout["precision"]
        assert default_row["recall"] == holdout["recall"]
        assert default_row["f1"] == holdout["f1"]
