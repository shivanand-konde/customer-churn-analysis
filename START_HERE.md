# Start Here

Follow these steps in order. Commands below work in the VS Code terminal from the project root.

## 1. Set up Python

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
```

Windows Command Prompt:

```bat
.venv\\Scripts\\activate.bat
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## 2. Download the dataset

```bash
python src/download_data.py
```

Dataset source and attribution: [data/README.md](data/README.md).

## 3. Prepare and profile the data

```bash
python src/prepare_data.py
python src/analysis.py
```

The preparation step writes `data/processed/customer_churn_prepared.csv`. The profiling script reads `data/raw/customer_churn.csv` and reports basic data quality and churn distribution.

## 4. Train baseline models

```bash
python src/train_model.py --data data/processed/customer_churn_prepared.csv --target Churn
```

The script compares Logistic Regression and Random Forest on a stratified holdout split. It selects by F1 and writes metrics, confusion-matrix images, and the selected model under `reports/`. Review precision, recall, F1, and ROC-AUC together; do not rely on accuracy alone.

## 5. Run the SQL analysis

Import `data/processed/customer_churn_prepared.csv` into a PostgreSQL table named `customers`, then review [sql/churn_analysis.sql](sql/churn_analysis.sql). The SQL file is a starter and may require column-name adjustments for your import settings.

## Important

- Do not upload private, confidential, or identifiable customer information.
- The raw and processed CSV folders are ignored by Git.
- Do not add performance claims to your resume until you have run the analysis and verified the results.
