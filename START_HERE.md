# Start Here

Follow these steps in order from the project root in the VS Code terminal.

## 1. Set up Python

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\\Scripts\\Activate.ps1
```

**Windows Command Prompt**
```bat
.venv\\Scripts\\activate.bat
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## 2. Download the dataset

Download the [IBM Telco Customer Churn CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) and save it as:

`data/raw/customer_churn.csv`

Create the `data/raw` folder first if it does not exist. See [data/README.md](data/README.md) for attribution and usage notes.

## 3. Prepare and profile the data

```bash
python src/prepare_data.py
python src/analysis.py
```

The preparation step writes `data/processed/customer_churn_prepared.csv`. The profiling script reports the raw data's columns, data types, missing values, duplicates, and churn distribution.

## 4. Train baseline models

```bash
python src/train_model.py --data data/processed/customer_churn_prepared.csv --target Churn
```

The script compares Logistic Regression and Random Forest on a stratified holdout split. It selects by F1 and writes metrics and the selected model under `reports/`, plus confusion-matrix charts under `reports/figures/`. Review precision, recall, F1, and ROC-AUC together; do not rely on accuracy alone.

## 5. Run the SQL analysis

Import `data/processed/customer_churn_prepared.csv` into a PostgreSQL table named `customers`, then run [sql/telco_churn_analysis.sql](sql/telco_churn_analysis.sql). Check your import settings because some tools may change the column names or preserve/case-fold quoted identifiers.

## 6. Explore the notebook

Open `notebooks/customer_churn_eda.ipynb` in VS Code or Jupyter and run its cells from top to bottom.

## Important

- Do not upload private, confidential, or identifiable customer information.
- Raw and processed CSV files are ignored by Git.
- Do not add performance claims to your resume until you have run the analysis and verified the results.
