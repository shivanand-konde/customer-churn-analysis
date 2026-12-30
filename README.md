# Customer Churn Analysis

A portfolio project exploring customer churn using Python, SQL, and machine learning.

## Project status

**Starter structure and baseline workflows are published.** The repository contains data preparation and profiling scripts, an exploratory-analysis notebook, SQL queries, and baseline model training. Model performance and business findings should be reported only after running the analysis on the documented dataset.

## Objectives

- Understand customer churn and identify patterns in customer behaviour.
- Clean and explore customer data with Python and Pandas.
- Answer business questions using SQL.
- Build and evaluate classification models for churn prediction.
- Communicate findings through clear visualisations and actionable recommendations.

## Technology

- Python
- Pandas, NumPy
- Matplotlib
- SQL (PostgreSQL)
- scikit-learn, joblib
- Jupyter Notebook

## Repository structure

```text
customer-churn-analysis/
├── data/
│   ├── raw/                 # Original dataset (kept out of Git)
│   ├── processed/           # Prepared dataset (kept out of Git)
│   └── README.md            # Dataset source and attribution
├── notebooks/
│   ├── customer_churn_eda.ipynb
│   └── README.md
├── sql/
│   ├── churn_analysis.sql
│   └── telco_churn_analysis.sql
├── src/
│   ├── analysis.py          # Data quality checks and churn profiling
│   ├── prepare_data.py      # Data cleaning for the IBM sample
│   └── train_model.py       # Baseline classifier training and evaluation
├── reports/
│   └── figures/             # Generated charts
├── requirements.txt
├── START_HERE.md
├── .gitignore
└── README.md
```

## Getting started

For detailed Windows and VS Code instructions, see [START_HERE.md](START_HERE.md).

1. Clone the repository:

   `git clone https://github.com/shivanand-konde/customer-churn-analysis.git`

2. Create and activate a Python virtual environment, then install packages:

   `python -m venv .venv`

   `pip install -r requirements.txt`

3. Download the [IBM Telco Customer Churn CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) and save it as `data/raw/customer_churn.csv`.

4. Prepare the data and run profiling:

   `python src/prepare_data.py`

   `python src/analysis.py`

5. Train and evaluate baseline models:

   `python src/train_model.py --data data/processed/customer_churn_prepared.csv --target Churn`

The model script compares Logistic Regression and Random Forest on a stratified holdout split. It selects a model by F1 and writes measured metrics and the selected model under `reports/`, plus confusion-matrix charts under `reports/figures/`. Review precision, recall, F1, and ROC-AUC together rather than relying on accuracy alone.

## Dataset

This project uses the IBM Telco Customer Churn sample dataset for educational analysis. See [data/README.md](data/README.md) for the source, target definition, and attribution. The raw CSV is not included in this repository.

## SQL

Import `data/processed/customer_churn_prepared.csv` into a PostgreSQL table named `customers`, then use [sql/telco_churn_analysis.sql](sql/telco_churn_analysis.sql). The general starter queries are also available in [sql/churn_analysis.sql](sql/churn_analysis.sql). Adjust identifiers if your import process changes column names.

## Notebook

Open [notebooks/customer_churn_eda.ipynb](notebooks/customer_churn_eda.ipynb) in VS Code or Jupyter and run the cells from top to bottom after preparing the dataset.

## Important data and results note

No measured model accuracy, verified business finding, or production-ready prediction capability is claimed in this starter version. Model metrics are specific to the dataset and test split and should be validated before any business use. Do not upload private, confidential, or customer-identifiable information.

## Planned next steps

- Run the notebook and complete exploratory data analysis.
- Validate and interpret the SQL results.
- Review class balance, feature leakage, and model metrics.
- Add an evidence-based business report and recommendations.

## Author

**Shivanand Konde**  
GitHub: [@shivanand-konde](https://github.com/shivanand-konde)
