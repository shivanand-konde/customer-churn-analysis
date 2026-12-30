# Dataset

This project uses the **IBM Telco Customer Churn** sample dataset for learning and portfolio analysis.

- Source repository: https://github.com/IBM/telco-customer-churn-on-icp4d
- Direct CSV: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- Target field: `Churn`
- Use: educational analysis of a fictional telecommunications company

## Download

Download the CSV from the direct link above and save it locally as:

`data/raw/customer_churn.csv`

The source data is not committed to this repository. The raw-data folder is ignored by Git.

## Attribution and use

The project attributes the sample to IBM and does not claim that it represents actual customers or a real telecom operator. Review the source repository and any applicable dataset terms before redistribution; do not assume that a code licence automatically grants rights to redistribute a separate dataset.

## Preparation

The preparation script removes the customer identifier, converts `TotalCharges` to numeric values, removes exact duplicate rows, and writes a separate prepared file to `data/processed/customer_churn_prepared.csv`. The raw download is left unchanged.
