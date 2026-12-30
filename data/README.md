# Dataset

This project uses the **IBM Telco Customer Churn** sample dataset for learning and portfolio analysis.

- Source repository: https://github.com/IBM/telco-customer-churn-on-icp4d
- Direct CSV: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- Target field: `Churn`
- Use: educational analysis of a fictional telecommunications company

The source data is not committed to this repository. Run `python src/download_data.py` to download it into `data/raw/customer_churn.csv`. The raw-data folder is ignored by Git.

Please review the IBM source repository's licence and terms before redistributing the dataset. This project attributes the sample to IBM and does not claim that it represents actual customers or a real telecom operator.

The preparation script removes the customer identifier, converts `TotalCharges` to numeric values, removes exact duplicate rows, and writes a separate prepared file. The raw download is left unchanged.
