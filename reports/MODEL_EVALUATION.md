# Customer Churn Model Evaluation

## Objective

Evaluate Logistic Regression and Random Forest for binary churn prediction.

## Data and methodology

- Dataset: `data\processed\customer_churn_prepared.csv`
- Target: `Churn` (`No` = stay, `Yes` = churn)
- Rows used: 7,043
- Holdout split: 5,634 train / 1,409 test
- Stratified cross-validation: 5 folds, shuffled, random state 42
- Preparation deduplicates by `customerID`; distinct customers with identical feature values remain.
- Positive class for precision/recall/F1: `Yes`
- Class weighting: balanced
- Model selection metric: F1 on the holdout test set

## Held-out test metrics

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| logistic_regression | 0.738 | 0.504 | 0.783 | 0.614 | 0.841 |
| random_forest | 0.781 | 0.617 | 0.465 | 0.530 | 0.822 |

## Stratified cross-validation stability

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| logistic_regression | 0.746 +/- 0.006 | 0.513 +/- 0.008 | 0.801 +/- 0.017 | 0.626 +/- 0.010 | 0.845 +/- 0.015 |
| random_forest | 0.785 +/- 0.009 | 0.626 +/- 0.017 | 0.473 +/- 0.036 | 0.539 +/- 0.029 | 0.821 +/- 0.015 |

## Interpretation

- Selected model by holdout F1: `logistic_regression`
- Precision answers how many predicted churners actually churned.
- Recall answers how many actual churners the model caught.
- F1 balances precision and recall for the positive `Yes` class.
- ROC-AUC summarizes ranking ability across classification thresholds.

## Threshold analysis

- Thresholds from 0.10 to 0.90 in 0.05 steps were evaluated on the held-out test set.
- Lower thresholds generally increase recall but reduce precision.
- Higher thresholds generally increase precision but reduce recall.
- No optimal threshold is selected because the business objective and retention-contact cost are not known.
- A business decision should choose a threshold after defining the cost of missed churners and false alarms.
- Full values are in `reports/threshold_analysis.csv` and `reports/threshold_analysis.json`.

## Evidence-based business recommendations

- Prioritize month-to-month customers: 42.71% churn rate, 1,655 churned customers.
- Prioritize electronic-check customers: 45.29% churn rate, 1,071 churned customers.
- Prioritize fiber-optic customers: 41.89% churn rate, 1,297 churned customers.
- Prioritize paperless-billing customers: 33.57% churn rate, 1,400 churned customers.
- Prioritize customers in tenure group 0-11 months: 48.28% churn rate, 999 churned customers.
- Use retention offers and proactive outreach for these segments, but validate causal impact with controlled tests.

## Hypothetical business-cost analysis

The following is illustrative only and uses hypothetical assumptions:

- Retention contact cost: $10 per contacted customer.
- Value lost from an uncontacted churner: $300.
- Successful retention rate from a contacted churner: 20%.
- At these assumptions, one successfully retained churner has hypothetical value $60.
- This does not establish a real business cost or expected return.
- A real decision requires actual contact cost, customer lifetime value, retention success rate, and capacity constraints.

## Limitations

- These results are for this IBM educational sample and this exact split/CV seed.
- Cross-validation checks stability on the same dataset; it is not external validation.
- A production decision requires external validation, threshold tuning, and business-cost analysis.

## Generated artifacts

- `reports/model_metrics.json` — holdout metrics
- `reports/cross_validation_metrics.json` — CV means, standard deviations, and fold values
- `reports/cross_validation_folds.csv` — fold-level CV values
- `reports/threshold_analysis.csv` — threshold precision/recall/F1 values
- `reports/threshold_analysis.json` — threshold values in JSON
- `reports/figures/threshold_analysis.png` — threshold trade-off chart
- `reports/figures/logistic_regression_confusion_matrix.png`
- `reports/figures/random_forest_confusion_matrix.png`
- `reports/figures/roc_curves.png`
