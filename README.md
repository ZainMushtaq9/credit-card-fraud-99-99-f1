# Credit Card Fraud Detection — Clean Split, Honest Numbers
An ML notebook, with a full 30-cell EDA,
model training and validation.
Accuracy is meaningless on this dataset — fraud is 492 of 284,807 transactions (0.17%), so predicting "genuine" for everything scores 0.9984 and catches zero fraud. This run splits 70/30 first (seed 42) and applies SMOTE to the training set only, after the split. The headline number is the fraud F1, not accuracy.
- **Dataset:** 284,807 transactions — 492 fraud (0.17%), 284,315 genuine
- **Notebook:** `credit-card-fraud-99-99-f1.ipynb` (43 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=85,443, fraud in test: 136, seed 42)
| Model | Accuracy | Fraud precision | Fraud recall | Fraud F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | **0.9996** | **0.9412** | 0.8235 | **0.8784** | 0.9583 |
| Random Forest + SMOTE (train only) | 0.9996 | 0.8561 | **0.8750** | 0.8655 | **0.9884** |
| Decision Tree | 0.9991 | 0.7032 | 0.8015 | 0.7491 | 0.9005 |
| Dummy majority class | 0.9984 | 0.0000 | 0.0000 | 0.0000 | — |
Per class (Random Forest): Genuine: precision 0.9997, recall 0.9999, F1 0.9998; Fraud: 0.9412 / 0.8235 / 0.8784. Confusion matrix (test, n=85,443): [[85,300, 7], [24, 112]]. 5-fold CV (Decision Tree, fraud F1, train set): mean **0.7330**, std 0.0110. Most important features: V17 (0.1518), V12 (0.1257), V14 (0.1109), V11 (0.0898), V10 (0.0747).
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Correlation heatmap](outputs/figures/eda11_correlation_heatmap.png)
![Fraud rate by amount](outputs/figures/eda20_fraud_rate_amount.png)
![Confusion matrix](outputs/figures/confusion_matrix_random_forest.png)
![ROC curve](outputs/figures/roc_curve.png)
![Feature importance](outputs/figures/feature_importance.png)
![Learning curve](outputs/figures/learning_curve.png)
## What's inside
- `credit-card-fraud-99-99-f1.ipynb` — clean notebook: 43 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30), Decision Tree, Random Forest and Random Forest + SMOTE (train only), validation (CV, confusion matrix, ROC, classification report, learning curve)
- `data/creditcard.csv` — 284,807 transactions (144 MB)
- `outputs/figures/` — 28 PNG charts
- `outputs/tables/` — 24 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 36-credit-card-fraud-99-99-f1
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
credit-card-fraud-99-99-f1.ipynb \
--output credit-card-fraud-99-99-f1.ipynb \
--ExecutePreprocessor.timeout=3600
```
Runs in about 1 hour 20 minutes on a shared VM and regenerates `outputs/figures/` and `outputs/tables/`.
