# Credit Card Fraud Detection: Accuracy Is Meaningless, Fraud F1 Is the Metric

Detect fraudulent credit-card transactions in 284,807 European card transactions of which only 0.17% are fraud — ranked by fraud F1, not by accuracy, which a do-nothing dummy already scores at 0.9983.

## Results

| Model | Test accuracy | Fraud precision | Fraud recall | Fraud F1 | ROC-AUC |
|---|---|---|---|---|---|
| Extra Trees | 0.9995 | 0.9722 | 0.7394 | 0.8400 | 0.9347 |
| XGBoost | 0.9995 | 0.9310 | 0.7606 | 0.8372 | 0.9783 |
| Random Forest | 0.9995 | 0.9623 | 0.7183 | 0.8226 | 0.9318 |
| Decision Tree | 0.9992 | 0.7812 | 0.7042 | 0.7407 | 0.8519 |
| Logistic Regression | 0.9733 | 0.0530 | 0.8873 | 0.1000 | 0.9654 |

- Test set: **85,118 held-out transactions** with **142 frauds**: the best model catches **105**, misses **37**, and raises **3 false alarms**.
- A majority-class dummy scores **0.9983 accuracy** with 0.0 fraud recall — the accuracy column is uninformative on this data.
- Notebook verdict: **overfitting** — Extra Trees train fraud F1 1.0 against test fraud F1 0.84 (gap 0.16). The best model has no cross-validation score (only the Decision Tree was cross-validated, 0.6768).
- Threshold check: lowering the decision threshold from 0.5 to 0.3 lifts fraud F1 to **0.8538**.
- Final live demo in the notebook: **3/3 CORRECT** on the first three held-out test transactions (all genuine).

## Data

European credit-card transactions, September 2013, in `creditcard.csv` (284,807 rows): Time, V1–V28 (PCA components), Amount, Class. Only 492 transactions (0.17%) are fraud. The file is large and is **not** shipped in the repository — place it beside the notebook before running. Missing values 0; 1,081 exact duplicate rows dropped with the Time column; 283,726 rows after cleaning.

![Fraud F1 by model, test set](figures/model-comparison.png)

![Confusion matrix, Extra Trees](figures/confusion-matrix.png)

![Random Forest top 12 feature importances](figures/feature-importance.png)

![Top 12 features by correlation with fraud](figures/correlation-top12.png)

## Files

- `36-credit-card-fraud-99-99-f1-github.ipynb` — the full analysis, 32 code cells, executed with stored outputs (0 errors).
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's plot outputs: confusion-matrix.png, correlation-top12.png, feature-importance.png, model-comparison.png.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn and XGBoost. Place `creditcard.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
