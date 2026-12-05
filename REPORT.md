# Credit Card Fraud Detection: Accuracy Is Meaningless, Fraud F1 Is the Metric

## 1. Title

Credit Card Fraud Detection: Accuracy Is Meaningless, Fraud F1 Is the Metric

## 2. Abstract

This project detects fraudulent credit-card transactions in a dataset of 284,807 European card transactions from September 2013, of which only 492 (0.17%) are fraud. The features are 28 anonymised principal components (V1–V28), transaction time and amount. Five models are trained — Logistic Regression, Decision Tree, Random Forest, XGBoost and Extra Trees — on a stratified 70/30 split (198,608 train / 85,118 test).

Extra Trees is best by fraud F1: **0.8400** (fraud precision 0.9722, fraud recall 0.7394, ROC-AUC 0.9347) at test accuracy 0.9995. That accuracy is meaningless — a dummy classifier that predicts "genuine" for every transaction scores 0.9983 and catches zero fraud. The honest story is the fraud table: of 142 frauds in the test set the best model catches 105, misses 37 and raises only 3 false alarms. The notebook's own verdict is **overfitting**: Extra Trees reaches fraud F1 1.0 on a training sample against 0.84 on test. A threshold check shows lowering the decision threshold from 0.5 to 0.3 lifts fraud F1 to 0.8538. The final three-sample demo scores 3/3. The data file is not shipped in the repository.

## 3. Gap

Nearly every fraud-detection write-up leads with accuracy, and on this dataset accuracy is a lie by construction. Fraud is 0.17% of the data, so a model that never detects a single fraud still scores 0.9983. The accuracy column of the results table reads 0.9995 for three different models that differ substantially in what matters — how many frauds they catch and how many false alarms they raise. Logistic Regression looks respectable at 0.9733 accuracy while its fraud precision is 0.0530: it flags almost everything and is wrong 19 times out of 20 when it says "fraud".

What was missing was an evaluation that refuses to headline accuracy: fraud precision, recall and F1 as the primary metrics, a dummy baseline that exposes the 0.9983 floor, a confusion matrix in raw counts, a train-vs-test fraud-F1 gap check, and a threshold sweep, because the operating threshold is a business decision (missed fraud vs false alarms) rather than a model property.

## 4. Innovation

The innovation is the evaluation discipline, applied consistently to all five models:

- **Fraud F1 first.** Models are ranked by fraud F1, not accuracy. The best model is Extra Trees at 0.8400; XGBoost is second at 0.8372 despite the best ROC-AUC (0.9783), and Logistic Regression is last at 0.1000 despite the best fraud recall (0.8873) — its precision of 0.0530 makes it unusable.
- **A dummy that tells the truth.** The majority-class dummy scores 0.9983 accuracy with 0.0 fraud recall. Every accuracy in the report is read against that floor.
- **Overfitting measured on the metric that matters.** The notebook computes train fraud F1 on a sample (1.0) against test fraud F1 (0.84) and prints its own verdict: overfitting, gap 0.16. The headline model is not presented as clean.
- **Threshold sweep on the best model.** Four thresholds (0.3, 0.5, 0.7, 0.9) are tested on the best model's probabilities; 0.3 gives the best fraud F1 (0.8538) by trading a little precision (0.9407) for recall (0.7817).

## 5. Methodology

1. **Load** `creditcard.csv` (284,807 rows × 31 columns): Time, V1–V28 (PCA-transformed features), Amount, Class (0 genuine, 1 fraud).
2. **Explore**: dtypes, missing values (0 in every column), exact duplicates (1,081 rows, 0.38%), descriptive statistics, class balance (genuine 284,315, fraud 492; fraud share 0.0017), Amount and V-feature means by class, fraud rate by amount band and by V10/V14 sign, and correlations with the fraud class.
3. **Clean**: drop exact duplicate rows and the `Time` column (a record identifier, not a fraud signal). Rows before cleaning 284,807, after cleaning 283,726; fraud rows after cleaning 473 (share 0.00167); missing values after cleaning 0.
4. **Split**: stratified 70/30 split, `random_state=42`: train 198,608 rows, test 85,118 rows; train target rate 0.0017, test target rate 0.0017.
5. **Train** five models, all `random_state=42`: Logistic Regression (with StandardScaler); Decision Tree (`class_weight="balanced"`); Random Forest (100 trees); XGBoost (100 trees, log-loss objective); Extra Trees (100 trees). Features are the 28 PCA components plus Amount (29 columns after dropping Time).
6. **Validate** with 3-fold stratified cross-validation of fraud F1 — run only for the Decision Tree, on a 60,000-row training subsample (folds 0.6667, 0.7368, 0.6269; mean 0.6768, std 0.0455). The best model (Extra Trees) has no cross-validation score; that gap is flagged in Section 8.
7. **Evaluate** on the 85,118 held-out test rows: accuracy, fraud precision, recall, F1 and ROC-AUC per model, classification report and confusion matrix for the best model, Random Forest feature importance (top 12), train-vs-test fraud-F1 gap for the best model, majority-class dummy baseline, fraud caught/missed counts, and a four-threshold sweep on the best model's probabilities. All metrics are saved to `results_summary.csv`.

## 6. Dataset

European credit-card transactions from September 2013 (two days). The 28 V-features are principal components, so their original meaning is anonymised; only Amount and Time are given in the clear. The file is large and is **not** shipped in the repository; the notebook loads the local file `creditcard.csv` placed beside it.

| Item | Value |
|---|---|
| File | `creditcard.csv` (284,807 rows × 31 columns) |
| Transactions | 284,807 |
| Genuine | 284,315 (99.83%) |
| Fraud | 492 (0.17%) |
| Features | V1–V28 (PCA components), Amount; Time dropped |
| Missing values | 0 |
| Exact duplicate rows (raw) | 1,081 (0.38%) |
| Rows after cleaning | 283,726 (fraud 473, share 0.00167) |
| Majority-class baseline accuracy | 0.9983 |
| Train / test rows | 198,608 / 85,118 (fraud 142 in test) |

Fraud looks different from genuine transactions on the PCA features: mean V14 is −6.836 for fraud against 0.012 for genuine; V10 −5.453 against 0.008; V3 −6.730 against 0.013; V4 4.473 against −0.010. Mean Amount is 123.87 for fraud against 88.41 for genuine. Fraud rate is highest in the smallest amount band (0–1: 0.0051) and the largest (500+: 0.0037), and lowest at 10–50 (0.0006). Strongest correlations with fraud: V17 −0.313, V14 −0.293, V12 −0.251, V10 −0.207, V16 −0.187, V3 −0.182.

![Top 12 features by correlation with fraud](figures/correlation-top12.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the decimals shown.

### Model comparison (test set, n = 85,118; fraud n = 142)

| Model | Test accuracy | Fraud precision | Fraud recall | Fraud F1 | ROC-AUC | CV fraud F1 |
|---|---|---|---|---|---|---|
| Extra Trees | 0.9995 | 0.9722 | 0.7394 | 0.8400 | 0.9347 | — |
| XGBoost | 0.9995 | 0.9310 | 0.7606 | 0.8372 | 0.9783 | — |
| Random Forest | 0.9995 | 0.9623 | 0.7183 | 0.8226 | 0.9318 | — |
| Decision Tree | 0.9992 | 0.7812 | 0.7042 | 0.7407 | 0.8519 | 0.6768 |
| Logistic Regression | 0.9733 | 0.0530 | 0.8873 | 0.1000 | 0.9654 | — |

Best model by fraud F1: **Extra Trees (0.8400)**. The accuracy column is uninformative — three models round to 0.9995 — and the dummy baseline is 0.9983. Logistic Regression has the best fraud recall (0.8873) and the worst fraud F1 (0.1000): it catches fraud by flagging far too much genuine traffic.

![Fraud F1 by model, test set](figures/model-comparison.png)

### Classification report — Extra Trees, test set (n = 85,118)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| genuine (0) | 0.9996 | 1.0000 | 0.9998 | 84,976 |
| fraud (1) | 0.9722 | 0.7394 | 0.8400 | 142 |
| **Accuracy** | | | **0.9995** | **85,118** |
| Macro avg | 0.9859 | 0.8697 | 0.9199 | 85,118 |
| Weighted avg | 0.9995 | 0.9995 | 0.9995 | 85,118 |

Confusion matrix (rows true, columns predicted): genuine correctly identified 84,973, genuine misflagged 3; fraud missed 37, fraud caught 105. In operational terms: **142 frauds in test, 105 caught, 37 missed, 3 false alarms.**

![Confusion matrix, Extra Trees](figures/confusion-matrix.png)

### Threshold check (Extra Trees probabilities, test set)

| Threshold | Fraud precision | Fraud recall | Fraud F1 |
|---|---|---|---|
| 0.3 | 0.9407 | 0.7817 | 0.8538 |
| 0.5 | 0.9725 | 0.7465 | 0.8446 |
| 0.7 | 0.9780 | 0.6268 | 0.7639 |
| 0.9 | 1.0000 | 0.3662 | 0.5361 |

Threshold 0.3 beats the default 0.5 on fraud F1 (0.8538 vs 0.8446) by catching 6 more frauds (recall 0.7817 vs 0.7465) at the cost of a few more false alarms. Threshold 0.9 is precise and useless: it catches only 36.62% of frauds.

### Feature importance (Random Forest, top 12)

| Feature | Importance |
|---|---|
| V10 | 0.1669 |
| V14 | 0.1314 |
| V4 | 0.1305 |
| V12 | 0.1076 |
| V11 | 0.0845 |
| V17 | 0.0562 |
| V3 | 0.0553 |
| V7 | 0.0485 |
| V16 | 0.0405 |
| V2 | 0.0195 |
| V9 | 0.0133 |
| V19 | 0.0126 |

V10, V14 and V4 carry the model — the same three features whose class means differ most sharply in Section 6.

![Random Forest top 12 feature importances](figures/feature-importance.png)

## 8. Validation

- **Cross-validation:** only the Decision Tree was cross-validated — 3-fold fraud F1 on a 60,000-row training subsample: folds 0.6667, 0.7368, 0.6269; mean 0.6768, std 0.0455; against a Decision Tree test fraud F1 of 0.7407. **Flag for the final sweep: the best model (Extra Trees, fraud F1 0.8400) has no cross-validation score at all**, and neither do XGBoost, Random Forest or Logistic Regression. The 0.8400 rests on a single 85,118-row test set, not on repeated folds.
- **Train/test gap:** Extra Trees train fraud F1 (sample) 1.0, test fraud F1 0.84, gap 0.16. The notebook's own verdict is **overfitting**. A training F1 of 1.0 means the trees memorised the training frauds; the 0.84 is the honest number.
- **Overfit / underfit verdict:** overfitting for the best model, by its own printed verdict. The gap is on fraud F1, the metric that matters, and it is large (0.16). Logistic Regression shows the opposite failure: it underfits the precision side, with fraud precision 0.0530.
- **Dummy baseline:** majority-class dummy test accuracy 0.9983, fraud recall 0.0. The best model's accuracy of 0.9995 is only 0.0012 above the dummy. Read fraud F1 (0.84), not accuracy.
- **Honest reading of 0.8400:** the F1 is real on this test set, but it is a single-split number from an overfitting model with no cross-validation, on 142 test frauds. With 37 frauds missed, the recall of 0.7394 is the operational weakness: more than a quarter of frauds get through.
- **Data quality:** 0 missing values; 1,081 exact duplicate rows in the raw file were dropped with the Time column; dropping Time exposes further rows identical on the remaining columns.

## 9. Final prediction demo

The last notebook cell runs the best model (Extra Trees, fraud F1 0.8400) live on the first three held-out test transactions, taken in order, with the true label next to each prediction:

| Row | Predicted | True | Verdict |
|---|---|---|---|
| 1 | 0 (genuine) | 0 (genuine) | CORRECT |
| 2 | 0 (genuine) | 0 (genuine) | CORRECT |
| 3 | 0 (genuine) | 0 (genuine) | CORRECT |

**Correct: 3 / 3.** (The first three test rows are all genuine, so this demo checks the model on ordinary traffic only — it says nothing about fraud detection. The fraud numbers in Section 7 are the evidence.)

## 10. Future plan

1. **Cross-validate the best model:** run stratified cross-validation of fraud F1 for Extra Trees and XGBoost — the current 0.8400 has no CV behind it, and that is the first gap to close.
2. **Fix the overfitting:** limit tree depth, require larger leaf samples, or prune; re-measure the train fraud F1 until the train–test gap is well under 0.16.
3. **Handle the imbalance properly:** compare class-weighted and resampled training (SMOTE or balanced subsampling) against the current plain training, judged on fraud F1 and on fraud recall at a fixed false-alarm budget.
4. **Tune the threshold as a decision:** pick the operating threshold from a cost model (cost of a missed fraud vs cost of a false alarm) rather than from F1 alone; 0.3 already beats 0.5 on F1.
5. **Use the Time column honestly:** test whether time-of-day or transaction-order features add signal without leaking the future — the current notebook drops Time outright, which is safe but may discard information.
6. **Calibrate probabilities:** the threshold sweep assumes the model's probabilities are meaningful; check calibration before deploying any threshold below 0.5.

## 11. References

- Credit-card fraud dataset — European card transactions, September 2013, 284,807 rows: Time, V1–V28 (PCA components), Amount, Class. The file is large and is **not** shipped in the repository; the notebook loads the local file `creditcard.csv`. (Data provenance; no external notebook or author is referenced here.)
- Scikit-learn — LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier, StratifiedKFold cross-validation, classification metrics.
- XGBoost — XGBClassifier (gradient-boosted trees).
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `36-credit-card-fraud-99-99-f1-github.ipynb` — 32 code cells, all executed with stored outputs (execution counts 1–32, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from `creditcard.csv`.
- **Files needed in the same folder:** `creditcard.csv` (284,807 rows, 31 columns). The notebook loads a local file only — no download step and no external data path. The data file is not shipped in the repository; place it beside the notebook before running.
- **Environment:** Python 3.12 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn and XGBoost. Random seeds are fixed (`random_state=42`) for the split, the tree, the forests, XGBoost and the cross-validation folds, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 70/30 split, `random_state=42`; train 198,608 rows, test 85,118 rows; fraud 142 in test. Exact duplicates and the `Time` column are dropped before the split.
- **Expected outputs:** Extra Trees fraud F1 0.8400 (precision 0.9722, recall 0.7394), test accuracy 0.9995, dummy accuracy 0.9983, overfitting verdict (train fraud F1 1.0 vs test 0.84); threshold 0.3 fraud F1 0.8538; final demo 3/3 CORRECT.
- **Figures:** the notebook was executed with the Matplotlib Agg backend, so its `plt.show()` calls stored no image outputs. The four figures in `figures/` were therefore plotted afterwards from the notebook's stored numeric outputs and `results_summary.csv` (fraud F1 by model from the five test scores; confusion matrix from the stored [[84973, 3], [37, 105]]; feature importances and correlations from the stored printed values). No number in any figure differs from the stored outputs.
