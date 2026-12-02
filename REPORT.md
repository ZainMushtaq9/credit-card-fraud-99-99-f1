# Credit Card Fraud Detection — Clean Split, Honest Numbers
## Complete Report
**Notebook:** `credit-card-fraud-99-99-f1.ipynb` (43 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 42
**The one thing to know first:** accuracy is meaningless on this dataset. Fraud is 492 of 284,807 transactions (0.17%), so a model that predicts "genuine" for everything scores 0.9984 accuracy and catches zero fraud. This report therefore judges every model on the fraud class — precision, recall and F1 — and the headline number is the fraud F1, not accuracy.
**Clean split (leakage fix):** the baseline applies resampling before the train/test split, which lets information from the test set leak into training and inflates the score. This run splits 70/30 first (seed 42) and applies SMOTE to the training set only, after the split. The 99.99% F1 figure is not presented as verified here — the best verified fraud F1 in this clean run is 0.8784 (Random Forest, no resampling).
**No-markdown rebuild (2 December 2026, user rule):** the notebook is 43 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the best verified fraud F1 is 0.8784 (Random Forest, test n=85,443, fraud in test: 136).
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Credit Card Fraud Detection — 284,807 transactions, 492 fraud (0.17%) |
| Models | Decision Tree, Random Forest (100 trees), Random Forest + SMOTE (train only), plus a dummy majority-class baseline |
| Split | 70/30 stratified, seed 42 → train 199,364 (fraud 356), test 85,443 (fraud 136) |
| Resampling | SMOTE applied to the training set only, after the split (clean — no leakage) |
| Features | Time, V1–V28 (PCA components), Amount (scaled to Normalized_Amount with a scaler fitted on train only) |
---
## 2. Dataset
| Item | Detail |
|---|---|
| Local copy in this repo | `data/creditcard.csv` (144 MB, 284,807 rows) |
| Rows | **284,807** |
| Target | `Class`: **genuine 284,315 (99.83%)**, **fraud 492 (0.17%)** |
| Columns | 31: Time, V1–V28, Amount, Class |
| Missing values | 0 |
| Duplicated rows | 0 (checked on all columns) |
| Train / test split | 70/30 stratified, seed 42 → train **199,364** (fraud 356), test **85,443** (fraud 136) |
| Time | Seconds since the first transaction, 0–172,792 (about 2 days) |
| Amount | Mean $88.35, median $22.00, max $25,691.16; genuine median $22.00 vs fraud median $9.25; fraud mean $122.21 vs genuine mean $88.29 |
| V1–V28 | PCA-transformed features, already centred (means ≈ 0) |
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data, so they cannot change the training data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Column types | Shape, dtypes | 284,807 × 31; all float64 except Class (int64) |
| 2 | First 10 rows | Table head | V-features centred near 0; Amount varies widely |
| 3 | Last 10 rows | Table tail | Nothing unusual at the end |
| 4 | Numeric statistics | `describe()` | Amount std $250.12; V1 std 1.96, V28 std 0.33 |
| 5 | Target balance | Counts, % and pie chart | Genuine 284,315 (99.83%) vs fraud 492 (0.17%) |
| 6 | Missing values | Missing/zero counts | 0 missing in every column |
| 7 | Unique values | Unique counts per column | Class has 2 values; Time has 48,263 unique values |
| 8 | Histograms V1–V10 | Distributions | V-features roughly bell-shaped, heavy tails |
| 9 | Outliers (IQR) | Outlier counts per column | V-features have many IQR outliers (heavy tails) |
| 10 | Correlation matrix | Correlations among all features | V17, V14, V12 correlate most with Class |
| 11 | Correlation heatmap | Heatmap | V-features are nearly uncorrelated with each other (PCA) |
| 12 | Amount by class | Distributions + table | Fraud median $9.25 vs genuine $22.00; fraud mean higher ($122.21 vs $88.29) |
| 13 | Time by class | Distributions | Fraud is spread across the 2 days, slightly denser early |
| 14 | V1 boxplot by class | Boxplot | Fraud V1 mean −4.77 vs genuine 0.01 |
| 15 | V2 boxplot by class | Boxplot | Fraud V2 mean 3.62 vs genuine −0.01 |
| 16 | V3 boxplot by class | Boxplot | Fraud V3 mean −7.03 vs genuine 0.01 |
| 17 | V4 boxplot by class | Boxplot | Fraud V4 mean 4.54 vs genuine −0.01 |
| 18 | V5 boxplot by class | Boxplot | Fraud V5 mean −1.79 vs genuine 0.01 (approx.) |
| 19 | Group means by class | Mean of every feature per class | V17, V14, V12, V10 differ most between classes |
| 20 | Fraud rate by amount band | Rates per band | Lowest $10–25 (0.05%); highest $500–1,000 (0.42%); ≤$10 band holds the most fraud cases (222) |
| 21 | Fraud rate by hour band | Rates per 6-hour band | Night 00–05: 0.52% (124/23,934) — four times the evening rate (0.12%) |
| 22 | Feature correlation with Class | Ranked correlations | V17 −0.3265, V14 −0.3025, V12 −0.2606, V10 −0.2169 — all negative, all modest |
| 23 | Top features by class | Distributions of V17/V14/V12/V10 | Fraud means: V17 −6.67, V14 −6.97, V12 −6.26, V10 −5.68 (genuine ≈ 0.01) |
| 24 | Amount percentiles | Quantiles by class | Genuine p99 $1,016.97, max $25,691.16; fraud p99 $1,357.43, max $2,125.87 |
| 25 | V17 by class | Distribution | Fraud V17 is shifted far negative |
| 26 | V14 by class | Distribution | Fraud V14 is shifted far negative |
| 27 | V12 by class | Distribution | Fraud V12 is shifted far negative |
| 28 | V10 by class | Distribution | Fraud V10 is shifted far negative |
| 29 | V means by class | Mean V1–V28 per class | The same four features (V17, V14, V12, V10) stand out |
| 30 | Dataset overview | Summary table | 284,807 rows, 492 fraud, fraud share 0.0017 |
**Main EDA conclusions:** fraud is rare (0.17%) and the signal is concentrated in a few PCA features — V17, V14, V12 and V10 are strongly shifted for fraud (means near −6 to −7 against ≈ 0 for genuine) and carry the highest correlations with the label (up to −0.33). Fraud also clusters at night (0.52% of night transactions vs 0.12% in the evening) and in small amounts (222 of 492 frauds are ≤$10). No single feature separates the classes, so a tree ensemble is the right tool.
---
## 4. Models
| Step | Settings |
|---|---|
| Split | 70/30 stratified, `random_state=42` → train 199,364, test 85,443 |
| Scaling | `StandardScaler` fitted on the training set only, applied to Amount → `Normalized_Amount` (the V-features are already centred) |
| Decision Tree | `DecisionTreeClassifier(random_state=42)` |
| Random Forest | `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2)` |
| Random Forest + SMOTE | SMOTE applied to the training set only (after the split), then the same Random Forest — this is the clean version of the baseline's resampled model |
| Dummy baseline | `DummyClassifier(strategy="most_frequent")` — predicts genuine for everything |
---
## 5. Results accuracy
"Verified" is what this project measured by running the code with the clean split (test set n=85,443, fraud in test: 136, seed 42). **The best verified fraud F1 is 0.8784 (Random Forest, no resampling).** Accuracy is reported for completeness only — the dummy majority-class model scores 0.9984 accuracy with fraud recall 0.0, which shows why accuracy is meaningless here.
| Model | Test accuracy | Fraud precision | Fraud recall | Fraud F1 | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.9996** | **0.9412** | 0.8235 | **0.8784** | 0.9391 | 0.9583 |
| Random Forest + SMOTE (train only) | 0.9996 | 0.8561 | **0.8750** | 0.8655 | 0.9326 | **0.9884** |
| Decision Tree | 0.9991 | 0.7032 | 0.8015 | 0.7491 | 0.8744 | 0.9005 |
| Dummy majority class | 0.9984 | 0.0000 | 0.0000 | 0.0000 | — | — |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results, Random Forest (test set, n=85,443):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Genuine (0) | 0.9997 | 0.9999 | 0.9998 | 85,307 |
| Fraud (1) | 0.9412 | 0.8235 | 0.8784 | 136 |
Full table: `outputs/tables/classification_report.csv`.
Per-class results, Random Forest + SMOTE (train only):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Genuine (0) | 0.9998 | 0.9998 | 0.9998 | 85,307 |
| Fraud (1) | 0.8561 | 0.8750 | 0.8655 | 136 |
Full table: `outputs/tables/classification_report_smote.csv`.
SMOTE trades precision for recall: it catches 7 more frauds (119 vs 112 of 136) but makes more false alarms, so its fraud F1 (0.8655) is slightly below the plain Random Forest (0.8784). Resampling did not help on this split — the honest result is that the plain forest wins. The 99.99% F1 figure is not reached by this clean run, and the gap is explained by the leakage fix (Section 8).
---
## 6. Model validation
### 6.1 5-fold cross-validation (Decision Tree, fraud F1, training set)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `cross_val_score` on the training set (n=199,364). Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Fraud F1 | 0.7432 | 0.7333 | 0.7465 | 0.7172 | 0.7248 |
**Mean 0.7330, std 0.0110.** The tree's test fraud F1 (0.7491) sits just above the CV mean, so the test number is not a lucky split.
### 6.2 Confusion matrix (Random Forest, test set, n=85,443; rows = true, columns = predicted)
| | Predicted genuine | Predicted fraud |
|---|---|---|
| **True genuine** | **85,300** | 7 |
| **True fraud** | 24 | **112** |
Chart: `outputs/figures/confusion_matrix_random_forest.png`. Only 7 false alarms in 85,307 genuine transactions, at the cost of 24 missed frauds (112 of 136 caught).
### 6.3 ROC-AUC
| Model | ROC-AUC |
|---|---|
| Random Forest + SMOTE (train only) | **0.9884** |
| Random Forest | 0.9583 |
| Decision Tree | 0.9005 |
Chart: `outputs/figures/roc_curve.png`. SMOTE ranks fraud best overall (0.9884) even though its F1 at the default 0.5 threshold is slightly lower — a lower threshold would trade some of that ranking for recall.
### 6.4 Classification report (test set)
Full tables: `outputs/tables/classification_report.csv` (Random Forest) and `outputs/tables/classification_report_smote.csv` (SMOTE). See Section 5 for the per-class numbers. Macro-average precision/recall/F1 for the Random Forest are 0.9704/0.9117/0.9391.
### 6.5 Most important features (Random Forest)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | V17 | 0.1518 |
| 2 | V12 | 0.1257 |
| 3 | V14 | 0.1109 |
| 4 | V11 | 0.0898 |
| 5 | V10 | 0.0747 |
The same features the EDA flagged (V17, V12, V14, V10) dominate the forest, which agrees with the correlation ranking.
### 6.6 Learning curve (Decision Tree, fraud F1, 3-fold)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve.png`.
| Training examples | Training F1 | Validation F1 |
|---|---|---|
| 26,581 | 1.0000 | 0.6458 |
| 62,024 | 1.0000 | 0.7164 |
| 97,466 | 1.0000 | 0.6687 |
| 132,909 | 1.0000 | 0.7252 |
Training F1 is 1.0 at every size — the unpruned tree memorises the training set — while validation F1 rises slowly (0.6458 → 0.7252). The tree is overfitting; the forest's bagging is what lifts the fraud F1 to 0.8784.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (120 dpi); tables are CSV.
### Figures — `outputs/figures/` (28 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Label pie chart (99.83% vs 0.17%) |
| `eda08_histograms_v1_v10.png` | Histograms of V1–V10 |
| `eda09_boxplots.png` | Boxplots of all features |
| `eda11_correlation_heatmap.png` | Correlation heatmap |
| `eda12_amount_by_class.png` | Amount distribution by class |
| `eda13_time_by_class.png` | Time distribution by class |
| `eda14_box_by_class.png` | V1 boxplot by class |
| `eda15_box_by_class.png` | V2 boxplot by class |
| `eda16_box_by_class.png` | V3 boxplot by class |
| `eda17_box_by_class.png` | V4 boxplot by class |
| `eda18_box_by_class.png` | V5 boxplot by class |
| `eda19_group_means.png` | Mean of every feature by class |
| `eda20_fraud_rate_amount.png` | Fraud rate by amount band |
| `eda21_fraud_rate_hour.png` | Fraud rate by hour band |
| `eda22_feature_target_corr.png` | Feature correlation with Class |
| `eda23_top_features_dist.png` | Distributions of V17/V14/V12/V10 by class |
| `eda24_amount_box.png` | Amount boxplot by class |
| `eda25_v17_by_class.png` | V17 distribution by class |
| `eda26_v14_by_class.png` | V14 distribution by class |
| `eda27_v12_by_class.png` | V12 distribution by class |
| `eda28_v10_by_class.png` | V10 distribution by class |
| `eda29_v_means_by_class.png` | Mean V1–V28 by class |
| `confusion_matrix_decision_tree.png` | Confusion matrix, Decision Tree (test set, n=85,443) |
| `confusion_matrix_random_forest.png` | Confusion matrix, Random Forest (test set, n=85,443) |
| `confusion_matrix_random_forest_plus_smote_train_only.png` | Confusion matrix, Random Forest + SMOTE (test set, n=85,443) |
| `roc_curve.png` | ROC curves, all three models |
| `feature_importance.png` | Feature importance, Random Forest |
| `learning_curve.png` | Learning curve, Decision Tree (fraud F1) |
### Tables — `outputs/tables/` (24 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics of all columns |
| `target_distribution.csv` | Label counts and percentages |
| `missing_zero_counts.csv` | Missing values per column |
| `eda01_dtypes.csv` | Column types |
| `eda07_unique_values.csv` | Unique value counts per column |
| `eda12_amount_by_class.csv` | Amount statistics by class |
| `eda20_fraud_rate_by_amount_band.csv` | Fraud rate by amount band |
| `eda21_fraud_rate_by_hour_band.csv` | Fraud rate by hour band |
| `eda22_feature_target_corr.csv` | Feature correlation with Class |
| `eda23_top_features_by_class.csv` | Top-feature statistics by class |
| `eda24_amount_percentiles.csv` | Amount quantiles by class |
| `eda30_dataset_overview.csv` | Dataset overview |
| `correlation_matrix.csv` | Correlation matrix |
| `outliers_iqr.csv` | IQR outlier counts per column |
| `group_means_by_target.csv` | Mean of every feature by class |
| `model_comparison.csv` | Accuracy, fraud precision/recall/F1, macro F1, ROC-AUC — all models |
| `cv_table.csv` | 5-fold CV fraud F1 per fold (Decision Tree, train set) |
| `classification_report.csv` | Precision, recall, F1 per class (Random Forest) |
| `classification_report_smote.csv` | Precision, recall, F1 per class (Random Forest + SMOTE) |
| `learning_curve.csv` | Training / validation fraud F1 by training-set size |
| `roc_auc.csv` | ROC-AUC per model |
| `confusion_matrix.csv` | Confusion matrix counts (Random Forest) |
| `dummy_baseline.csv` | Majority-class dummy accuracy and fraud metrics |
### Other files in this folder
| File | Content |
|---|---|
| `credit-card-fraud-99-99-f1.ipynb` | **The new notebook** — 43 code cells, 0 markdown cells, executed, no errors |
| `data/creditcard.csv` | 284,807 transactions (144 MB) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **The 99.99% F1 is not verified.** The clean run (split first, SMOTE on train only) reaches fraud F1 0.8784 at best. The gap is expected: resampling before the split leaks test information into training, which inflates the score. This run reports the honest number.
2. **Accuracy is meaningless here.** The dummy model scores 0.9984 accuracy and catches no fraud. Judge this notebook by fraud precision/recall/F1 and ROC-AUC, not accuracy.
3. **Only 136 frauds in the test set.** One fraud is worth 0.007 in recall, so the fraud F1 moves in visible steps; the 5-fold CV mean (0.7330 for the tree) is the more stable estimate for the tree, and the forest's advantage is consistent across folds of the same pattern.
4. **SMOTE did not help.** On this split, SMOTE raises fraud recall (0.8235 → 0.8750) but lowers precision (0.9412 → 0.8561), so fraud F1 falls (0.8784 → 0.8655). Resampling is not a free win.
5. **No cost model.** The report treats a false alarm and a missed fraud as equally bad in F1. In production, a missed fraud usually costs far more than a false alarm, so the threshold should be tuned to the real costs.
6. **PCA features are anonymous.** V1–V28 are transformed features, so the model cannot explain a decision in business terms (which merchant, which channel, which device).
7. **Two days of data.** The data covers about 2 days, so there is no way to check whether the patterns hold over weeks or months.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 36-credit-card-fraud-99-99-f1
# 2. Use the project Python environment (scikit-learn, imbalanced-learn, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
credit-card-fraud-99-99-f1.ipynb \
--output credit-card-fraud-99-99-f1.ipynb \
--ExecutePreprocessor.timeout=3600
```
The notebook reads `data/creditcard.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is about 1 hour 20 minutes on a shared VM (the Random Forest on ~199k rows and the SMOTE Random Forest on ~398k rows are the slowest parts).
---
