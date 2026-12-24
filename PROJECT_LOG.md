# Project Log

**Early Prediction of Type 2 Diabetes Using Machine Learning**: working conventions, task assignment, decisions and changes. Project background: [README](README.md).

## Notebooks

| Notebook | Sections |
|---|---|
| `notebooks/01_data_preparation.ipynb` | 1–6 |
| `notebooks/02_eda.ipynb` | 7 |
| `notebooks/03_split_and_features.ipynb` | 8–10 |
| `notebooks/04_modelling.ipynb` | 11–15 |
| `notebooks/05_interpretation_and_results.ipynb` | 16–18 |

## Working conventions

**Section status:** ⬜ Not started · 🟡 In progress · 🔍 Ready for review · ✅ Reviewed and agreed

**Placeholders:** `🔶 DECISION NEEDED` (agree, then record it in the Decision Log) · `✍️ TO FILL` (write findings from our own output) · `⚠️ LEAKAGE CHECK` (verify that no test or future information is used)

**Rules:**
1. Features = baseline information only. Never use follow-up duration, incident DM or patient ID.
2. Split train/test **before** any imputation, scaling, resampling or data-driven feature selection.
3. Use the test set **once** (Section 15).
4. Use `RANDOM_STATE` everywhere.
5. One editor per notebook at a time. Run **Restart & Run All** before handing over.
6. Shared settings and functions go in `src/project_utils.py`, not into several notebooks.

## Task assignment

| Section | Owner | Reviewer |
|---|---|---|
| 1–3 Setup, loading, data understanding | Liza | B / C |
| 4 Five-year target | Liza | **All** |
| 5–6 Cleaning, missing values | Nita | A |
| 7 EDA | Liza + Linna | B |
| 8–9 Split, preprocessing | Nita | C |
| 10 Feature selection | Linna | A |
| 11 Evaluation framework | Linna | **All** |
| 12 Baseline models | Linna (LR) · Linna (RF, XGB) | A |
| 13 Class imbalance | Linna | C |
| 14 Tuning | Nita | B |
| 15 Final test evaluation | Nita | **All** |
| 16 Model comparison | Liza | **All** |
| 17 Interpretation | Nita (LR) · Linna (trees) | A |
| 18 Results & conclusion | **All** (A coordinates) | **All** |

`🔶 DECISION NEEDED:` Confirm assignments.

## Decision Log

| # | Decision | Status | Reason / evidence | Agreed by / date |
|---|---|---|---|---|
| D1 | Use NAGALA for the five-year objective | Approved by teacher | Teacher feedback | `[date]` |
| D2 | Exclude non-diabetic participants with ≤ 1,826 days follow-up | Approved by teacher | Five-year outcome unknown | `[date]` |
| D3 | Five-year target rules (Section 4) | Proposed | See README | `🔶` |
| D4 | Diagnoses after day 1,826 labelled negative | Proposed | Assumes follow-up = time to diagnosis (not explicitly confirmed) | `🔶` |
| D5 | Sex coding: 1 = men, 0 = women | Supported | Counts match the paper's abstract | `🔶` |
| D6 | Scope: Japanese population in the dataset only | Approved by teacher | Teacher feedback | `[date]` |
| D7 | Primary metric PR-AUC; recall secondary; precision, F1, ROC-AUC also reported | Agreed (Member C) | Section 11 | 2026-12-22 |
| D8 | Imbalance strategy | **Proposed:** threshold adjustment (F1-optimal, D28) without class weights; evidence in 13.4 | Class weights did not improve PR-AUC or F1-optimal F1 for any model | `🔶` decide before Section 14 |
| D9 | Final feature list: 17 features (19 minus weight and diastolic BP) | Agreed (Member C) | Section 10.5 | 2026-12-22 |
| D10 | Dataset usage after Dryad retraction | **Awaiting teacher** | | `🔶` |
| D16 | EDA uses the full modelling data for description only; no feature removed in Section 7 | Proposed | Avoids test-set influence on feature choices (Section 10 uses training set only) | `🔶` |
| D17 | Spearman correlation, \|r\| ≥ 0.7 = strong pair | Proposed | Robust to skewed variables and outliers (7.2) | `🔶` |
| D18 | SMD for group comparisons, \|SMD\| > 0.1 = noticeable; no p-values | Proposed | One scale for all variables; avoids chance findings from many tests | `🔶` |
| D22 | Same 17 features for all three models | Proposed | Fair model comparison (Section 16) | `🔶` |
| D23 | VIF > 5 = too much overlap, checked on the training set | Proposed | Common rule of thumb; Logistic Regression coefficients | `🔶` |
| D24 | Keep both BMI and waist although waist VIF is just above 5 | Agreed (Member C) | Original study treats them as separate obesity types; their Logistic Regression coefficients are read together | 2026-12-22 |
| D25 | No outcome-based or automatic feature selection | Proposed | Only 129 training positives: risk of selecting by chance | `🔶` |
| D26 | Model without HbA1c / fasting glucose stays optional | Proposed | Only if time allows | `🔶` |
| D27 | 5-fold stratified CV, shuffled with `RANDOM_STATE`, training set only | Agreed (Member C) | ~26 positives per fold; balance of stability and training size | 2026-12-22 |
| D28 | Main threshold: F1-optimal, chosen from training out-of-fold predictions | Agreed (Member C) | Simple, no arbitrary number; test set never used | 2026-12-22 |
| D29 | Also report 0.5 and recall-target (50/70/90%) thresholds, chosen from training out-of-fold predictions; applied to the test set once in Section 15 for description only | Agreed (Member C) | Shows the trade-off between catching cases and false alarms | 2026-12-22 |
| D30 | Baseline models use default settings (`max_iter=1000` for LR, `RANDOM_STATE` for trees); no imbalance handling | Agreed (Linna) | Reference point for Sections 13–14 | 2026-12-22 |
| D31 | SMOTE not run | Proposed | Class weights do the same job without artificial cases; few positives per fold | `🔶` |
| D32 | Tuning: small grids scored by CV PR-AUC; keep the default unless the gain is at least 0.01 | Proposed | Only 129 training positives | `🔶` |
| D33 | SHAP not run | Proposed | Overall importance already covered by 17.1–17.3; extra library; few positives make individual explanations unstable | `🔶` |

## Change Log

| Date | Member | Section(s) | Summary |
|---|---|---|---|
| `[date]` | `[name]` | | |
| 2026-12-20 | Nita | 5, 6 | Data cleaning (5.1–5.5) and missing values analysis (6.1–6.4) |
| 2026-12-20 | Nita | 8 | Stratified 80/20 train/test split, saved to `data/split/` (8.1–8.3) |
| 2026-12-20 | Nita | 9 | Preprocessing pipelines for Logistic Regression and tree models (9.1–9.3) |
| 2026-12-20 | Member C | 7 | Exploratory data analysis (7.0–7.7) |
| 2026-12-22 | Member C | 9.2, 10 | Added optional `features` argument to `make_preprocessor`; feature selection (10.1–10.5) |
| 2026-12-22 | Member C | 11 | Evaluation framework (11.1–11.5) |
| 2026-12-22 | Linna | 12, 13 | Baseline models (12.1–12.5); class weights and threshold comparison (13.1–13.4) |
| 2026-12-22 | Linna | all | Split the single notebook into five notebooks + `src/project_utils.py`; Decision Log moved to PROJECT_LOG.md (no change to methods or results) |
| 2026-12-23 | Nita | 14 | Hyperparameter tuning (14.1–14.3); followed the D8 proposal (no class weights) |
| 2026-12-23 | Nita | 15 | Final test-set evaluation (15.1–15.4) |
| 2026-12-23 | Nita | 17 | Logistic Regression odds ratios (17.1) and permutation importance (17.3) |
| 2026-12-23 | Linna | 17 | Tree-model interpretation: built-in importance (17.2), permutation importance for RF and XGBoost (17.3), comparison of all three models (17.5); SHAP not run (17.4) |
| 2026-12-24 | Linna | 18 | Results summary, discussion, limitations (incl. overfitting check), conclusion and future work (18.1–18.5) |
