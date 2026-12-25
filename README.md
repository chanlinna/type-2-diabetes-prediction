# Early Prediction of Type 2 Diabetes Using Machine Learning

A university machine learning project that predicts whether adults in a Japanese health check-up cohort will develop type 2 diabetes within five years, using only information collected at a baseline health check-up. Three classification models (Logistic Regression, Random Forest and XGBoost) are trained and compared, with particular attention to the severe class imbalance in the data.

> **Project status:** Planning complete; implementation not started. No results are reported yet.
>
> **Dataset use approved by our lecturer for this coursework.** The NAGALA dataset was retracted from the Dryad repository on 15 November 2026 at the authors' request. We are using a copy downloaded before the retraction. The dataset is **not** included in this repository and must not be redistributed. See [Dataset](#dataset).

> **Presentation video and trained model:** [Google Drive folder](https://drive.google.com/drive/folders/16kiUEuFYWvE0RHyyQ2dGCc_NmeOfpeD9?usp=share_link)
>
> - **Presentation video** of the project
> - **Trained model** (`modelling_results.joblib`): the three fitted pipelines, their thresholds and the saved results from notebook 04. To use it without retraining, put it in `data/results/` (notebook 05 and the demo load it from there). It needs the same library versions (scikit-learn 1.10.0, XGBoost 3.4.1).

---

## Table of contents

1. [Background](#background)
2. [Objectives](#objectives)
3. [Dataset](#dataset)
4. [Defining the five-year outcome](#defining-the-five-year-outcome)
5. [Methodology](#methodology)
6. [Models](#models)
7. [Evaluation](#evaluation)
8. [Workflow](#workflow)
9. [Repository structure](#repository-structure)
10. [Getting started](#getting-started)
11. [Team and collaboration](#team-and-collaboration)
12. [Limitations](#limitations)
13. [Ethical considerations](#ethical-considerations)
14. [References](#references)

---

## Background

Type 2 diabetes develops gradually. Many people pass through a period in which risk factors such as excess body fat, fatty liver and rising blood glucose are already measurable, years before diagnosis. Identifying people at higher risk during this period could support earlier prevention.

Routine health check-ups collect exactly this kind of information. This project asks whether machine learning models trained on baseline check-up data can identify people who go on to develop diabetes within a fixed five-year window, and which baseline factors the models rely on most.

The project uses data from the NAGALA cohort, which was originally collected to study how different obesity phenotypes (general obesity, visceral fat obesity and ectopic fat obesity / fatty liver) relate to incident type 2 diabetes (Okamura et al., 2019). The original study used survival analysis; this project reframes the data as a **fixed-horizon binary classification** problem.

## Objectives

**Primary objective**

Predict whether a participant will develop type 2 diabetes (as defined in the original study) within five years of their baseline examination, using only baseline demographic, lifestyle, anthropometric and laboratory information.

**Secondary objectives**

1. Compare Logistic Regression, Random Forest and XGBoost on the same data and evaluation protocol.
2. Assess how class imbalance affects each model, and whether simple imbalance-handling methods improve the detection of positive cases.
3. Identify the baseline factors most strongly associated with five-year diabetes risk in the models, and check whether they are consistent with existing medical knowledge.

**Scope.** Findings apply only to the **study population**: adults who attended the Murakami Memorial Hospital health check-up programme in Gifu, Japan, and who meet the original study's and this project's inclusion criteria. They do not apply to the general population of Japan or to other populations, and the resulting models are **not** diagnostic tools.

## Dataset

| Item | Description |
|---|---|
| Name | NAGALA (NAfld in the Gifu Area, Longitudinal Analysis) |
| Source | Murakami Memorial Hospital health check-up programme, Gifu, Japan |
| Original publication | Okamura et al. (2019), *International Journal of Obesity* |
| Repository | Dryad, https://doi.org/10.5061/dryad.8q0p192 |
| Format | One Excel file (`Data set Int J Obesity.xlsx`) |
| Size (preliminary inspection) | 15,464 participants × 31 columns |
| Usage status | **Approved by lecturer for this coursework**; not redistributed (see below) |

**Variables.** The file contains one row per participant with:

- **Demographics:** sex, age
- **Lifestyle:** alcohol intake, smoking status, exercise habit
- **Body measurements:** weight, BMI, waist circumference, and derived obesity flags
- **Liver:** fatty liver (ultrasound), ALT, AST, GGT
- **Blood lipids:** HDL cholesterol, total cholesterol, triglycerides
- **Glucose markers:** HbA1c, fasting plasma glucose
- **Blood pressure:** systolic and diastolic
- **Follow-up information:** follow-up duration (days) and an incident diabetes indicator

**Known data issues** (identified during preliminary inspection; handled in the notebook):

- The sex column header states `1: Men, 2: Women`, but the values are coded 0/1. The category counts match the number of men and women reported in the original paper, which indicates 1 = men and 0 = women.
- Several laboratory values appear twice in different units (e.g. mg/dL and mmol/L).
- The "Obesity phenotype 1–8" column contains values that do not match its label.
- Some missing HDL values appear as zeros in the mmol/L column.
- A small number of body measurements look physically implausible and need review.

**Usage status.** The Dryad record states that the dataset was retracted at the authors' request, following the data-collecting institution's assessment that unrestricted public access should end to remain consistent with the research purpose described in the participants' consent materials. Our team downloaded the data before the retraction. Our lecturer has approved its use for this coursework, with two cautions:

- the data are likely to be imbalanced towards negative cases, so imbalance handling and imbalance-aware metrics are essential;
- conclusions must refer to the study population, not to the general population of Japan (see the scope note under [Objectives](#objectives)).

Because the dataset has been withdrawn from public access:

- the data file is **not** committed to this repository;
- the data must not be shared outside the project team;
- the data are used only for this coursework.

## Defining the five-year outcome

The original dataset records whether diabetes developed at **any** point during follow-up, and follow-up length varies between participants. A five-year prediction target therefore has to be constructed. Five years is taken as **1,826 days**.

| Group | Condition | Label |
|---|---|---|
| Positive | Developed diabetes, follow-up ≤ 1,826 days | 1 |
| Negative | No diabetes, follow-up ≥ 1,827 days | 0 |
| Negative | Developed diabetes, follow-up ≥ 1,827 days (diagnosed after year five) | 0 |
| Excluded | No diabetes, follow-up ≤ 1,826 days | — |

**Rationale**

- **Excluded participants.** People without diabetes who were followed for five years or less cannot be confirmed as diabetes-free at five years, so they are removed. Our teacher approved this exclusion.
- **Late diagnoses.** Participants diagnosed after year five had not been diagnosed at the five-year mark, so they are negative for a five-year question. Excluding them would remove some of the hardest cases and make the models look better than they are.
- **Leakage prevention.** The follow-up duration and incident diabetes columns are used **only** to build the target. They are removed before modelling, together with the participant ID.

**Assumption.** This definition assumes that, for participants who developed diabetes, follow-up duration is the time from baseline to diagnosis. That interpretation is consistent with the original study's use of hazard ratios and with later secondary analyses, but we have not found an explicit statement of it in an accessible source.

Based on preliminary inspection, this definition leaves about 8,500 eligible participants, of whom roughly 2% are positive. Exact counts are recalculated in the notebook.

## Methodology

The project follows a standard supervised learning workflow, designed to keep the test data completely separate from every modelling decision.

1. **Data understanding:** document every column, its meaning and its role (feature, target-related, identifier, redundant or unclear).
2. **Target construction:** apply the five-year rules above.
3. **Data cleaning:** rename columns, correct the sex coding, remove redundant units and derived flags, and review implausible values. Every change is recorded with a reason.
4. **Missing values:** identify explicit and hidden missing values. Imputation happens later, inside the pipeline.
5. **Exploratory data analysis:** examine class balance, feature distributions, differences between outcome groups and correlations between features. We also compare included and excluded participants to check for selection bias.
6. **Train/test split:** a stratified split, so that both sets keep the same proportion of positive cases. The test set is held back until the final evaluation.
7. **Preprocessing pipeline:** imputation, scaling (for Logistic Regression) and encoding of categorical variables are wrapped in a scikit-learn `Pipeline`, so they are learned from training data only.
8. **Feature selection:** a simple, knowledge-driven selection from baseline variables. The same feature set is used for all three models so the comparison is fair.
9. **Baseline models:** all three models are first trained **without** imbalance handling, to provide a reference point.
10. **Class imbalance handling:** class weighting first; then, if justified, decision-threshold adjustment and resampling (SMOTE), always applied inside the cross-validation pipeline.
11. **Light hyperparameter tuning:** small search spaces, evaluated with stratified cross-validation on the training set, to limit overfitting given the small number of positive cases.
12. **Final evaluation:** each final model is evaluated **once** on the held-out test set.
13. **Interpretation:** coefficients, feature importance and permutation importance are used to see which baseline factors drive the predictions.

**Principles for avoiding data leakage**

- Only baseline information is used as model input.
- The data are split before any step that learns from them, such as imputation, scaling, resampling or feature selection.
- Cross-validation and tuning use the training set only.
- Decision thresholds, if adjusted, are chosen on cross-validation data, never on the test set.
- The test set is used once, after all decisions have been fixed.

## Models

| Model | Why it is included |
|---|---|
| **Logistic Regression** | A transparent baseline. Each coefficient shows how a feature changes the odds of developing diabetes, which makes the model easy to interpret and explain. It requires scaled features and is sensitive to strongly correlated inputs. |
| **Random Forest** | An ensemble of decision trees trained on random subsets of the data and features. It can capture non-linear relationships and interactions without feature scaling, and it is fairly robust to overfitting. |
| **XGBoost** | A gradient boosting method that builds trees one after another, each correcting the errors of the previous ones. It often performs strongly on tabular data and has built-in support for weighting the minority class. |

A **dummy classifier**, which predicts using only class frequencies, is also included as a lower bound, to show whether the models perform better than chance.

## Evaluation

Because only about 2% of eligible participants are positive, a model that predicts "no diabetes" for everyone would reach very high accuracy while detecting no cases. **Accuracy is therefore not used.** Models are evaluated with:

| Metric | What it measures |
|---|---|
| **Precision** | Of the participants predicted to develop diabetes, the proportion who actually did |
| **Recall (sensitivity)** | Of the participants who developed diabetes, the proportion the model identified |
| **F1-score** | The harmonic mean of precision and recall |
| **ROC-AUC** | How well the model ranks positive cases above negative cases across all thresholds (0.5 = random) |
| **PR-AUC (average precision)** | Precision–recall performance across thresholds. It is more informative than ROC-AUC under heavy imbalance; a random model scores roughly the positive rate |
| **Confusion matrix** | Counts of true positives, false positives, true negatives and false negatives |

**Validation protocol**

- Stratified k-fold cross-validation on the training set for model comparison, imbalance handling and tuning.
- One final evaluation on the held-out test set.
- Because the test set will contain relatively few positive cases, test results will carry noticeable uncertainty. A simple bootstrap estimate of this uncertainty is planned as an optional step.

**Agreed evaluation decisions** (see the Decision Log in [PROJECT_LOG.md](PROJECT_LOG.md)):

- primary metric **PR-AUC**, with recall as the key secondary metric; precision, F1 and ROC-AUC are also reported (D7);
- **5-fold** stratified cross-validation on the training set (D27);
- decision threshold: the **F1-optimal** threshold, chosen from out-of-fold predictions on the training set; the default 0.5 and thresholds reaching 50%, 70% and 90% recall are also reported (D28, D29).

## Workflow

The work is organised into 18 sections in five notebooks, completed in order. Each major stage is reviewed by the team before the next begins. Each notebook starts from files saved by the previous one, so it can be run on its own once the earlier notebooks have been run.

| Notebook | Sections | Reads | Saves |
|---|---|---|---|
| `01_data_preparation` | 1. Setup · 2. Data loading · 3. Data understanding · 4. Five-year target · 5. Data cleaning · 6. Missing values | raw Excel file | `data/cleaned/` |
| `02_eda` | 7. Exploratory data analysis | `data/cleaned/` | – |
| `03_split_and_features` | 8. Train/test split · 9. Preprocessing pipeline · 10. Feature selection | `data/cleaned/` | `data/split/` |
| `04_modelling` | 11. Evaluation framework · 12. Baseline models · 13. Class imbalance handling · 14. Hyperparameter tuning · 15. Final test-set evaluation | `data/split/` | final models |
| `05_interpretation_and_results` | 16. Model comparison · 17. Model interpretation · 18. Results, discussion, limitations and conclusion | `data/split/`, final models | – |

**Planned experiments**

1. Dummy classifier vs the three models without imbalance handling.
2. Each model with class weighting vs without it.
3. Optional: decision-threshold adjustment and SMOTE resampling, compared with class weighting.
4. Tuned vs untuned versions of each model.
5. Optional: models with and without the direct glucose markers (HbA1c and fasting glucose), to see how much non-glycaemic baseline factors contribute on their own.

## Repository structure

```
type-2-diabetes-prediction/
├── README.md                     Project overview (this file)
├── PROJECT_LOG.md                Working conventions, task assignment, Decision Log, Change Log
├── notebooks/
│   ├── 01_data_preparation.ipynb             Sections 1–6
│   ├── 02_eda.ipynb                          Section 7
│   ├── 03_split_and_features.ipynb           Sections 8–10
│   ├── 04_modelling.ipynb                    Sections 11–15
│   └── 05_interpretation_and_results.ipynb   Sections 16–18
├── src/
│   └── project_utils.py          Shared settings and functions used by the notebooks
├── app/
│   └── demo.py                   Local Gradio demo of the main model (optional)
└── data/                         Local only, never committed (see .gitignore)
    ├── Data set Int J Obesity.xlsx   raw data
    ├── cleaned/                      saved by notebook 01
    ├── split/                        saved by notebook 03
    └── results/                      saved by notebook 04 (results and fitted models)
```

The dataset is intentionally **not** included (see [Dataset](#dataset)).

## Getting started

**Requirements**

- Python 3
- Jupyter Notebook or JupyterLab
- `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `openpyxl` (for reading the Excel file)
- Optional: `imbalanced-learn` (only if SMOTE is used)

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost openpyxl jupyter
```

**Running the notebooks**

1. Clone the repository.
2. Obtain the data file through the project team and place it at `data/Data set Int J Obesity.xlsx` (the path is set in `src/project_utils.py`). Do not commit it.
3. Run the notebooks in `notebooks/` **in order, 01 → 05**, the first time. Notebooks 01 and 03 save the files that the later notebooks read.
4. After that, a notebook can be run on its own, as long as the notebooks before it have been run since their last change.
5. Before sharing changes, use **Restart & Run All** to confirm the notebook runs from top to bottom.

A fixed random seed (`RANDOM_STATE`) is used for all splits, models and cross-validation so results can be reproduced.

**Demo app (optional)**

A small [Gradio](https://www.gradio.app/) page where you enter one baseline check-up and get the main model's predicted 5-year risk.

1. Run notebooks 01, 03 and 04 first (they create `data/split/` and `data/results/`).
2. Install Gradio and start the app:
   ```bash
   pip install gradio
   python app/demo.py
   ```
   On macOS or Linux, use `pip3` and `python3` if `pip` or `python` is not found.
3. Open http://127.0.0.1:7860 in your browser.

The app runs **on your own computer only**. Do not host it online or use a public share link: the model was trained on data that must stay within the project team. It is a class demo, **not a medical tool**, and only applies to adults like the study population.

## Team and collaboration

The project is carried out by a team of three students. Team member names and final task assignments will be added once confirmed.

The original division of work (the current assignment is in [PROJECT_LOG.md](PROJECT_LOG.md)):

| Role | Main responsibilities |
|---|---|
| In Chanaliza | Setup, data loading, data understanding, target construction, EDA, model comparison |
| Sar Sovannita | Data cleaning, missing values, train/test split, preprocessing, Logistic Regression, class imbalance handling |
| Chum Chanlinna | EDA, feature selection, evaluation framework, Random Forest and XGBoost, tuning, final evaluation |
| All | Review of critical steps; results, discussion, limitations and conclusion |

**Working conventions**

- Each notebook section has one owner and one reviewer.
- Only one person edits a notebook at a time, to avoid overwriting changes.
- Settings and functions used by more than one notebook live in `src/project_utils.py`.
- Task assignment, methodological decisions (**Decision Log**) and edits (**Change Log**) are recorded in [PROJECT_LOG.md](PROJECT_LOG.md).

## Limitations

- **Class imbalance:** the data are dominated by negative cases, probably partly because people who attend regular health check-ups tend to be health-conscious. The small number of positive cases limits model complexity and makes performance estimates, especially on the test set, less precise.
- **Target definition:** the five-year label depends on the interpretation of follow-up duration described above. Diagnosis timing is also only as precise as the check-up schedule, so labels close to the five-year mark may be imperfect.
- **Outcome definition:** the original study describes the outcome as type 2 diabetes. Its diagnostic criteria are based on blood glucose measures and self-report, which do not formally distinguish between types of diabetes.
- **Selection bias:** excluding participants with short follow-up may make the analysed sample differ from the full cohort.
- **Population:** participants come from a single Japanese health check-up centre and were free of diabetes, with fasting glucose below the original study's cut-off, at baseline. Results apply only to this study population, not to the general population of Japan.
- **Missing variables:** information such as family history, diet and medication use is not available.
- **No external validation:** models are tested only on held-out data from the same cohort.
- **Dataset availability:** the dataset has been retracted from its public repository. We use it with our lecturer's permission, but others cannot obtain it to reproduce our results.

## Ethical considerations

- The models are developed for academic purposes only and must not be used for diagnosis or clinical decisions.
- Feature importance describes associations within the models, not causal effects.
- The dataset is used with our lecturer's permission, for this coursework only, and is not redistributed.

## References

1. Okamura T, Hashimoto Y, Hamaguchi M, Obora A, Kojima T, Fukui M. Ectopic fat obesity presents the greatest risk for incident type 2 diabetes: a population-based longitudinal study. *International Journal of Obesity*. 2019;43:139–148. https://doi.org/10.1038/s41366-018-0076-3
2. Okamura T, et al. Data from: Ectopic fat obesity presents the greatest risk for incident type 2 diabetes: a population-based longitudinal study. Dryad. https://doi.org/10.5061/dryad.8q0p192 (retracted 15 November 2026).
