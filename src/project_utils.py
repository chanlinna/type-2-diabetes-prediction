"""Shared settings and functions for the project notebooks.

Every notebook imports what it needs from this file, so each setting and function is
defined in one place only. The notebook section where each part was introduced is
given in brackets; the reasons for each choice are explained in the notebooks and in
PROJECT_LOG.md.

Notebooks:
    01_data_preparation.ipynb             Sections 1-6
    02_eda.ipynb                          Section 7
    03_split_and_features.ipynb           Sections 8-10
    04_modelling.ipynb                    Sections 11-15
    05_interpretation_and_results.ipynb   Sections 16-18
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (confusion_matrix, f1_score, make_scorer, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# =============================================================================
# Settings and paths [Section 1]
# =============================================================================
RANDOM_STATE = 42
FIVE_YEAR_DAYS = 1826  # five years of follow-up (Section 4)
TARGET = "diabetes_5yr"

# Paths are built from the project folder, so they work from any notebook location.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "Data set Int J Obesity.xlsx"
CLEAN_DIR = DATA_DIR / "cleaned"
CLEAN_PATH = CLEAN_DIR / "nagala_cleaned.csv"               # saved in Section 6.5
EXCLUDED_PATH = CLEAN_DIR / "nagala_excluded_cleaned.csv"   # saved in Section 6.5
SPLIT_DIR = DATA_DIR / "split"                              # saved in Section 8.3
RESULTS_PATH = DATA_DIR / "results" / "modelling_results.joblib"  # saved in Section 15.5


def setup_notebook():
    """Same random seed and display settings in every notebook."""
    np.random.seed(RANDOM_STATE)
    pd.set_option("display.max_columns", None)
    sns.set_theme(style="whitegrid")


# =============================================================================
# Loading saved data
# =============================================================================
def load_cleaned():
    """Cleaned modelling data and cleaned excluded participants (saved in Section 6.5).

    The index is each participant's original row number in the raw data.
    """
    try:
        return pd.read_csv(CLEAN_PATH, index_col="row"), pd.read_csv(EXCLUDED_PATH, index_col="row")
    except (FileNotFoundError, ValueError) as error:
        raise RuntimeError("Cleaned data missing or out of date: run notebooks/01_data_preparation.ipynb first.") from error


def load_split():
    """X_train, X_test, y_train, y_test as saved in Section 8.3."""
    X_train = pd.read_csv(SPLIT_DIR / "X_train.csv", index_col=0)
    X_test = pd.read_csv(SPLIT_DIR / "X_test.csv", index_col=0)
    y_train = pd.read_csv(SPLIT_DIR / "y_train.csv", index_col=0)[TARGET]
    y_test = pd.read_csv(SPLIT_DIR / "y_test.csv", index_col=0)[TARGET]
    return X_train, X_test, y_train, y_test


def save_results(results):
    """Save the modelling results and final fitted models from notebook 04 (Section 15.5)."""
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(results, RESULTS_PATH)


def load_results():
    """Load the results saved in Section 15.5, for notebook 05."""
    try:
        return joblib.load(RESULTS_PATH)
    except FileNotFoundError as error:
        raise RuntimeError("Modelling results missing: run notebooks/04_modelling.ipynb first.") from error


# =============================================================================
# Variable groups and labels [Section 7.0]
# =============================================================================
NUMERIC_LABELS = {
    "age": "Age (years)",
    "ethanol_g_wk": "Alcohol intake (g/week)",
    "bmi": "BMI (kg/m²)",
    "waist_cm": "Waist circumference (cm)",
    "weight_kg": "Body weight (kg)",
    "alt": "ALT (IU/L)",
    "ast": "AST (IU/L)",
    "ggt": "GGT (IU/L)",
    "hdl_mgdl": "HDL cholesterol (mg/dL)",
    "tc_mgdl": "Total cholesterol (mg/dL)",
    "tg_mgdl": "Triglycerides (mg/dL)",
    "hba1c_pct": "HbA1c (%)",
    "fpg_mgdl": "Fasting plasma glucose (mg/dL)",
    "sbp": "Systolic blood pressure (mmHg)",
    "dbp": "Diastolic blood pressure (mmHg)",
}
CATEGORY_NAMES = {  # column -> {code: name}
    "sex_male": {0: "Female", 1: "Male"},
    "fatty_liver": {0: "No", 1: "Yes"},
    "exercise": {0: "No", 1: "Yes"},
    "smoking": {1: "Never", 2: "Past", 3: "Current"},
}
CATEGORY_TITLES = {"sex_male": "Sex", "fatty_liver": "Fatty liver (ultrasound)",
                   "exercise": "Regular exercise", "smoking": "Smoking status"}
OUTCOME_NAMES = {0: "No diabetes", 1: "Diabetes within 5 years"}
OUTCOME_COLORS = {0: "steelblue", 1: "darkorange"}

NUMERIC_COLS = list(NUMERIC_LABELS)
CATEGORICAL_COLS = list(CATEGORY_NAMES)

STRONG_R = 0.7  # |Spearman r| at or above this = strongly related pair (D17)


def smd_numeric(a, b):
    """Standardized mean difference for a numeric variable (group a minus group b)."""
    a, b = a.dropna(), b.dropna()
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)


def smd_binary(a, b):
    """Standardized difference between two proportions (a and b are 0/1 Series)."""
    p1, p2 = a.mean(), b.mean()
    return (p1 - p2) / np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)


def median_iqr(s):
    """Median and interquartile range as text, e.g. '42.0 [37.0–49.0]'."""
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    return f"{med:.1f} [{q1:.1f}–{q3:.1f}]"


# =============================================================================
# Preprocessing [Section 9] and final features [Section 10]
# =============================================================================
def get_column_groups(X_train):
    """Column groups for preprocessing. 'skewed' = |skewness| > 1 in the TRAINING set (Section 9.1)."""
    skew_train = X_train[NUMERIC_COLS].skew()
    skewed = skew_train[skew_train.abs() > 1].index.tolist()
    return {
        "skewed": skewed,
        "numeric": [c for c in NUMERIC_COLS if c not in skewed],
        "binary": [c for c in CATEGORICAL_COLS if c != "smoking"],
        "smoking": ["smoking"],
    }


def make_preprocessor(for_logistic_regression, column_groups, features=None):
    """Preprocessing for one model family (Section 9.2). Nothing is learned until .fit() is called.

    column_groups: output of get_column_groups(X_train).
    features: predictors to use (default: all). Columns not listed are dropped by the ColumnTransformer.
    """
    lr = for_logistic_regression
    keep = set(sum(column_groups.values(), [])) if features is None else set(features)
    pick = lambda cols: [c for c in cols if c in keep]

    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    skewed_steps = [("impute", SimpleImputer(strategy="median"))]
    if lr:
        skewed_steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
        skewed_steps.append(("scale", StandardScaler()))
        numeric_steps.append(("scale", StandardScaler()))

    binary_steps = [("impute", SimpleImputer(strategy="most_frequent"))]
    smoking_steps = binary_steps + [
        ("onehot", OneHotEncoder(drop="first" if lr else None, sparse_output=False)),
    ]

    return ColumnTransformer([
        ("skewed", Pipeline(skewed_steps), pick(column_groups["skewed"])),
        ("numeric", Pipeline(numeric_steps), pick(column_groups["numeric"])),
        ("binary", Pipeline(binary_steps), pick(column_groups["binary"])),
        ("smoking", Pipeline(smoking_steps), pick(column_groups["smoking"])),
    ], verbose_feature_names_out=False).set_output(transform="pandas")


REMOVED_FEATURES = {  # decided in Section 10.3 (D9, D24)
    "weight_kg": "Repeats BMI and waist (body size); highest VIF",
    "dbp": "Repeats systolic blood pressure (r ≈ 0.9)",
}


def final_features(X):
    """The 17 features used by all models (Section 10.5)."""
    return [c for c in X.columns if c not in REMOVED_FEATURES]


# =============================================================================
# Evaluation framework [Section 11]
# =============================================================================
N_FOLDS = 5
CV = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

PRIMARY_METRIC = "PR-AUC"
SCORING = {
    "PR-AUC": "average_precision",
    "ROC-AUC": "roc_auc",
    "Recall @0.5": make_scorer(recall_score, zero_division=0),
    "Precision @0.5": make_scorer(precision_score, zero_division=0),
    "F1 @0.5": make_scorer(f1_score, zero_division=0),
}
RECALL_TARGETS = (0.50, 0.70, 0.90)


def evaluate_cv(pipeline, name, X_train, y_train):
    """5-fold CV on the training set only. Returns one row with the mean and SD of each metric."""
    scores = cross_validate(pipeline, X_train, y_train, cv=CV, scoring=SCORING)
    row = {}
    for metric in SCORING:
        row[f"{metric} mean"] = scores[f"test_{metric}"].mean()
        row[f"{metric} SD"] = scores[f"test_{metric}"].std()
    return pd.Series(row, name=name)


def oof_probabilities(pipeline, X_train, y_train):
    """Out-of-fold probability of diabetes for every training participant."""
    return cross_val_predict(pipeline, X_train, y_train, cv=CV, method="predict_proba")[:, 1]


def _thresholds_from(y_true, proba, recall_targets=RECALL_TARGETS):
    """Default, F1-optimal and recall-target thresholds (no checks; use choose_thresholds)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]  # the last curve point has no threshold
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    chosen = {"Default (0.5)": 0.5, "F1-optimal": float(thresholds[np.argmax(f1)])}
    for target in recall_targets:
        chosen[f"Recall ≥ {target:.0%}"] = float(thresholds[recall >= target].max())
    return chosen


def choose_thresholds(y_true, oof_proba, recall_targets=RECALL_TARGETS):
    """Choose thresholds from TRAINING-set out-of-fold predictions only.

    Guard: y_true must have exactly the participants of the saved training set (Section 8.3).
    """
    training_index = pd.read_csv(SPLIT_DIR / "y_train.csv", index_col=0).index
    if not (isinstance(y_true, pd.Series) and y_true.index.equals(training_index)):
        raise ValueError("Thresholds must be chosen from y_train and its out-of-fold predictions only.")
    return _thresholds_from(y_true, oof_proba, recall_targets)


def metrics_at_threshold(y_true, proba, threshold):
    """Precision, recall, F1 and confusion-matrix counts when everyone with proba >= threshold is flagged."""
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"threshold": threshold, "flagged": tp + fp, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0)}


def threshold_table(y_true, proba, thresholds):
    """One row per threshold approach."""
    return pd.DataFrame.from_dict(
        {name: metrics_at_threshold(y_true, proba, t) for name, t in thresholds.items()}, orient="index")


# =============================================================================
# Models [Section 12]
# =============================================================================
def make_model_pipeline(model, preprocessor):
    """Preprocessing + model, with a fresh copy of the preprocessing for every pipeline."""
    return Pipeline([("prep", clone(preprocessor)), ("model", model)])


def cv_summary(results):
    """Table with one row per model and 'mean ± SD' for every metric."""
    table = pd.DataFrame(results).T
    return pd.DataFrame({m: [f"{a:.3f} ± {b:.3f}" for a, b in zip(table[f"{m} mean"], table[f"{m} SD"])]
                         for m in SCORING}, index=table.index)
