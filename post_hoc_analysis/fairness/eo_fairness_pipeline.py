# eo_fairness_pipeline.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score
from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    demographic_parity_ratio,
    demographic_parity_difference,
    true_positive_rate,
    false_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.metrics import roc_auc_score, f1_score

# =========================
# Task-specific group order
# =========================
TASK_GROUPS = {
    "negaff": {
        "age_group": ['81–92', '78–81', '75–78'],
        "education_group":       ['Graduate+', 'College', 'Below college'],
        "sex":    ['male', 'female'],
        "race":      ['Caucasians', 'African Americans'],
    },
    "neuro": {
        "age_group": ['81–92', '78–81', '75–78'],
        "education_group":       ['Graduate+', 'College', 'Below college'],
        "sex":    ['male', 'female'],
        "race":      ['Caucasians', 'other', 'African Americans'],
    },
    "psych": {
        "age_group": ['81–92', '78–81', '75–78'],
        "education_group":       ['Graduate+', 'College', 'Below college'],
        "sex":    ['male', 'female'],
        "race":      ['Caucasians', 'African Americans'],
    },
    "socsat": {
        "age_group": ['81–92', '78–81', '75–78'],
        "education_group":       ['Graduate+', 'College', 'Below college'],
        "sex":    ['male', 'female'],
        "race":      ['Caucasians', 'African Americans'],
    },
    "lsns": {
        "age_group": ['81–92', '78–81', '75–78'],
        "education_group":       ['Graduate+', 'College', 'Below college'],
        "sex":    ['male', 'female'],
        "race":      ['Caucasians', 'other', 'African Americans'],
    },
    "cdr": {
        "age_group": ['81–92', '78–81', '75–78'],
        "education_group":       ['Graduate+', 'College', 'Below college'],
        "sex":    ['male', 'female'],
        "race":      ['Caucasians', 'other', 'African Americans'],
    },
    "moca": {
        "age_group": ['81–92', '78–81', '75–78'],
        "education_group":       ['Graduate+', 'College', 'Below college'],
        "sex":    ['male', 'female'],
        "race":      ['Caucasians', 'other', 'African Americans'],
    },
    "normcog": {
        "age_group": ['81–92', '78–81', '75–78'],
        "education_group":       ['Graduate+', 'College', 'Below college'],
        "sex":    ['male', 'female'],
        "race":      ['Caucasians', 'other', 'African Americans'],
    },
}

UNIFIED_TASK_GROUPS = {
    "age_group": ['≤78.9', '>78.9'],
    "education_group":  ['Below college', 'College', 'Graduate+'],
    "sex":    ['female', 'male'],
    "normcog": ['Control', 'MCI']
}

# Colorblind-friendly palettes (cycled as needed)
PALETTES = {
    "sex":    ['#4E79A7', '#F28E2B'],
    "race":      ['#59A14F', '#E15759', '#B07AA1'],
    "age_group": ['#76B7B2', '#EDC948', '#FF9DA7'],
    "education_group":       ['#AF7AA1', '#59A14F', '#F28E2B'],
}


# ===========
# Small utils
# ===========
def _as_series(x) -> pd.Series:
    """
    One-line summary:
        Cast input vector to a pandas Series of strings.

    Inputs:
        x : array-like | pd.Series
            Sensitive feature vector.

    Outputs:
        pd.Series
            String-typed series.

    Process:
        1) If already a Series, cast to str.
        2) Else, build a Series from the array and cast to str.
    """
    if isinstance(x, pd.Series):
        return x.astype(str)
    return pd.Series(x).astype(str)

def _to_series(x, name):
    # Unwrap common tuple shapes: (series,), (codes, uniques), (aligned_left, aligned_right), etc.
    if isinstance(x, tuple):
        # Prefer first element if it's array-like/Series
        if len(x) >= 1 and isinstance(x[0], (pd.Series, np.ndarray, list)):
            x = x[0]
        else:
            raise TypeError(f"{name}: expected Series/array; got tuple {type(x)} of len {len(x)}")
    # If a single-col DataFrame slipped in, squeeze it
    if isinstance(x, pd.DataFrame):
        if x.shape[1] == 1:
            x = x.iloc[:, 0]
        else:
            raise TypeError(f"{name}: multi-column DataFrame not supported")
    # Convert arrays/lists to Series
    if isinstance(x, (np.ndarray, list)):
        x = pd.Series(x)
    # Final guard
    if not isinstance(x, pd.Series):
        x = pd.Series(x)
    return x


def _overall_ratio_from_series(vals: pd.Series, eps: float = 1e-3) -> float:
    """
    One-line summary:
        Compute min(vals)/max(vals) with epsilon to avoid divide-by-zero.
        computes the overall demographic parity ratio across all groups, without designating a privileged one.
    Inputs:
        vals : pd.Series of floats (e.g. selection rates by group).
        eps  : float, small stabilizer (default 1e-3)

    Outputs:
        float : ratio in [0,1] or NaN if <2 valid values.
           If fewer than 2 valid group values exist → return NaN (no ratio possible).
    Process:
        1) Filter to finite values.
        2) If fewer than two, return NaN.
        3) Return (min+eps)/(max+eps). ==> Take the smallest and largest values across groups.

    Explanation:
        Output meaning
            A float in [0,1]:
            - 1.0 → all groups identical.
            - 0.8 → lowest group’s rate is 80% of the highest.
            - Closer to 0 → bigger disparity between groups.
        looks across all groups and returns how close the least-favored group is to the most-favored one, as a ratio. It’s the global “worst-case fairness score” without picking a privileged group.
    """
    v = vals.to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return np.nan
    return float((np.min(v) + eps) / (np.max(v) + eps))


def _priv_ratio_from_series(vals: pd.Series, privileged: str, eps: float = 1e-3) -> float:
    """
    One-line summary:
        Compute worst (closest-to-0) symmetric ratio vs privileged group.
        It measures how far each group’s metric is from a privileged reference group, and then returns the worst-case (smallest) fairness ratio.

        This function finds the least fair group compared to the privileged one, by computing how similar their metric values are, and returns that similarity as a fairness score.

    Inputs:
        vals       : pd.Series (index=group, values=metric per group)
        privileged : str, the group label to treat as the reference.
        eps        : float, a tiny stabilizer (1e-3) to avoid division by zero when rates are 0.

    Outputs:
        float : min_g!=p min((a_g+eps)/(a_p+eps), (a_p+eps)/(a_g+eps)) or NaN.
            If the privileged group doesn’t exist in vals or there is only one group → return NaN.

    Process:
        1) Check privileged exists and at least 2 groups present.
        2) For each g != priviliged, compute the symmetric ratio.
            - rg = min((a_g+eps)/(a_p+eps), (a_p+eps)/(a_g+eps))
            - r_g = 1 if rates match perfectly.
            - r_g < 1 if they differ (closer to 0 = worse parity).
            - Both under- and over-representation relative to the privileged group are penalized equally.
        3) Return the minimum across groups (worst parity).
            - best = min(best, r_g)

        OUTPUT:
            A single float in [0, 1]
            - 1.0 → all groups identical to privileged.
            - 0.8 → worst group is at 80% of parity with privileged.
            - Closer to 0 → larger disparity.
    """
    if privileged not in vals.index or vals.size < 2:
        return np.nan
    a_p = vals.loc[privileged] # Extract privileged group value
    best = np.inf
    for g, a_g in vals.items():
        if g == privileged or not (np.isfinite(a_g) and np.isfinite(a_p)):
            continue
        r = min((a_g + eps) / (a_p + eps), (a_p + eps) / (a_g + eps))
        best = min(best, r)
    return float(best if np.isfinite(best) else np.nan)


def _mean_std_ci95(x: Iterable[float]) -> Tuple[float, float, float, float, int]:
    """
    One-line summary:
        Compute mean, std, 95% CI, and count over finite values.

    Inputs:
        x : iterable of numbers

    Outputs:
        (mean, std, ci_low, ci_high, n) : tuple of floats and int

    Process:
        1) Keep finite values.
        2) Compute mean and unbiased std.
        3) CI via normal approx: mean ± 1.96 * std/sqrt(n).
    """
    arr = np.array([v for v in x if np.isfinite(v)], dtype=float)
    n = len(arr)
    if n == 0:
        return (np.nan, np.nan, np.nan, np.nan, 0)
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = s / np.sqrt(n) if n > 0 else np.nan
    lo, hi = (m - 1.96 * se, m + 1.96 * se) if np.isfinite(se) else (np.nan, np.nan)
    return (m, s, lo, hi, n)


# ==========================
# Fairlearn metric functions
# ==========================
def dpr_overall_fairlearn(
    y_true, y_pred, sensitive) -> Tuple[float, float, pd.Series]:
    """
    One-line summary:
        Compute overall DPR & DPD and return group selection rates.

    Inputs:
        y_true    : array-like of ints {0,1}
        y_pred    : array-like of ints {0,1}
        sensitive : array-like or Series (group labels) for each sample

    Outputs:
        (dpr_overall, dp_difference, sel_by_group) :
            dpr_overall : float in [0,1], Fairlearn DPR (min/max ratio).
            dp_difference : float, Fairlearn DPD (max - min selection rate).
            sel_by_group : pd.Series, selection rate per group.

    Process:
        1) Cast sensitive to string Series.
        2) Use MetricFrame(selection_rate) to get group selection rates.
            Calculates for a sensitive group the selection rate: proportion of samples in that group predicted as positive.
            EX: "Male": 0.42, --> 42% of male patients were predicted positive
                "Female": 0.57 --> 57% of female patients predicted positive
        3) Use Fairlearn demographic_parity_ratio & difference.
            DRP = min group selection rate/max group selection rate
                → Measures relative fairness (closer to 1 = fairer).
            DPD = max selection rate−min selection rate
                → Measures absolute unfairness (closer to 0 = fairer).
        4) If DPR/DPD not finite, compute manual fallbacks.
    """
    s = _as_series(sensitive)
    mf = MetricFrame(metrics=selection_rate, y_true=y_true, y_pred=y_pred, sensitive_features=s)
    sel_by_group: pd.Series = mf.by_group
    dpr = demographic_parity_ratio(y_true, y_pred, sensitive_features=s)
    dpd = demographic_parity_difference(y_true, y_pred, sensitive_features=s)
    if not np.isfinite(dpr):
        dpr = _overall_ratio_from_series(sel_by_group)
    if not np.isfinite(dpd):
        dpd = np.nan if sel_by_group.size < 2 else float(np.max(sel_by_group) - np.min(sel_by_group))
    return float(dpr), float(dpd), sel_by_group


def dpr_vs_privileged_fairlearn(
    y_true, y_pred, sensitive, privileged: str, eps: float = 1e-3) -> Tuple[float, pd.Series]:
    """
    One-line summary:
        Compute DPR relative to a specified “privileged” group and returns the group selection rates.

    Inputs:
        y_true     : array-like of ints {0,1}
        y_pred     : array-like of ints {0,1}
        sensitive  : array-like or Series (group labels)
        privileged : str, name of privileged group in sensitive
        eps        : float, stabilizer for ratios

    Outputs:
        (dpr_vs_priv, sel_by_group) :
            dpr_vs_priv : float in [0,1], worst symmetric ratio vs privileged.
            sel_by_group: pd.Series group selection rates.

    Process:
        1) Compute group selection rates via MetricFrame.
            - compute, for each group in sensitive, the proportion predicted positive (y_pred==1).
            - Returns this as sel_by_group (a pd.Series like {'Male':0.42,'Female':0.57,...})
        2) Build worst symmetric ratio vs privileged with epsilon.
            - It then takes the worst (minimum) rg across all non-privileged groups → dpr_vs_priv.
            * It penalizes both under- and **over-**selection relative to the privileged group (treats them equally).
    """
    s = _as_series(sensitive)
    mf = MetricFrame(metrics=selection_rate, y_true=y_true, y_pred=y_pred, sensitive_features=s)
    sel_by_group: pd.Series = mf.by_group
    dpr_priv = _priv_ratio_from_series(sel_by_group, privileged, eps)
    return float(dpr_priv), sel_by_group


def eor_overall_fairlearn(
    y_true, y_pred, sensitive, eps: float = 1e-3) -> Tuple[float, pd.Series, pd.Series]:
    """
    One-line summary:
        Compute overall EOR (min of TPR- and FPR-ratios) and return group TPR/FPR.

    Inputs:
        y_true    : array-like of ints {0,1}
        y_pred    : array-like of ints {0,1}
        sensitive : array-like or Series (group labels)
        eps       : float, stabilizer

    Outputs:
        (eor_overall, tpr_by_group, fpr_by_group) :
            eor_overall : float in [0,1], min(overall TPR ratio, overall FPR ratio)
            tpr_by_group: pd.Series
            fpr_by_group: pd.Series

    Process:
        1) Use MetricFrame to compute TPR and FPR per group.
            Process
            -------
            1. Builds a DataFrame with true labels, predictions, and sensitive group.
            2. Loops over each subgroup defined by s.
            3. For each subgroup:
                3.1 Splits samples into positives (y==1) and negatives (y==0).
                3.2 TPR (True Positive Rate) = average of predictions for the positive samples whose y = 1.
                3.3 FPR (False Positive Rate) = average of predictions for the negative samples whose y = 1.
                3.4 Stores (tpr, fpr) in the dictionary keyed by group name.
                    EX: "Male":   (0.75, 0.30),   # TPR=75%, FPR=30%
                        "Female": (0.60, 0.20)
        2) Overall ratio = (min+eps)/(max+eps) for each metric separately.
        3) EOR = min(ratio_TPR, ratio_FPR).



    """
    s = _as_series(sensitive)
    mf = MetricFrame(
        metrics={"tpr": true_positive_rate, "fpr": false_positive_rate},
        y_true=y_true, y_pred=y_pred, sensitive_features=s
    )
    tpr_by_group: pd.Series = mf.by_group["tpr"]
    fpr_by_group: pd.Series = mf.by_group["fpr"]
    r_tpr = _overall_ratio_from_series(tpr_by_group, eps)
    r_fpr = _overall_ratio_from_series(fpr_by_group, eps)
    eor = np.nanmin([r_tpr, r_fpr])
    return float(eor), tpr_by_group, fpr_by_group


def eor_vs_privileged_fairlearn(
    y_true, y_pred, sensitive, privileged: str, eps: float = 1e-3) -> Tuple[float, pd.Series, pd.Series]:
    """
    One-line summary:
        Compute EOR vs privileged (min of TPR- and FPR-ratios vs priv) and return TPR/FPR.

    Inputs:
        y_true     : array-like of ints {0,1}
        y_pred     : array-like of ints {0,1}
        sensitive  : array-like or Series (group labels)
        privileged : str
        eps        : float

    Outputs:
        (eor_vs_priv, tpr_by_group, fpr_by_group) :
            eor_vs_priv : float in [0,1], min(ratio_vs_priv(TPR), ratio_vs_priv(FPR))
            tpr_by_group: pd.Series
            fpr_by_group: pd.Series

    Process:
        1) MetricFrame → TPR, FPR per group.
        2) Ratio vs privileged for each metric via worst symmetric ratio.
        3) EOR = min(ratio_TPR_vs_priv, ratio_FPR_vs_priv).
    """
    s = _as_series(sensitive)
    mf = MetricFrame(
        metrics={"tpr": true_positive_rate, "fpr": false_positive_rate},
        y_true=y_true, y_pred=y_pred, sensitive_features=s
    )
    tpr_by_group: pd.Series = mf.by_group["tpr"]
    fpr_by_group: pd.Series = mf.by_group["fpr"]
    r_tpr = _priv_ratio_from_series(tpr_by_group, privileged, eps)
    r_fpr = _priv_ratio_from_series(fpr_by_group, privileged, eps)
    eor = np.nanmin([r_tpr, r_fpr])
    return float(eor), tpr_by_group, fpr_by_group


# =====================
# Model & score loaders
# =====================
def _pos_label_from_clf(clf, score_pos_col: int = 1):
    """Return the class label (string) the model’s prob column refers to (classes_[score_pos_col])."""
    if clf is not None and hasattr(clf, "classes_"):
        classes = list(clf.classes_)
        if 0 <= score_pos_col < len(classes):
            return classes[score_pos_col]
    return None

def _encode_y_to_binary(y_like, positive_label: str):
    """Map labels to 0/1: y==positive_label → 1, else 0."""
    y = pd.Series(y_like).astype(str)
    return (y == str(positive_label)).astype(int).to_numpy()

def _maybe_flip_prob_to_match_label(p: np.ndarray, clf, ref_pos_label: str, score_pos_col: int = 1) -> np.ndarray:
    """If clf’s prob column targets a different label than ref_pos_label, flip p -> 1 - p."""
    cur = _pos_label_from_clf(clf, score_pos_col)
    if cur is None or cur == ref_pos_label:
        return p
    return 1.0 - p

def _load_modality_fold(
    predictions_root: Path,
    task: str,
    model: str,
    modality: str,
    iteration: int,
    fold: int):
    """
    Load a trained model and associated datasets for a specific iteration and fold.

    Args:
        predictions_root (Path):
            The root directory containing all saved models and datasets.
        
        task (str):
        
        model (str):

        modality (str):
            The modality name (e.g., "audio", "vision") whose model/data to load.
        
        iteration (int):
            The iteration number of cross-validation (zero-padded to 3 digits in folder name).
        
        fold (int):
            The number of the fold directory (e.g., 0, 1).

    Process:
        1. Build the path to the fold's directory:
           root / modality / "iteration_XXX" / fold_name
        2. Load the trained model from `model.pkl` using `joblib.load`.
        3. Load the train, validation, and test feature arrays (NumPy .npy files).
        4. Load the validation and test label arrays (NumPy .npy files).
        5. Return all loaded objects.

    Returns:
        tuple:
            (model, X_train, X_val, X_test, y_val, y_test)
    """
    base = predictions_root / task / model / modality / f"iteration_{iteration:03d}" / f"fold_{fold}"
    if not (base / "y_test.npy").exists():
        raise FileNotFoundError(f"Missing y_test.npy in {base}")

    model = joblib.load(base / "model.pkl")
    y_test = np.load(base / "y_test.npy", allow_pickle=True)
    yt_pred = np.load(base / "y_pred.npy", allow_pickle=True) 
    yt_score = np.load(base / "y_score.npy", allow_pickle=True) 
    X_test = np.load(base / "X_test.npy", allow_pickle=True)
    X_val   = np.load(base / "X_val.npy", allow_pickle=True)
    y_val   = np.load(base / "y_val.npy", allow_pickle=True)

    ref_pos_label = _pos_label_from_clf(model, score_pos_col=1)
    if ref_pos_label is None:
        # fallback: if you prefer a hard-coded mapping per task, set it here, e.g.:
        # ref_pos_label = "Other"
        raise ValueError("Cannot determine positive class from model; please provide a positive label.")
       
    y_val = _encode_y_to_binary(y_val, positive_label=ref_pos_label)
    y_test = _encode_y_to_binary(y_test, positive_label=ref_pos_label)
    return model, X_val, X_test, y_val, y_test, yt_pred, yt_score


# ================
# Fusion utilities
# ================
def _majority_vote_from_scores(scores_mat: np.ndarray) -> np.ndarray:
    """
    One-line summary:
        Majority vote via fraction of positive votes (ties → 0 via epsilon nudge).

    Inputs:
        scores_mat : np.ndarray (M, N), per-modality positive probabilities for N samples from M modalities.
        Each row corresponds to one modality's scores over the N samples.

    Outputs:
        y_pred_mv : np.ndarray (N,), ints {0,1}
        Hard majority-vote predictions in {0, 1}.
        Computed by thresholding each modality at 0.5 to form votes,
        taking the fraction voting 1, and breaking exact 50/50 ties toward 0.

    Notes
    -----
    - Convert scores to hard votes with threshold 0.5, then compute
      frac = (# of 1 votes) / M.
    - For exact ties (frac == 0.5), set frac to the largest float < 0.5 so that
      (frac >= 0.5) yields 0 (tie → 0), matching majority-vote tie-breaking.
    """
    votes = (scores_mat >= 0.5).astype(int) # (M,N)
    M = votes.shape[0]
    votes_sum = votes.sum(axis=0) # (N,)
    frac = votes_sum / float(M)                        # fraction voting 1

    frac_for_pred = frac.copy()
    # Nudge exact 50/50 ties just below 0.5 so thresholding gives 0
    tie = (votes_sum * 2 == M)
    if np.any(tie):
        frac_for_pred[tie] = np.nextafter(0.5, 0.0)
    y_pred_mv = (frac_for_pred >= 0.5).astype(int)

    return y_pred_mv, frac


def _ensure_2d(x):
    return x if x.ndim == 2 else np.atleast_2d(x)

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def _has_predict_proba(model):
    return hasattr(model, "predict_proba")

def _prob_fn(model) -> Callable[[np.ndarray], np.ndarray]:
    """
    Return a function f(X) that outputs P(y=1 | X) for a fitted **binary** classifier.

    Args:
        model: A fitted estimator. Preferably exposes `predict_proba(X) -> (n,2)` or
            `decision_function(X) -> (n,)`. Otherwise must support `predict(X)`.

    Returns:
        Callable[[np.ndarray], np.ndarray]: A function mapping a 2D feature matrix X
        to a 1D float array of probabilities for the positive class.

    Behavior:
        - If the model has `predict_proba`, returns `predict_proba(X)[:, 1]`.
        - Else if it has `decision_function`, returns `sigmoid(decision_function(X))`.
        (Note: this is **uncalibrated** for SVMs with `probability=False`; use
        `probability=True` or `CalibratedClassifierCV` if you need calibrated probs.)
        - Else falls back to `(predict(X) > 0.5).astype(float)` which assumes numeric
        labels with 1 = positive class.

    Assumptions/Caveats:
        - Designed for **binary** problems with positive class at index 1. If your
        labels are not {0,1}, encode them or pass `pos_label` at metric time.
        - The fallback will fail for non-numeric labels; ensure labels are encoded.

    """
    if _has_predict_proba(model):
        # would work with: LogisticRegression, RandomForestClassifier, svm.SVC, GradientBoostingClassifier
        return lambda X: model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        return lambda X: _sigmoid(_ensure_2d(model.decision_function(X)).ravel())
    else:
        return lambda X: (model.predict(X) > 0.5).astype(float)


# ============================
# EO postprocessing estimator
# ============================

def _has_degenerate_groups(y: np.ndarray, s: pd.Series):
    """
    checks whether any sensitive groups are “degenerate” (i.e., have only one class present in the labels).
    Inputs:
        y: NumPy array of true binary labels (0/1).
        s: Pandas Series of sensitive group labels (e.g. gender, race).
    Returns:
        (len(bad) > 0, bad, tab.sort_index())

            len(bad) > 0: Boolean flag if any degenerate group exists.
            bad: List of group names that are degenerate.
            tab.sort_index(): The full cross-tab sorted by group label.
    """
    s = s.astype(str)
    tab = pd.crosstab(s, pd.Series(y, dtype=int), dropna=False)
    """
    → Creates a contingency table showing how many 0s and 1s each group has.
        Example:

                0   1
        Male   50  10
        Female  0  40
    ==> will be considered degenerate coz all females are 1
    """
    if 0 not in tab.columns: tab[0] = 0 # If no samples of class 0 or 1 exist anywhere, add that column with zeros.
    if 1 not in tab.columns: tab[1] = 0 
    bad = tab[(tab[0] == 0) | (tab[1] == 0)].index.tolist() # Marks groups where all samples are only class 0 or only class 1.
    return (len(bad) > 0, bad, tab.sort_index())

from sklearn.base import BaseEstimator, ClassifierMixin

class IdentityProbEstimator:
    """
    One-line summary:
        Adapter that treats inputs as probabilities for Fairlearn ThresholdOptimizer.

    Inputs:
        (during fit/predict_proba) X : array-like of shape (N, 1) or (N,)

    Outputs:
        predict_proba(X) : np.ndarray (N,2) with columns [P(0), P(1)]

    Process:
        1) Fit: no-op (identity).
        2) Predict_proba: clamp X to [0,1] and return [1-p, p].
    
    Treats the input X as P(y=1). Provides predict_proba so Fairlearn can
    optimize thresholds. Stateless and sklearn-compatible (clone-able).
    """
    def __init__(self):
        # no hyperparams; kept for sklearn compatibility
        pass

    def fit(self, X, y=None):
        # nothing to learn; required by sklearn API
        return self

    def predict_proba(self, X):
        # X can be shape (N,) or (N,1); values are probabilities for class 1
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2 or X.shape[1] < 1:
            raise ValueError(f"Expected 1 or 2-D array with >=1 column, got {X.shape}")
        pos = np.clip(X[:, 0].astype(float), 0.0, 1.0)
        return np.column_stack([1.0 - pos, pos])

    def predict(self, X):
        # not used by ThresholdOptimizer (we use predict_proba), but handy
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    # BaseEstimator already provides get_params/set_params.
    # Including explicit versions is optional but harmless:
    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self



# ===============
# Plotting helpers
# ===============
def _bar_prepost(ax, groups: List[str], vals_pre: np.ndarray, vals_post: np.ndarray,
                 colors: List[str], title: str, ylabel: str) -> None:
    """
    One-line summary:
        Side-by-side bar plot for pre vs post values per group.

    Inputs:
        ax        : matplotlib axis
        groups    : ordered group names
        vals_pre  : array-like values for "Pre"
        vals_post : array-like values for "Post (EO)"
        colors    : list of hex colors (cycled if needed)
        title     : plot title
        ylabel    : y-axis label

    Outputs:
        None (draws on ax)

    Process:
        1) Create paired bars with slight offset.
        2) Style grid, legend, labels.
    """
    x = np.arange(len(groups))
    w = 0.38
    ax.bar(x - w/2, vals_pre, width=w, color=colors[0], alpha=0.85, label="Pre")
    ax.bar(x + w/2, vals_post, width=w, color=colors[1], alpha=0.55, label="Post (EO)")
    ax.set_xticks(x); ax.set_xticklabels(groups, rotation=20, ha="right")
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(frameon=False)


def _box_prepost(ax, data_pre: np.ndarray, data_post: np.ndarray,
                 title: str, ylabel: str,
                 colors:str) -> None:
    """
    One-line summary:
        Boxplot for distributions of pre vs post metrics.

    Inputs:
        ax         : matplotlib axis
        data_pre   : array-like
        data_post  : array-like
        title      : str
        ylabel     : str
        colors: [color_pre  : hex color for "Pre"
        color_post] : hex color for "Post (EO)"

    Outputs:
        None (draws on ax)

    Process:
        1) Draw two boxplots (Pre/Post), colored differently.
        2) Add grid, titles, y-label.
    """
    bp = ax.boxplot([data_pre, data_post], labels=["Pre", "Post (EO)"],
                    patch_artist=True)
    bp["boxes"][0].set_facecolor(colors[0]);  bp["boxes"][0].set_alpha(0.7)
    bp["boxes"][1].set_facecolor(colors[1]); bp["boxes"][1].set_alpha(0.7)
    ax.set_title(title); ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)


# ============================
# Main: EO + metrics + plots
# ============================
def run_equalized_odds_with_plots(
    predictions_root: str,
    csv_root: str,
    task: str,
    model: str,
    modalities: List[str],
    fusion: str = "avg_score",     # "none" | "avg_score" | "majority_vote" | "select_vote"
    n_iterations: int = 100,
    n_folds: int = 5,
    # CSV columns
    label_col: Optional[str] = None,
    gender_col: str = "sex",
    race_col: str = "race",
    age_group_col: str = "age_group",
    education_group_col: str = "education_group",
    normcog_col: Optional[str] = "normcog",
    # Privileged strings (default aligns to your description; change as needed)
    privileged: Optional[Dict[str, str]] = None,
    # Scoring knobs
    avg_score_threshold: float = 0.5,
    select_vote_auc_fold: int = -1,
    select_vote_auc_cut: float = 0.5,
    # Output & style
    out_dir: str = "./eo_plots_outputs",
    random_state: int = 42,
    fig_dpi: int = 160,
    debug=False
) -> Dict[str, pd.DataFrame]:
    """
    One-line summary:
        Apply Equalized Odds post-processing without retraining, compute DPR/EOR (pre/post), and save colorful plots & CSVs.

    Inputs:
        predictions_root     : str path to saved per-fold outputs (y_test, y_pred/y_score, models)
        csv_root             : str path to saved splits (train/val/test.csv with demographics)
        task, model          : identifiers (match your folder structure)
        modalities           : list of modalities to use (single → no fusion if fusion="none")
        fusion               : "none" | "avg_score" | "majority_vote" | "select_vote"
        n_iterations, n_folds: ints (e.g., 100, 5)
        label_col            : name of label column; defaults to task if None
        gender_col, race_col, age_group_col, education_group_col : demographics column names
        privileged           : dict of privileged group strings per attribute
        score_file, score_pos_col : score file name and positive-column index
        avg_score_threshold  : threshold to binarize AVG scores (pre-mitigation reporting)
        select_vote_auc_fold : fold index (per iteration) to evaluate AUC for select-vote
        select_vote_auc_cut  : keep modalities with AUC > cut (fallback to all if none)
        out_dir              : output directory for CSVs/PNGs
        random_state         : RNG seed for ThresholdOptimizer grid search
        fig_dpi              : plot DPI

    Outputs:
        dict with:
          - "fold_metrics" : DataFrame of DPR/EOR pre/post for each (iter,fold,attr)
          - "group_rates"  : DataFrame of per-group SR/TPR/FPR pre/post
          - "summary"      : DataFrame of universal means ± 95% CI across all folds×iters

    Process:
        1) For each iteration:
           a) (If select_vote) choose modalities whose AUC on a designated fold exceeds cut.
        2) For each fold:
           a) Load validation/test CSVs for demographics + labels.
           b) Load per-modality test scores; compute validation scores via saved model.
           c) Fuse scores per your fusion choice (mean prob or single modality).
           d) Produce pre-mitigation hard predictions (for reporting).
           e) For each sensitive attribute (gender, race, age_group, education_group):
              i)  Fit Fairlearn ThresholdOptimizer (EO) on validation scores/groups.
              ii) Predict mitigated labels on test scores/groups.
              iii) Compute DPR/EOR (overall & vs privileged) pre/post with Fairlearn metrics.
              iv) Record per-group SR/TPR/FPR (pre/post).
        3) Save per-fold metrics and per-group rates to CSVs.
        4) Aggregate universal means/std/95% CIs across all folds×iters; save summary CSV.
        5) Render colorful bar charts (SR/TPR/FPR pre vs post) with task-specific group ordering.
        6) Render boxplots for DPR/EOR distributions (pre vs post).
    """
    def dprint(*a, **k):
        if debug:
            print(*a, **k)

    skip_stats = {
        "csv_missing": 0,
        "label_col_missing": 0,
        "modality_load_failed": 0,
        "y_len_mismatch": 0,
        "no_val_scores": 0,
        "no_modalities_used": 0,
        "sens_single_group": 0,
        "eo_fit_failed": 0,
        "fold_skipped":0
    }

    dprint(f"[START] task={task} model={model} fusion={fusion} iters={n_iterations} folds={n_folds}")
    dprint(f"[ARGS] modalities={modalities} predictions_root={predictions_root} csv_root={csv_root}")

    plt.rcParams["figure.dpi"] = fig_dpi
    predictions_root = Path(predictions_root)
    csv_root = Path(csv_root)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_plts = Path(out_dir)/"sngl_plts"; out_dir_plts.mkdir(parents=True, exist_ok=True)
    label_col = label_col or task

    attributes = ["sex", "age_group","education_group", "normcog"] 
    if task == "normcog":
        attributes = ["sex", "age_group","education_group"]     

    if privileged is None:
        if task == "normcog":
            # Defaults; can override when calling
            privileged = {
                "sex": "female",
                "age_group": ">78.9",
                "education_group":    "Below college"
            }
        else:
            # Defaults; can override when calling
            privileged = {
                "sex": "female",
                "age_group": ">78.9",
                "education_group":    "Below college",
                "normcog": "MCI"
            }

    fold_rows = []
    group_rows = []
    iter_group_rows = []

    # Helper: choose modalities for select_vote (per iteration)
    def _choose_modalities_for_iteration(iteration: int) -> List[str]:
        if fusion != "select_vote":
            return list(modalities)
        auc_fold = (n_folds + select_vote_auc_fold) % n_folds
        """
        Add n_folds to shift any negative index into non-negative space.
        Take % n_folds so the result is always in [0, n_folds-1].
        """
        chosen = []
        for m in modalities:
            try:
                model, X_val, _, y_val, _, _, _ = _load_modality_fold(
                    predictions_root, task, model, m, iteration, auc_fold
                    )
                auc = roc_auc_score(y_val, _prob_fn(model)(X_val))
                if np.isfinite(auc) and (auc > select_vote_auc_cut):
                    chosen.append(m)
            except Exception:
                continue
        return chosen or list(modalities)

    for iteration in range(n_iterations):
        dprint(f"\n[ITER] iteration={iteration}")
        chosen_mods = _choose_modalities_for_iteration(iteration)
        dprint(f"[ITER] chosen_mods={chosen_mods}")

        # Accumulators for this iteration (per sensitive attribute)
        iter_acc = {
            attr: {"y": [], "score": [], "y_pre": [], "y_post": [], "group": []}
            for attr in attributes
        }

        def _safe_auc_concat(y_true, score_like):
            y_true = np.asarray(y_true)
            score_like = np.asarray(score_like)
            if np.unique(y_true).size < 2:
                return float("nan")
            try:
                return float(roc_auc_score(y_true, score_like))
            except Exception:
                return float("nan")


        for fold in range(n_folds):
            dprint(f"\n[FOLD] iteration={iteration} fold={fold}")
            # --- Load demographics CSVs (val/test) ---
            fold_dir = csv_root / task / f"iteration_{iteration:03d}" / f"fold_{fold}"
            val_csv  = fold_dir / "val.csv"
            test_csv = fold_dir / "test.csv"
            dprint(f"[FOLD] val_csv={val_csv.exists()} path={val_csv}")
            dprint(f"[FOLD] test_csv={test_csv.exists()} path={test_csv}")
            if not (val_csv.exists() and test_csv.exists()):
                skip_stats["csv_missing"] += 1
                dprint("[SKIP] Missing val/test CSV → skipping fold")
                continue

            dfv = pd.read_csv(val_csv)
            dft = pd.read_csv(test_csv)

            S_val = {
                "sex": dfv[gender_col].astype(str) if gender_col in dfv.columns else None,
                # "race":   dfv[race_col].astype(str)   if race_col   in dfv.columns else None,
                "age_group": dfv[age_group_col].astype(str) if age_group_col in dfv.columns else None,
                "education_group": dfv[education_group_col].astype(str) if education_group_col in dfv.columns else None
            }
            S_test = {
                "sex": dft[gender_col].astype(str) if gender_col in dft.columns else None,
                # "race":   dft[race_col].astype(str)   if race_col   in dft.columns else None,
                "age_group": dft[age_group_col].astype(str) if age_group_col in dft.columns else None,
                "education_group": dft[education_group_col].astype(str) if education_group_col in dft.columns else None,
            }
            if task != "normcog":
                S_val["normcog"] = dfv[normcog_col].astype(str) if normcog_col in dfv.columns else None
                S_test["normcog"] = dft[normcog_col].astype(str) if normcog_col in dft.columns else None,
                

            # --- Load per-modality scores (val/test) ---
            val_scores = []; test_scores = []; used = []
            for m in chosen_mods:
                base = predictions_root / task / model / m / f"iteration_{iteration:03d}" / f"fold_{fold}"
                dprint(f"[MOD]   {m} base={base}")
                try:
                    trained_model, X_val, X_test, y_val, y_test, yt_pred, yt_score = _load_modality_fold(
                        predictions_root, task, model, m, iteration, fold
                    )
                    yt_score = yt_score[:,1]
                    dprint(f"[MOD]   {m} loaded: y_test.shape={y_test.shape} pos_t.shape={yt_score.shape}")
                except Exception as e:
                    skip_stats["modality_load_failed"] += 1
                    dprint(f"!!!!!!!!!!!!!!! [SKIP]  {m} load failed: {type(e).__name__}: {e}")
                    continue

                if len(y_test) != len(yt_pred):
                    skip_stats["y_len_mismatch"] += 1
                    dprint(f"!!!!!!!!!!!!!!! [SKIP]  {m} y_len mismatch: y_test({len(y_test)}) != yt({len(yt_pred)})")
                    continue
                
                # get validation scores
                pos_val = _prob_fn(trained_model)(X_val)
                
                if pos_val is None:
                    # cannot calibrate EO for this modality/fold ⇒ skip this modality
                    skip_stats["no_val_scores"] += 1
                    dprint(f"!!!!!!!!!!!!!!! [SKIP]  {m} no validation scores → cannot fit EO for this modality/fold")
                    continue
                
                dprint(f"[MOD]   {m} OK: val_scores_row={pos_val.shape}")
                val_scores.append(pos_val[None, :])
                test_scores.append(yt_score[None, :])
                used.append(m)
                

            if len(used) == 0:
                skip_stats["no_modalities_used"] += 1
                dprint("!!!!!!!!!!!!!!! [SKIP] No modalities usable for this fold {fold}, iter {iteration} → skipping fold")
                continue

            val_scores = np.vstack(val_scores)   # (M, Nv)
            test_scores = np.vstack(test_scores) # (M, Nt)

            dprint(f"[FUSE] used={used}")
            dprint(f"[FUSE] val_scores.shape={val_scores.shape} test_scores.shape={test_scores.shape}")

            # --- Fused scores & pre-mitigation hard labels ---
            if fusion == "none":
                scores_val, scores_test = val_scores[0], test_scores[0]
                ytest_pred_pre = (scores_test >= 0.5).astype(int)
            elif fusion in {"majority_vote", "select_vote"}:
                ytest_pred_pre, scores_test = _majority_vote_from_scores(test_scores)
                _, scores_val = _majority_vote_from_scores(val_scores)
            elif fusion == "avg_score":
                scores_val  = val_scores.mean(axis=0)   # fused prob on val
                scores_test = test_scores.mean(axis=0)  # fused prob on test
                ytest_pred_pre = (scores_test >= avg_score_threshold).astype(int) 
            else:
                raise ValueError(f"Unknown fusion {fusion}")

            dprint(f"[FUSE] scores_val[min,mean,max]=({float(np.min(scores_val)):.3f},{float(np.mean(scores_val)):.3f},{float(np.max(scores_val)):.3f})")
            dprint(f"[FUSE] scores_val shape=({scores_val.shape})")

            dprint(f"[FUSE] scores_test[min,mean,max]=({float(np.min(scores_test)):.3f},{float(np.mean(scores_test)):.3f},{float(np.max(scores_test)):.3f})")
            dprint(f"[FUSE] scores_test shape=({scores_test.shape})")

            fold_has_metric = False
            fold_reason = ""
            # --- Equalized Odds per sensitive attribute ---
            for attr in attributes:
                csv_sens_val, csv_sens_test = S_val.get(attr), S_test.get(attr) # from dataframe demographics CSV
                # --- make sure these are 1D Series ---
                csv_sens_val  = _to_series(csv_sens_val,  f"{attr}/val").reset_index(drop=True).astype(str)
                csv_sens_test = _to_series(csv_sens_test, f"{attr}/test").reset_index(drop=True).astype(str)

                if csv_sens_val is None or csv_sens_test is None: # sensitive group for test and val
                    dprint(f"!!!!!!!!!!!!!!! [ATTR] {attr}: missing in CSVs → skip")
                    continue
                #print(csv_sens_val)    
                dprint(f"[ATTR] {attr}: val_groups={csv_sens_val.value_counts(dropna=False).to_dict()} "
                        f"test_groups={csv_sens_test.value_counts(dropna=False).to_dict()}")
                
                assert csv_sens_val.shape[0] == y_val.shape[0] == scores_val.shape[0]
                assert csv_sens_test.shape[0] == y_test.shape[0] == scores_test.shape[0]

                # Fit EO on validation
                if csv_sens_val.nunique(dropna=False) < 2: # sensitive group on val has only 1 value
                    skip_stats["sens_single_group"] += 1
                    #fold_has_metric = True
                    fold_reason = f"{attr}: single group on val" #
                    continue # skip sensitive group
                
                deg, bad_groups, tab = _has_degenerate_groups(y_val, csv_sens_val)
                if deg:
                    # fold_has_metric = True
                    fold_reason = f"{attr}: degenerate groups (y true 1 label) on val {bad_groups}"
                    dprint(f"!!!!!!!!!!!!!!! [ATTR] {attr} has degenerate groups {bad_groups}: val label table:\n{tab}")
                    continue
                
                fold_has_metric = True
                eo = ThresholdOptimizer(
                    estimator=IdentityProbEstimator(),
                    constraints="equalized_odds",
                    objective="balanced_accuracy_score",
                    grid_size=100,
                    predict_method="predict_proba"
                )
                eo.fit(X=scores_val.reshape(-1, 1), y=y_val, sensitive_features=csv_sens_val)

                # Predict on test
                ytest_pred_post = eo.predict(X=scores_test.reshape(-1, 1), sensitive_features=csv_sens_test).astype(int)

                acc = iter_acc[attr]
                acc["y"].append(y_test.astype(int))
                acc["score"].append(scores_test.astype(float))        # continuous fused scores (pre)
                acc["y_pre"].append(ytest_pred_pre.astype(int))       # hard pre
                acc["y_post"].append(ytest_pred_post.astype(int))     # hard post
                acc["group"].append(csv_sens_test.astype(str).values) # group labels for test rows

                # try:
                #     ytest_pred_pre
                # except NameError:
                #     ytest_pred_pre = (scores_test >= 0.5).astype(int)

                # def _safe_auc(y_true, score_like):
                #     """AUC that won't crash when y_true is single-class in a fold."""
                #     try:
                #         return float(roc_auc_score(y_true, score_like))
                #     except Exception:
                #         raise ValueError(f"y_true has only a single class : {y_true}")

                # # AUROC:
                # #   pre  -> uses continuous scores (standard)
                # #   post -> uses hard labels (coarse; Fairlearn doesn't expose post-mitigation probabilities)
                # auroc_pre  = _safe_auc(y_test, scores_test)
                # auroc_post = _safe_auc(y_test, ytest_pred_post)

                # # F1 (binary)
                # f1_pre  = float(f1_score(y_test, ytest_pred_pre))
                # f1_post = float(f1_score(y_test, ytest_pred_post))

                # --- DPR (overall & vs privileged) ---
                dpr_all_pre, dpd_pre, _ = dpr_overall_fairlearn(y_test, ytest_pred_pre, csv_sens_test)
                dpr_all_post, dpd_post, _ = dpr_overall_fairlearn(y_test, ytest_pred_post, csv_sens_test)

                priv = privileged.get(attr, None)
                dpr_priv_pre = dpr_priv_post = np.nan
                if priv is not None:
                    dpr_priv_pre, _ = dpr_vs_privileged_fairlearn(y_test, ytest_pred_pre, csv_sens_test, privileged=priv)
                    dpr_priv_post, _ = dpr_vs_privileged_fairlearn(y_test, ytest_pred_post, csv_sens_test, privileged=priv)

                # --- EOR (overall & vs privileged) ---
                eor_all_pre, tpr_pre_by_g, fpr_pre_by_g = eor_overall_fairlearn(y_test, ytest_pred_pre, csv_sens_test)
                eor_all_post, tpr_post_by_g, fpr_post_by_g = eor_overall_fairlearn(y_test, ytest_pred_post, csv_sens_test)

                eor_priv_pre = eor_priv_post = np.nan
                if priv is not None:
                    eor_priv_pre, _, _ = eor_vs_privileged_fairlearn(y_test, ytest_pred_pre, csv_sens_test, privileged=priv)
                    eor_priv_post, _, _ = eor_vs_privileged_fairlearn(y_test, ytest_pred_post, csv_sens_test, privileged=priv)

                # --- per-fold table ---
                fold_rows.append({
                    "task": task, "model": model, "fusion": fusion, "modalities": ",".join(used),
                    "iteration": iteration, "fold": fold, "sensitive": attr, "privileged": priv,
                    "dpr_overall_pre": dpr_all_pre, "dpr_overall_post": dpr_all_post,
                    "dpr_priv_pre": dpr_priv_pre,   "dpr_priv_post": dpr_priv_post,
                    "dp_diff_pre": dpd_pre,         "dp_diff_post": dpd_post,
                    "eor_overall_pre": eor_all_pre, "eor_overall_post": eor_all_post,
                    "eor_priv_pre": eor_priv_pre,   "eor_priv_post": eor_priv_post,
                    # # NEW: utility metrics
                    # "auroc_pre": auroc_pre, "auroc_post": auroc_post,
                    # "f1_pre": f1_pre,       "f1_post": f1_post,
                })

                # --- group rates (SR/TPR/FPR) pre/post ---
                # Use Fairlearn MetricFrame for SR
                sel_pre = MetricFrame(metrics=selection_rate, y_true=y_test, y_pred=ytest_pred_pre, sensitive_features=csv_sens_test).by_group
                sel_post = MetricFrame(metrics=selection_rate, y_true=y_test, y_pred=ytest_pred_post, sensitive_features=csv_sens_test).by_group

                # Ordered groups for this task/attr (fallback to observed order)
                order = UNIFIED_TASK_GROUPS.get(attr, list(sel_pre.index))
                palette = PALETTES.get(attr, ['#4E79A7', '#F28E2B', '#59A14F'])

                # Persist per-group rates table
                for g in sorted(set(sel_pre.index).union(sel_post.index), key=lambda x: order.index(x) if x in order else 1e9):
                    group_rows.append({
                        "task": task, "model": model, "fusion": fusion,
                        "iteration": iteration, "fold": fold, "sensitive": attr, "group": g,
                        "selection_rate_pre": float(sel_pre.get(g, np.nan)),
                        "selection_rate_post": float(sel_post.get(g, np.nan)),
                        "tpr_pre": float(tpr_pre_by_g.get(g, np.nan)),
                        "tpr_post": float(tpr_post_by_g.get(g, np.nan)),
                        "fpr_pre": float(fpr_pre_by_g.get(g, np.nan)),
                        "fpr_post": float(fpr_post_by_g.get(g, np.nan)),
                    })

                # --- Plots (per fold) ---
                # Aggregate means across groups for this fold only – plots below are rendered after loop
                # (We generate final colorful plots AFTER aggregation, not per fold)
                # → no action here; plotting happens after dataframes are built.
            if not fold_has_metric:
                dprint(f"[SKIP FOLD] iter={iteration} fold={fold} → {fold_reason}")
                skip_stats["fold_skipped"] = skip_stats.get("fold_skipped", 0) + 1
                continue  # <<=== THIS skips the entire fold 
        # Collect per-iteration group metrics
        iter_rows = []  # accumulate rows for this iteration

        for attr, acc in iter_acc.items():
            if len(acc["y"]) == 0:
                # No folds where EO fit for this attribute
                continue

            # Concatenate across folds (within this iteration)
            y_all      = np.concatenate(acc["y"])
            score_all  = np.concatenate(acc["score"])
            ypre_all   = np.concatenate(acc["y_pre"])
            ypost_all  = np.concatenate(acc["y_post"])
            g_all      = pd.Series(np.concatenate(acc["group"]), dtype=str)

            # ---- OVERALL (all groups together)
            au_pre_overall  = _safe_auc_concat(y_all, score_all)
            au_post_overall = _safe_auc_concat(y_all, ypost_all)  # coarse: post are 0/1 labels
            f1_pre_overall  = float(f1_score(y_all, ypre_all,  zero_division=0))
            f1_post_overall = float(f1_score(y_all, ypost_all, zero_division=0))
            iter_rows.append({
                "task":task,"model":model,"fusion":fusion,
                "iteration": iteration, "sensitive": attr, "group": "OVERALL",
                "auroc_pre": au_pre_overall, "auroc_post": au_post_overall,
                "f1_pre": f1_pre_overall, "f1_post": f1_post_overall,
                "n": int(len(y_all)), "n_pos": int(y_all.sum()), "n_neg": int((y_all==0).sum()),
            })

            # ---- PER-GROUP (female vs male)
            for g, idx in g_all.groupby(g_all).groups.items():
                idx = np.fromiter(idx, dtype=int)
                y_g      = y_all[idx]
                score_g  = score_all[idx]
                ypre_g   = ypre_all[idx]
                ypost_g  = ypost_all[idx]

                au_pre_g  = _safe_auc_concat(y_g, score_g)
                au_post_g = _safe_auc_concat(y_g, ypost_g)  # coarse: post are 0/1 labels
                f1_pre_g  = float(f1_score(y_g, ypre_g,  zero_division=0))
                f1_post_g = float(f1_score(y_g, ypost_g, zero_division=0))

                iter_rows.append({
                    "task":task,"model":model,"fusion":fusion,
                    "iteration": iteration, "sensitive": attr, "group": str(g),
                    "auroc_pre": au_pre_g, "auroc_post": au_post_g,
                    "f1_pre": f1_pre_g, "f1_post": f1_post_g,
                    "n": int(len(y_g)), "n_pos": int(y_g.sum()), "n_neg": int((y_g==0).sum()),
                })

        iter_group_rows.extend(iter_rows)
        # Turn into a DataFrame for this iteration and add to your global store
        df_iter_metrics = pd.DataFrame(iter_rows)

        # (Optional) accumulate across iterations:
        # all_iters_group_metrics.append(df_iter_metrics)
        # df_all = pd.concat(all_iters_group_metrics, ignore_index=True)
        # print or save df_iter_metrics here
        dprint(f"[ITER {iteration}] per-group metrics rows={len(df_iter_metrics)}")

    

    # ---------- Save CSVs ----------
    tag = f"dp"
    df_fold = pd.DataFrame(fold_rows).sort_values(["task","model","fusion","sensitive","iteration","fold"])
    df_group = pd.DataFrame(group_rows).sort_values(["task","model","fusion","sensitive","group","iteration","fold"])

    # NEW: per-iteration, per-group metrics (already aggregated across folds)
    df_iter_group = pd.DataFrame(iter_group_rows).sort_values(
        ["task","model","fusion","sensitive","group","iteration"]
    ) if len(iter_group_rows) else pd.DataFrame(columns=[
        "task","model","fusion","sensitive","group","iteration",
        "auroc_pre","auroc_post","f1_pre","f1_post","n","n_pos","n_neg"
    ])

    # Helpful convenience view for OVERALL rows only
    df_iter_overall = df_iter_group[df_iter_group["group"] == "OVERALL"].copy()

    out_dir.mkdir(parents=True, exist_ok=True)
    df_fold.to_csv(out_dir / f"{tag}__eo_fold_metrics.csv", index=False)
    df_group.to_csv(out_dir / f"{tag}__eo_group_rates.csv", index=False)
    df_iter_group.to_csv(out_dir / f"{tag}__eo_iter_group_metrics.csv", index=False)
    df_iter_overall.to_csv(out_dir / f"{tag}__eo_iter_overall_metrics.csv", index=False)


    # ---------- Universal summaries ----------
    summ = []
    # group means privileged or NOT
    for (sens,), sub in df_fold.groupby(["sensitive"]):
        for m in ["dpr_overall_pre","dpr_overall_post",
                  "dpr_priv_pre","dpr_priv_post",
                  "dp_diff_pre","dp_diff_post",
                  "eor_overall_pre","eor_overall_post",
                  "eor_priv_pre","eor_priv_post",]:
            mu, sd, lo, hi, n = _mean_std_ci95(sub[m].to_numpy())
            summ.append({
                "source":"per-fold", "sensitive": sens, "group": "OVERALL",
                "metric": m, "mean": mu, "std": sd, "ci95_low": lo, "ci95_high": hi, "n": n
            })   
    # AUROC / F1 summaries from iteration-aggregated OVERALL rows (preferred for model quality)
    if not df_iter_overall.empty:
        for (sens,), sub in df_iter_overall.groupby(["sensitive"]):
            for m in ["auroc_pre","auroc_post","f1_pre","f1_post"]:
                if m in sub.columns:
                    mu, sd, lo, hi, n = _mean_std_ci95(sub[m].to_numpy())
                    summ.append({
                        "source":"per-iteration", "sensitive": sens, "group": "OVERALL",
                        "metric": m, "mean": mu, "std": sd, "ci95_low": lo, "ci95_high": hi, "n": n
                    })
    
    if not df_iter_group.empty:
        for (sens, grp), sub in df_iter_group.groupby(["sensitive","group"]):
            for m in ["auroc_pre","auroc_post","f1_pre","f1_post"]:
                if m in sub.columns:
                    mu, sd, lo, hi, n = _mean_std_ci95(sub[m].to_numpy())
                    summ.append({
                        "source":"per-iteration", "sensitive": sens, "group": grp,
                        "metric": m, "mean": mu, "std": sd, "ci95_low": lo, "ci95_high": hi, "n": n
                    })
        
    df_summ = pd.DataFrame(summ).sort_values(["sensitive","metric"])
    df_summ.to_csv(out_dir / f"{tag}__eo_summary.csv", index=False)

    # # ---------- Pretty plots (aggregated) ----------
    # # 1) Selection Rate / TPR / FPR bars (means across folds×iters)
    # for sens_name in attributes:
    #     sub = df_group[df_group["sensitive"] == sens_name]
    #     if sub.empty:
    #         continue
    #     groups = UNIFIED_TASK_GROUPS.get(sens_name, sorted(sub["group"].unique().tolist()))
    #     # Define fixed colors: one for Pre, one for Post
    #     pre_color = "#1f77b4"   # blue
    #     post_color = "#ff7f0e"  # orange
    #     colors = [pre_color, post_color]

    #     # Selection Rate
    #     sr = sub.groupby("group")[["selection_rate_pre","selection_rate_post"]].mean().reindex(groups)
    #     fig, ax = plt.subplots(figsize=(8, 4.5))
    #     _bar_prepost(ax, groups, sr["selection_rate_pre"].values, sr["selection_rate_post"].values,
    #                  colors, title=f"{task.upper()} – {sens_name} Selection Rate", ylabel="Selection rate")
    #     fig.tight_layout()
    #     fig.savefig(out_dir_plts / f"{tag}__{sens_name}__selection_rate_pre_post.png")
    #     plt.close(fig)

    #     # TPR
    #     tpr = sub.groupby("group")[["tpr_pre","tpr_post"]].mean().reindex(groups)
    #     fig, ax = plt.subplots(figsize=(8, 4.5))
    #     _bar_prepost(ax, groups, tpr["tpr_pre"].values, tpr["tpr_post"].values,
    #                  colors, title=f"{task.upper()} – {sens_name} TPR", ylabel="True positive rate")
    #     fig.tight_layout()
    #     fig.savefig(out_dir_plts / f"{tag}__{sens_name}__tpr_pre_post.png")
    #     plt.close(fig)

    #     # FPR
    #     fpr = sub.groupby("group")[["fpr_pre","fpr_post"]].mean().reindex(groups)
    #     fig, ax = plt.subplots(figsize=(8, 4.5))
    #     _bar_prepost(ax, groups, fpr["fpr_pre"].values, fpr["fpr_post"].values,
    #                  colors, title=f"{task.upper()} – {sens_name} FPR", ylabel="False positive rate")
    #     fig.tight_layout()
    #     fig.savefig(out_dir_plts / f"{tag}__{sens_name}__fpr_pre_post.png")
    #     plt.close(fig)

    # # 2) DPR/EOR distributions (boxplots) pre vs post
    # metric_pairs = [
    #     (("dpr_overall_pre","dpr_overall_post"), "DPR (overall)"),
    #     (("dpr_priv_pre","dpr_priv_post"),       "DPR (vs privileged)"),
    #     (("dp_diff_pre","dp_diff_post"),         "DP difference"),
    #     (("eor_overall_pre","eor_overall_post"), "EOR (overall)"),
    #     (("eor_priv_pre","eor_priv_post"),       "EOR (vs privileged)"),
    # ]
    # for sens_name in attributes:
    #     for (pre_col, post_col), ylabel in metric_pairs:
    #         sub = df_fold[df_fold["sensitive"] == sens_name]
    #         if sub.empty:
    #             continue
    #         fig, ax = plt.subplots(figsize=(6.6, 4.2))
    #         _box_prepost(ax, sub[pre_col].values, sub[post_col].values, colors=colors,
    #                      title=f"{task.upper()} – {sens_name} {ylabel}", ylabel=ylabel)
    #         fig.tight_layout()
    #         # replace in the boxplot loop:
    #         fname_key = pre_col.replace("_pre", "")  # e.g., 'dpr_overall', 'dpr_priv', 'dp_diff', ...
    #         fig.savefig(out_dir_plts / f"{tag}__{sens_name}__{fname_key}_box.png")
    #         plt.close(fig)

    print(f"[EO pipeline] Saved CSVs to: {out_dir.resolve()}")
    dprint("\n[SUMMARY] skip_stats:", skip_stats)
    dprint(f"[SUMMARY] collected rows: fold_rows={len(fold_rows)} group_rows={len(group_rows)}")
    return {"fold_metrics": df_fold, "group_rates": df_group, "summary": df_summ}