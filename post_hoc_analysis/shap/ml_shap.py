import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from collections import OrderedDict
from typing import List, Dict, Tuple, Optional, Callable, Union

import shap
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC, LinearSVC

import warnings
warnings.filterwarnings("ignore")

# --- tqdm setup (with graceful fallback) ---
try:
    from tqdm.auto import tqdm
    from tqdm_joblib import tqdm_joblib
    _HAS_TQDM_JOBLIB = True
except Exception:
    from tqdm.auto import tqdm
    _HAS_TQDM_JOBLIB = False

# -------------------------
# Utilities
# -------------------------
def _is_tree_model(model):
    """
    RandomForestClassifier → has the attribute .estimators_ (list of decision tree estimators).
    GradientBoostingClassifier → also has .estimators_ (array of shape (n_estimators, ) with decision trees).

    """
    return hasattr(model, "tree_") or hasattr(model, "estimators_") \
           or "XGB" in type(model).__name__ or "LGBM" in type(model).__name__ or "CatBoost" in type(model).__name__

def _is_logistic(model):
    return isinstance(model, LogisticRegression)

def _is_svm(model):
    return isinstance(model, (SVC, LinearSVC))

def _has_predict_proba(model):
    return hasattr(model, "predict_proba")

def _mk_feature_names(modality_to_dim: Dict[str, int],
                      custom_names: Optional[Dict[str, List[str]]] = None) -> Tuple[List[str], Dict[str, slice]]:
    """
    function creates feature names and index ranges for each modality in a multimodal dataset.

    Args:
        modality_to_dim (dict[str, int]):
            A dictionary mapping each modality name (e.g., 'audio', 'vision')
            to the number of features it has.
        
        custom_names (dict[str, list[str]], optional):
            A dictionary mapping modality names to custom feature names.
            If provided for a modality, these names will replace the default
            "m:f0", "m:f1", ... format.

    Returns:
        names (list[str]):
            A list of feature names in the order they appear across all modalities.
            Example: ["audio:f0", "audio:f1", "vision:f0", ...]
        
        offsets (dict[str, slice]):
            A dictionary mapping each modality to a `slice` object
            indicating where its features are located in the combined list/array.
            Example: {'audio': slice(0, 10), 'vision': slice(10, 110)}

    Process:
        1. Start with empty lists for names and offsets, and a start index of 0.
        2. Loop through each modality and its feature count.
        3. If `custom_names` is provided for the modality, use those names;
           otherwise generate default "modality:fi" names.
        4. Append the names to the global list.
        5. Record the slice index for this modality in `offsets`.
        6. Move the `start` pointer forward by the number of features in this modality.
        7. Return the full names list and offsets dictionary.
    """
    names = []
    offsets = {}
    start = 0
    for m, d in modality_to_dim.items():
        if custom_names and m in custom_names:
            cn= custom_names[m]
            feat_names = [f"{m}:{n}" for n in custom_names[m]]
            assert len(cn) == d, f"{m}: custom_feature_names has {len(cn)} != {d} features"

        else:
            feat_names = [f"{m}:f{i}" for i in range(d)]
        names.extend(feat_names)
        offsets[m] = slice(start, start + d)
        start += d

    assert len(names) == start, f"Feature names length {len(names)} != total dims {start}"
    return names, offsets

def _kmeans_background(X: np.ndarray, k: int = 50, random_state: int = 42) -> np.ndarray:
    k = min(k, max(1, len(X)))
    if len(X) == k:
        return X
    km = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
    km.fit(X)
    return km.cluster_centers_

def _stack_modalities(X_dict: Dict[str, np.ndarray], order: List[str]) -> np.ndarray:
    """
    Concatenate per-modality feature matrices column-wise in a specified order.

    Args:
        X_dict (Dict[str, np.ndarray]): Mapping from modality name to a 2D array
            of shape (n_samples, n_features_m) for that modality.
        order (List[str]): Sequence of modality names indicating the modalities selected

    Returns:
        np.ndarray: A 2D array of shape (n_samples, sum(n_features_m for m in order))
            formed by concatenating X_dict[m] for each m in `order` along axis=1.

    Notes:
        - All modality arrays must be 2D and share the same number of rows (n_samples).
        - Raises KeyError if any modality in `order` is missing from X_dict.
        - Raises ValueError (via np.concatenate) if shapes are incompatible (e.g., mismatched n_samples).
        - The output dtype follows NumPy’s type promotion across inputs.
    """
    return np.concatenate([X_dict[m] for m in order], axis=1)

def _avg_shap(shap_list: List[np.ndarray]) -> np.ndarray:
    """
    Compute the element-wise average of multiple SHAP arrays.

    Args:
        shap_list (List[np.ndarray]): A list of SHAP value arrays, all with the same
            shape (e.g., (n_samples, n_features)). Typically one per fold/iteration.
            -- or one per modality

    Returns:
        np.ndarray: The element-wise mean SHAP array with the same shape as each input.

    Notes:
        - All arrays in `shap_list` must have identical shapes (required by np.stack).
        - Use `np.nanmean` instead of `np.mean` if you need to ignore NaNs.
    """

    return np.mean(np.stack(shap_list, axis=0), axis=0)


def _pos_class_index(model) -> int:
    # Prefer class "1" if present; else fall back to the last class
    classes = getattr(model, "classes_", None)
    if classes is not None and len(classes) >= 2:
        idx = np.where(np.asarray(classes) == 1)[0]
        if idx.size:
            return int(idx[0])
        return len(classes) - 1
    return 1  # sensible default for binary

def _collapse_to_positive(values, model):
    """
    Make SHAP output 2D (n_samples, n_features) for the positive class,
    handling SHAP's possible formats:
      - list of arrays [class0, class1, ...]
      - 2D array (n_samples, n_features)
      - 3D array (n_samples, n_features, n_classes)
    """
    if isinstance(values, list):
        idx = _pos_class_index(model)
        return np.asarray(values[idx])
    v = np.asarray(values)
    if v.ndim == 3:
        idx = _pos_class_index(model)
        return v[:, :, idx]
    elif v.ndim == 2:
        return v
    elif v.ndim == 1:
        return v[:, None]
    else:
        raise ValueError(f"Unexpected SHAP shape {v.shape}")


def _ensure_2d(x):
    return x if x.ndim == 2 else np.atleast_2d(x)

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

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

# -------------------------
# Explainers
# -------------------------
def _shap_for_single_model(model, X_train, X_test, bg_mode="kmeans", k_bg=50, nsamples="auto"):
    """
    Compute SHAP values for a single model.

    Args:
        model:
            A trained machine learning model (e.g., XGBoost, RandomForest, LogisticRegression, SVM) 
            Can be loaded via joblib. Must be FITTED.
        
        X_train (array-like):
            Training feature matrix (used to build the background set for SHAP).
            (only needed by KernelExplainer and TreeExplainer when using interventional perturbation).
        
        X_test (array-like):
            Test feature matrix (points to explain with SHAP values).
        
        bg_mode (str, default="kmeans"):
            How to select the background dataset for SHAP:
                - "all": Use the entire X_train as background.
                - "kmeans": Use k-means clustering to select representative samples.
        
        k_bg (int, default=50):
            Number of background samples to select when bg_mode="kmeans".

    Process:
        1. Ensure X_train and X_test are 2D arrays (reshape if necessary).
        2. Create the background set based on bg_mode:
            - If "all": background = X_train
            - If "kmeans": background = k representative samples from X_train.
            (used by KernelExplainer; not used by
           TreeExplainer if you keep the default tree-path-dependent perturbation).
        3) Detect model type:
             - Tree-based  → shap.TreeExplainer (fast, model-specific)
             - Otherwise   → shap.KernelExplainer (model-agnostic; uses background)
        4) Use model_output="probability" so SHAP values sum to the predicted probability.
        5) For binary classification, select SHAP values for the positive class (class index 1).

    Returns:
        (shap_values, expected_value)
            shap_values : np.ndarray of shape (n_samples, n_features) for the positive class.
            expected_value : float baseline used by SHAP plots (probability scale).
    """
    X_train = _ensure_2d(X_train); X_test = _ensure_2d(X_test)
    background = X_train if bg_mode == "all" else _kmeans_background(X_train, k=k_bg)

    if _is_tree_model(model):

        # print(f"X_test shape for tree model: {X_test.shape}")
        explainer = shap.TreeExplainer(model,data=None)
        """
        feature_perturbation --> This tells SHAP how to simulate “removing” a feature when estimating its contribution.
        (interventional) Removes the feature by breaking its relationship with other features, replacing it with values sampled from the marginal distribution of that feature (often from training data).
        --> Great when features are approximately independent
        (tree_path_dependent) Uses the tree’s structure to decide how to drop features — following only the splits that remain valid when the feature is removed. Faster
        -->  keeps dependencies as learned by the tree and tends to yield more stable attributions with collinear or constructed features. 
        default = "tree_path_dependent" when not giving data argument to TreeExplainer ==> works with raw_output only
        """
        values = explainer.shap_values(X_test) 
        # either list of length 2 — one array for each class (class 0, class 1)
        # or Single array (n_samples, n_features) for class 1 by default
        shap_pos = _collapse_to_positive(values, model)  # ALWAYS 2D
        ev_raw = explainer.expected_value

        if isinstance(explainer.expected_value, (list, tuple, np.ndarray)):
            ev = ev_raw[_pos_class_index(model)]
        else:
            ev = explainer.expected_value

    else: # _is_logistic(model) or _is_svm(model)
        f = _prob_fn(model) #  must return predict_proba[:, 1]
        explainer = shap.KernelExplainer(f, background)
        shap_pos = explainer.shap_values(X_test, nsamples=nsamples)
        ev = np.array(explainer.expected_value).ravel()[0]
    return np.array(shap_pos), float(ev)

# -------------------------
# Fusion predictor (black-box for Kernel SHAP)
# -------------------------
def _make_fusion_predictor(models_by_modality: Dict[str, object],
                           modal_slices: Dict[str, slice],
                           selected_modalities: List[str],
                           hard_vote: bool) -> Callable[[np.ndarray], np.ndarray]:
    
    """
    Build a late-fusion predictor (soft or hard vote) over selected modalities.

    Args:
        models_by_modality (Dict[str, object]):
            Fitted binary classifiers for each modality key `m`. Each model must be
            compatible with `_prob_fn(model)` (i.e., provide `predict_proba`,
            `decision_function`, or `predict`).
        modal_slices (Dict[str, slice]):
            Column ranges for each modality within a concatenated feature matrix.
            For modality `m`, `X_concat[:, modal_slices[m]]` must extract its features.
        selected_modalities (List[str]):
            Modalities to include in the fusion. Each must exist in both dictionaries.
        hard_vote (bool):
            If True, average binary votes `(p >= 0.5)` across modalities (returns
            vote share in [0,1]). If False, average probabilities (soft vote).

    Returns:
        Callable[[np.ndarray], np.ndarray]:
            A function `f(X_concat)` that:
            - ensures `X_concat` is 2D with shape `(n_samples, sum_d)`,
            - slices per-modality features using `modal_slices`,
            - computes per-modality P(y=1|X_m),
            - returns a 1D array of shape `(n_samples,)`:
                * soft vote: mean of probabilities across modalities,
                * hard vote: mean of binary votes (proportion voting positive).

    Notes:
        - All selected modalities must share the same number of samples (rows).
        - `modal_slices` must be consistent with how `X_concat` was constructed.
        - The hard-vote output is a smooth proxy in [0,1]; threshold at 0.5 if you
        need discrete labels.
    """
    
    sel = list(selected_modalities)
    def f(X_concat: np.ndarray) -> np.ndarray:
        X_concat = _ensure_2d(X_concat)
        probs, preds = [], []
        for m in sel:
            mdl = models_by_modality[m]
            s = modal_slices[m]
            X_m = X_concat[:, s]
            p = _prob_fn(mdl)(X_m)
            probs.append(p)
            preds.append((p >= 0.5).astype(int))
        probs = np.vstack(probs)
        if hard_vote:
            # This is the fraction voting “1”.
            votes = np.vstack(preds)                  # (M, n_samples)
            votes_sum = votes.sum(axis=0)             # (# of 1 votes)
            M = votes.shape[0]
            frac = votes_sum / M                      # fraction voting 1
            # Tie if exactly half vote 1 → push just below 0.5 so thresholding matches majority’s tie→0 in Xiaofan code
            tie = (votes_sum * 2 == M)
            if np.any(tie):
                frac[tie] = np.nextafter(0.5, 0.0)    # largest float < 0.5
            return frac
        else:
            # average the probabilities ==> average voting
            return np.mean(probs, axis=0)            # soft vote (recommended)
    return f

# -------------------------
# Loading + selection
# -------------------------
def _load_fold(root: Path, modality: str, iter_id: int, fold_name: str):
    """
    Load a trained model and associated datasets for a specific iteration and fold.

    Args:
        root (Path):
            The root directory containing all saved models and datasets.
        
        modality (str):
            The modality name (e.g., "audio", "vision") whose model/data to load.
        
        iter_id (int):
            The iteration number of cross-validation (zero-padded to 3 digits in folder name).
        
        fold_name (str):
            The name of the fold directory (e.g., "fold_0", "fold_1").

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
    fold_path = root / modality / f"iteration_{iter_id:03d}" / fold_name
    model = joblib.load(fold_path / "model.pkl")
    X_train = np.load(fold_path / "X_train.npy", allow_pickle=True)
    X_val   = np.load(fold_path / "X_val.npy", allow_pickle=True)
    X_test  = np.load(fold_path / "X_test.npy", allow_pickle=True)
    y_val   = np.load(fold_path / "y_val.npy", allow_pickle=True)
    y_test  = np.load(fold_path / "y_test.npy", allow_pickle=True)
    return model, X_train, X_val, X_test, y_val, y_test

def _select_modalities_by_val_auc(root: Path, modalities: List[str], iter_id: int, fold_name: str, thr=0.5) -> List[str]:
    """
    Select modalities whose validation AUC exceeds a threshold for a given iteration/fold.

    Args:
        root (Path): Root directory containing saved models and folds.
        modalities (List[str]): Candidate modality names to evaluate.
        iter_id (int): Iteration identifier (e.g., "001").
        fold_name (str): Fold identifier (e.g., "fold_0").
        thr (float, optional): Minimum ROC AUC to keep a modality. Defaults to 0.5.

    Returns:
        List[str]: Modalities whose validation ROC AUC > thr.

    Notes:
        - Loads each modality’s fitted model and validation split via _load_fold(...).
        - Computes AUC as roc_auc_score(y_val, _prob_fn(model)(X_val)) assuming class-1 probabilities.
        - Silently skips modalities that error during loading/evaluation.
    """

    keep = []
    for m in modalities:
        try:
            model, _, X_val, _, y_val, _ = _load_fold(root, m, iter_id, fold_name)
            auc = roc_auc_score(y_val, _prob_fn(model)(X_val))
            if auc > thr:
                keep.append(m)
        except Exception:
            continue
    return keep


def _debug_load_modalities(
    model,
    X_train,
    X_test,
    m, iter_id, fold_name,
    check_prob: bool = True,
) :
    """
    Load per-modality (model, X_train, X_test) for a given (iter, fold) with
    robust shape and compatibility checks. Logs failures, asserts shapes, and
    optionally probes the model's probability function with a single row.

    Args:
        root: Root directory for saved folds/models (passed to `_load_fold`).
        modalities: List of modality names to attempt loading.
        iter_id: Iteration index.
        fold_name: Fold identifier (e.g., "fold_000").
        check_prob: If True, call `_prob_fn(model)(X_test[:1])` to ensure the
            probability function works for the modality slice.

    Returns:
        models: Dict[modality, fitted estimator]
        Xtr:    Dict[modality, 2D np.ndarray] training features
        Xte:    Dict[modality, 2D np.ndarray] test features
        dims:   Dict[modality, int] number of features per modality
        usable: List[str] modalities that passed all checks

    Notes:
        - Requires helper functions `_load_fold`, `_ensure_2d`, and `_prob_fn`.
        - Uses `tqdm.write` to log errors without breaking progress bars.
    """
      

    # Basic presence checks
    assert X_train is not None, f"{m}: X_train is None (iter={iter_id}, fold={fold_name})"
    assert X_test  is not None, f"{m}: X_test is None (iter={iter_id}, fold={fold_name})"

    # Convert DataFrame -> ndarray if needed and ensure 2D
    if hasattr(X_train, "values") and not isinstance(X_train, np.ndarray):
        X_train = X_train.values
    if hasattr(X_test, "values") and not isinstance(X_test, np.ndarray):
        X_test = X_test.values

    X_train = _ensure_2d(X_train)
    X_test  = _ensure_2d(X_test)

    # Shape assertions
    assert hasattr(X_train, "shape"), f"{m}: X_train has no .shape (iter={iter_id}, fold={fold_name})"
    assert hasattr(X_test,  "shape"), f"{m}: X_test has no .shape (iter={iter_id}, fold={fold_name})"
    assert X_train.ndim == 2, f"{m}: X_train.ndim={X_train.ndim} != 2 (iter={iter_id}, fold={fold_name})"
    assert X_test.ndim  == 2, f"{m}: X_test.ndim={X_test.ndim} != 2 (iter={iter_id}, fold={fold_name})"
    assert X_train.shape[1] > 0, f"{m}: X_train has zero features (iter={iter_id}, fold={fold_name})"
    assert X_test.shape[1]  > 0, f"{m}: X_test has zero features (iter={iter_id}, fold={fold_name})"
    assert X_train.shape[1] == X_test.shape[1], (
        f"{m}: feature mismatch train={X_train.shape[1]} vs test={X_test.shape[1]} "
        f"(iter={iter_id}, fold={fold_name})"
    )

    # Model vs data feature count (if estimator exposes n_features_in_)
    nfi = getattr(model, "n_features_in_", None)
    if nfi is not None:
        assert nfi == X_train.shape[1], (
            f"{m}: model expects {nfi} features but X_train has {X_train.shape[1]} "
            f"(iter={iter_id}, fold={fold_name})"
        )

    # Optional: probe probability function on a single row
    if check_prob:
        try:
            _ = _prob_fn(model)(X_test[:1])
        except Exception as e:
            raise AssertionError(
                f"{m}: probability function failed on shape {X_test[:1].shape} "
                f"(iter={iter_id}, fold={fold_name}): {e}"
            )

    tqdm.write(
        f"[ok] iter={iter_id} fold={fold_name} modality={m} "
        f"X_train={X_train.shape} X_test={X_test.shape} nfi={nfi}"
    )



# -------------------------
# Per (iteration, fold) job
# -------------------------
def _process_iter_fold(
    iter_id: int,
    fold_name: str,
    root: Path,
    modalities: List[str],
    fusion: Optional[str],
    background_mode: str,
    k_bg: int,
    select_vote_last_fold_only: bool,
    last_fold_name: str,
    hard_vote: bool,
    debug: bool = False
    , nsamples:  int | str = "auto",
    custom_feature_names=None) -> Tuple[Optional[np.ndarray], Optional[List[str]], Optional[Dict[str, slice]]]:
    """
    Compute per-feature SHAP values for one (iteration, fold) across modalities, with optional late-fusion.

    This function loads the fitted model and data for each requested modality, computes SHAP
    values either per-modality or for a fused predictor (majority/select vote or average vote),
    and returns SHAP values aligned to a shared feature space.

    Args:
        iter_id (int):
            Monte-Carlo / repetition index.
        fold_name (str):
            Fold identifier to load (e.g., "fold_0").
        root (Path):
            Root directory where per-modality models/splits are saved (used by `_load_fold`).
        modalities (List[str]):
            Candidate modality names to process (e.g., ["acoustic","rppg","emotion"]).
        fusion (Optional[str]):
            Late-fusion strategy. One of:
            - None: no fusion; if only one usable modality, explain that model.
            - "majority": fuse all usable modalities by averaging proportion of modalities that gave 1 over a
                black-box fusion predictor (hard vote) explained via Kernel SHAP.
            - "select_vote": like "majority" but first filter modalities by validation AUC > 0.5
                (on `fold_name` or `last_fold_name` per `select_vote_last_fold_only`).
            - "avg_vote": compute SHAP per modality (tree or kernel as appropriate),
                then average SHAP values **per feature** only over modalities that contribute
                to that feature slice (no dilution by zero-padded slices).
        background_mode (str):
            How to build the background for Kernel SHAP (and interventional trees if used):
            - "all": use full training rows
            - "kmeans": use k-means centroids, `k=k_bg`
        k_bg (int):
            Number of k-means centroids when `background_mode == "kmeans"`.
        select_vote_last_fold_only (bool):
            If True, compute validation AUC for selection using `last_fold_name`; else use `fold_name`.
        last_fold_name (str):
            The fold name to use when `select_vote_last_fold_only=True`.
        hard_vote (bool):
            When building the fusion predictor (majority/select paths), if True the fusion output
            is the fraction of modalities voting class 1 (with tie behavior aligned to majority);
            if False, the fusion output is the mean probability.

    Returns:
        Tuple of:
            - shap_matrix (np.ndarray or None):
                SHAP values aligned to the concatenated feature space of all discovered modalities;
                shape `(n_test, D)` where `D = sum(dims.values())`. `None` if no usable modalities
                (or if selection removes all).
            - feat_names (List[str] or None):
                Feature names aligned to `shap_matrix` columns (length `D`). `None` only if no usable modalities.
            - modal_slices (Dict[str, slice] or None):
                Mapping from modality name to its column slice within the concatenated space.
                `None` only if no usable modalities.
            - X_full (np.ndarray or None):
                Test features aligned to the same concatenated space (zeros where a modality does not apply);
                shape `(n_test, D)`. `None` if no usable modalities or selection removed all.
            - expected_value (float or None):
                SHAP baseline on the chosen output scale (typically probability). Averaged across
                modalities for "avg_vote". `None` if no usable modalities.
            - meta (dict or None):
                Metadata such as `{"iter": iter_id, "fold": fold_name, "fusion": fusion, "selected": [...]}`.
                `None` if no usable modalities.

    Notes:
        - Requires helpers: `_load_fold`, `_mk_feature_names`, `_shap_for_single_model`,
        `_stack_modalities`, `_kmeans_background`, `_make_fusion_predictor`.
        - For "majority"/"select_vote", a black-box fusion predictor is explained with
        `shap.KernelExplainer`; `nsamples="auto"` implies ~ `2*#features + 2048` model evals per sample.
        - For "avg_vote", SHAP is computed per-modality and then averaged **only** over
        contributing feature slices to avoid shrinking contributions by zero-padding.
        - If no modality loads cleanly (`usable == []`), returns `(None, None, None)`.
        If selection removes all (`selected == []`), returns `(None, feat_names, modal_slices)`.
        Otherwise returns the full 6-tuple described above.
    """

    models = {}
    Xtr, Xte = {}, {}
    dims = {}
    usable = []
    for m in modalities:
        try:
            model, X_train, _, X_test, _, _ = _load_fold(root, m, iter_id, fold_name)
            if debug:
                _debug_load_modalities(model, X_train, X_test, m, iter_id, fold_name)
                
        except Exception:
            tqdm.write(f"[load_fail] iter={iter_id} fold={fold_name} modality={m}: {e}")
            continue
        models[m] = model
        Xtr[m], Xte[m] = X_train, X_test
        dims[m] = X_train.shape[1] # n_features for modality m ==> ex, wavlm: 1024
        usable.append(m)

    # Fail fast if nothing made it through
    if not usable:
        raise ValueError(
            f"No usable modalities loaded for iter={iter_id}, fold={fold_name}. "
            f"Tried: {modalities}"
        )
        

    feat_names, modal_slices = _mk_feature_names(dims, custom_names=custom_feature_names)
    # feat_names example: ["audio:f0", "audio:f1", "vision:f0", ...]
    # modal_slices example: {'audio': slice(0, 10), 'vision': slice(10, 110)}

    # Single modality or no fusion
    if len(usable) == 1 or fusion is None:
        m = usable[0]
        shap_vals, ev = _shap_for_single_model(models[m], Xtr[m], Xte[m], bg_mode=background_mode, k_bg=k_bg)
        assert shap_vals.ndim == 2, f"Expected 2D SHAP, got {shap_vals.shape}"

        full = np.zeros((Xte[m].shape[0], sum(dims.values())), dtype=float) # shape: (n_test, d_m ==> n_columns/features for all modalities together)
        full[:, modal_slices[m]] = shap_vals

        # X aligned to full space (zeros for other modalities)
        X_full = np.zeros_like(full)
        X_full[:, modal_slices[m]] = Xte[m]
        meta = {"iter": iter_id, "fold": fold_name, "fusion": fusion, "selected": [m]}
        return full, feat_names, modal_slices, X_full, ev, meta

    # Fusion
    if fusion in {"majority", "select_vote"}:
        sel_thr = 0.5
        fold_used = last_fold_name if select_vote_last_fold_only else fold_name

        if fusion == 'majority':
            selected = usable[:]
        else:
            selected = _select_modalities_by_val_auc(root, usable, iter_id, fold_used, thr=sel_thr)

            if not selected:
                raise ValueError(
                    f"[{fusion}] No modalities were selected but at least one was expected. "
                    f"usable={usable}, iter_id={iter_id}, fold_used='{fold_used}', thr={sel_thr}. "
                    "Check that validation AUC is computable (both classes present), "
                    "_prob_fn(model) returns valid probabilities, and _load_fold returns non-empty splits."
                )
            # --- LOCAL slices over the stacked matrices (selected-only) ---
        local_slices = {}
        offset = 0
        for m in selected:
            d_m = Xtr[m].shape[1]
            local_slices[m] = slice(offset, offset + d_m)
            offset += d_m

        # Sanity checks (catch zero-width or mismatched slices early)
        for m in selected:
            s = local_slices[m]
            width = s.stop - s.start
            assert width > 0, f"{m}: local slice has zero width"
            assert width == Xtr[m].shape[1], f"{m}: local slice width {width} != Xtr width {Xtr[m].shape[1]}"
            expected = getattr(models[m], "n_features_in_", width)
            assert width == expected, f"{m}: model expects {expected}, local slice width {width}"


        X_train_concat = _stack_modalities({m: Xtr[m] for m in selected}, selected)
        X_test_concat  = _stack_modalities({m: Xte[m] for m in selected}, selected)
        X_train_concat = X_train_concat.astype(np.float32, copy=False)
        X_test_concat  = X_test_concat.astype(np.float32, copy=False)

        background = X_train_concat if background_mode == "all" else _kmeans_background(X_train_concat, k=k_bg)

        f = _make_fusion_predictor(models, local_slices, selected, hard_vote=hard_vote)
        explainer = shap.KernelExplainer(f, background)
        shap_concat = explainer.shap_values(X_test_concat, nsamples=nsamples)
        """
        It’s the number of model evaluations per test point that Kernel SHAP uses to approximate Shapley values (more → lower variance, slower).
        auto ==> n_samples = 2*X_test_concat.shape[1] + 2048
        """
        
        ev = float(np.array(explainer.expected_value).ravel()[0])

        full = np.zeros((X_test_concat.shape[0], sum(dims.values())), dtype=float)
        X_full = np.zeros_like(full)
        offset = 0
        for m in selected:
            s_full = modal_slices[m]
            d_m = s_full.stop - s_full.start
            full[:, s_full] = shap_concat[:, offset:offset + d_m]
            X_full[:, s_full] = Xte[m]  # align features to full space
            offset += d_m
        meta = {"iter": iter_id, "fold": fold_name, "fusion": fusion, "selected": selected}
        return full, feat_names, modal_slices, X_full, ev, meta

    elif fusion == "avg_vote":
        # Average per-feature SHAP only over modalities that actually contribute to that feature slice.
        # (Avoid dividing by total #modalities after zero-padding.)
        n_test = Xte[usable[0]].shape[0] 
        D = sum(dims.values())

        sum_full   = np.zeros((n_test, D), dtype=float)
        count_full = np.zeros((n_test, D), dtype=int)
        X_full     = np.zeros((n_test, D), dtype=float)

        evs = []
        for m in tqdm(usable, desc=f"Avg-vote SHAP per-mod (iter {iter_id}, {fold_name})", leave=False):
            # Ensure aligned rows across modalities (required for element-wise averaging)
            assert Xte[m].shape[0] == n_test, f"Mismatched n_test for modality {m}"

            vals, ev_m = _shap_for_single_model(models[m], Xtr[m], Xte[m], bg_mode=background_mode, k_bg=k_bg)
            assert vals.ndim == 2, f"Expected 2D SHAP, got {vals.shape}"

            s = modal_slices[m]

            assert vals.shape[1] == (s.stop - s.start), (
                f"{m}: SHAP feature width {vals.shape[1]} != slice width {s.stop - s.start}"
            )

            sum_full[:, s] += vals          # accumulate SHAP where modality contributes
            count_full[:, s] += 1           # track how many modalities contribute per feature
            X_full[:, s] = Xte[m]           # for plotting/exports
            evs.append(ev_m)

        # Safe element-wise average over contributing modalities only
        shap_mean = np.zeros_like(sum_full)
        np.divide(sum_full, np.maximum(count_full, 1), out=shap_mean, where=count_full > 0)
        """
        np.divide(...) writes the element-wise result in place into shap_mean at positions where where=count_full > 0 is True; 
        where it’s False, shap_mean stays as its prior value (zeros).
        """
        ev   = float(np.mean(evs))
        meta = {"iter": iter_id, "fold": fold_name, "fusion": fusion, "selected": usable}
        return shap_mean, feat_names, modal_slices, X_full, ev, meta
    
    else:
        raise ValueError(f"Unknown fusion: {fusion}")

# -------------------------
# Public API (multiprocess + tqdm)
# -------------------------
def compute_and_save_shap(
    task_name: str,
    model_type: str,
    modalities: List[str],
    fusion: Optional[str],            # {"majority","select_vote","avg_vote"} or None
    root_path: str = "experiment_outputs",
    select_vote_last_fold_only: bool = False,
    hard_vote: bool = True,
    background_mode: str = "kmeans",  # {"kmeans","all"}
    k_bg: int = 50,
    custom_feature_names: Optional[Dict[str, List[str]]] = None,  # (hook available if you want to wire names through)
    out_dir: Optional[str] = None,
    random_state: int = 42,
    topk_plot: int = 30,
    n_jobs: int = -1,                 # parallelize across (iteration, fold)
    save_per_fold: bool = True,
    debug: bool = False,
    nsamples: int | str = 512):
    root = Path(root_path) / task_name / model_type
    if out_dir is None:
        out_dir = Path(root_path) / task_name / f"{model_type}__{'_'.join(modalities)}__{fusion or 'single'}_shap"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    iter_dirs = sorted((root / modalities[0]).glob("iteration_*"))
    if not iter_dirs:
        raise FileNotFoundError(f"No iterations found under {root / modalities[0]}")
    fold_names = sorted({p.name for it in iter_dirs for p in (root / modalities[0] / it.name).glob("fold_*")})
    last_fold_name = fold_names[-1]

    jobs = []
    for it_dir in iter_dirs:
        iter_id = int(str(it_dir.name).split("_")[-1])
        for fold_name in fold_names:
            jobs.append((iter_id, fold_name))
    
    # Heuristics: hard_vote (nonlinear) → KernelExplainer heavy → reduce workers
    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1
    if fusion in {"majority", "select_vote"} and hard_vote:
        n_jobs = min(n_jobs, 2)  # start conservative for Kernel SHAP on fused predictor

    # run (Parallel with tqdm progress if available)
    if _HAS_TQDM_JOBLIB:
        with tqdm_joblib(tqdm(total=len(jobs), desc="SHAP (iteration, fold) jobs")):
            results = Parallel(n_jobs=n_jobs)(
                delayed(_process_iter_fold)(
                    iter_id, fold_name, root, modalities, fusion,
                    background_mode, k_bg, select_vote_last_fold_only, last_fold_name, hard_vote, 
                    debug = debug, nsamples=nsamples, custom_feature_names=custom_feature_names
                ) for (iter_id, fold_name) in jobs
            )
    else:
        # Fallback: sequential with progress (keeps you informed even without tqdm_joblib)
        results = []
        for (iter_id, fold_name) in tqdm(jobs, desc="SHAP (iteration, fold) jobs"):
            results.append(_process_iter_fold(
                iter_id, fold_name, root, modalities, fusion,
                background_mode, k_bg, select_vote_last_fold_only, last_fold_name, hard_vote, debug=debug,
                nsamples=nsamples, custom_feature_names=custom_feature_names
            ))

    # collect & aggregate
    shap_accum, feat_names_ref = [], None
    perfold_stats = []
    feature_names_concat = None
    for (res) in results:
        n = None if res is None else len(res)
        if n != 6:
            print(f"results[{i}] length={n}, value={res}")
        full, feat_names, _, X_full, ev, meta = res if res is not None else (None, None, None, None, None, None)

        if full is None:
            continue
        
        if save_per_fold:
            pf = out_dir / f"iteration_{meta['iter']:03d}" / meta["fold"]
            pf.mkdir(parents=True, exist_ok=True)
            np.save(pf / "shap_values.npy", full)
            np.save(pf / "Xtest_for_shap.npy", X_full)
            np.save(pf / "expected_value.npy", np.array([ev], dtype=float))
            pd.Series(feat_names).to_csv(pf / "feature_names.csv", index=False, header=False)
            pd.Series(meta["selected"]).to_csv(pf / "selected_modalities.csv", index=False, header=False)
            # per-fold importances for CI/error bars later
            imp = np.mean(np.abs(full), axis=0)
            D = full.shape[1]
            assert len(feat_names) == D, (
                f"feat_names len {len(feat_names)} != full.shape[1] {D} "
                f"(fusion={fusion}, selected={meta.get('selected') if meta else None})"
            )
            pd.DataFrame({"feature": feat_names, "mean_abs_shap": imp}).to_csv(pf / "per_fold_mean_abs_shap.csv", index=False)
            perfold_stats.append(imp)

        shap_accum.append(full)
        if feat_names_ref is None:
            feat_names_ref = feat_names

    if not shap_accum:
        raise RuntimeError("No SHAP values were computed. Check inputs/paths.")

    shap_all = np.concatenate(shap_accum, axis=0) # (Σ n_test_res, D ==> all dims of all modalities)
    shap_global = np.mean(np.abs(shap_all), axis=0) # (D,)
    df = pd.DataFrame({"feature": feature_names_concat, "mean_abs_shap": shap_global}).sort_values(
        "mean_abs_shap", ascending=False
    ) # shape (D, 2) with columns ["feature", "mean_abs_shap"]

    np.save(out_dir / "shap_values_all.npy", shap_all)
    df.to_csv(out_dir / "global_mean_abs_shap.csv", index=False)

    # optional error bars from per-fold distributions
    if perfold_stats:
        perfold_mat = np.vstack(perfold_stats)           # (n_folds_total, D)
        mu = perfold_mat.mean(axis=0); sd = perfold_mat.std(axis=0)
        err = pd.DataFrame({"feature": feat_names_ref, "mean": mu, "std": sd}).sort_values("mean", ascending=False)
        err.to_csv(out_dir / "global_mean_abs_shap_perfold_mean_std.csv", index=False)

    if debug:
        print(df["feature"].dtype)
        print(df["feature"].head(10))

    df["feature"] = df["feature"].astype(str)

    topk = min(topk_plot, len(df))
    plt.figure(figsize=(8, max(4, 0.28*topk)))
    plt.barh(df["feature"].head(topk)[::-1], df["mean_abs_shap"].head(topk)[::-1])
    plt.xlabel("Mean |SHAP| (global)")
    plt.tight_layout()
    plt.savefig(out_dir / "global_shap_barh.png", dpi=200)
    plt.close()

    print(f"[OK] Saved:\n- {out_dir/'shap_values_all.npy'}\n- {out_dir/'global_mean_abs_shap.csv'}\n- {out_dir/'global_shap_barh.png'}")
    return out_dir





def resolve_shap_array_and_base(
    S_all: List[Union[np.ndarray, list, tuple]],
    ev_list: List[Union[float, list, tuple, np.ndarray]],
    class_index: int = None) -> Tuple[np.ndarray, float]:
    """
    Resolves stacked SHAP arrays and expected_value into a unified 2D array and a base value.

    Args:
        S_all:
            List of SHAP value arrays (or lists of arrays for binary/multiclass cases)
            collected across folds.
        ev_list:
            List of expected_value(s) corresponding to each fold (could be scalar or list/array per class).
        class_index:
            For multiclass/binary list-of-arrays outputs, which class index to select.
            Defaults to 1 for binary (positive class) if available, else 0.

    Returns:
        shap_vals (np.ndarray):
            Stacked SHAP values, shape (total_samples, n_features).
        base_value (float):
            Baseline model output for the chosen class or output.
    """

    S_first = S_all[0]

    if isinstance(S_first, (list, tuple)):  # multiclass/binary list of arrays
        # Decide class index
        if class_index is not None:
            cidx = class_index
        else:
            cidx = 1 if len(S_first) > 1 else 0  # default: positive class if available

        # Stack SHAP values for that class
        shap_vals = np.vstack([S[cidx] for S in S_all])

        # Extract base value for that class from first fold
        ev0 = ev_list[0]
        if isinstance(ev0, (list, tuple, np.ndarray)):
            base_value = float(np.array(ev0).reshape(-1)[cidx])
        else:
            base_value = float(ev0)

    else:  # already 2D array (n_samples, n_features)
        shap_vals = np.vstack(S_all)
        ev0 = ev_list[0]
        if isinstance(ev0, (list, tuple, np.ndarray)):
            base_value = float(np.array(ev0).reshape(-1)[0])
        else:
            base_value = float(ev0)

    return shap_vals, base_value


# 4) a helper to make the “pretty plots” from saved per-fold files
def make_shap_plots(out_dir: str, topk: int = 20, max_samples: int = 5000, seed: int = 42,     local_strategy: str = "top_abs",  # "top_abs" | "random" | "largest_pos" | "largest_neg"
    n_local: int = 6,                 # how many local plots to save
    class_index: int | None = None):  # for multiclass SHAP lists; default picks pos class (1) if available
    """Builds:
      - summary beeswarm (stacked across folds, subsampled)
      - summary bar (top-k)
      - dependence plots for top 6 features
    Requires per-fold saves: shap_values.npy, X_for_shap.npy, feature_names.csv, expected_value.npy
    """
    import glob, random
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    fold_dirs = sorted(out_dir.glob("iteration_*/fold_*"))
    if not fold_dirs:
        raise FileNotFoundError("No per-fold artifacts found. Run with save_per_fold=True first.")

    # load and stack (subsample if huge)
    X_all, S_all = [], []
    feat_names = pd.read_csv(fold_dirs[0] / "feature_names.csv", header=None)[0].tolist()
    ev_list = [] # per-fold expected value(s) so we can pick one later

    for fd in fold_dirs:
        S = np.load(fd / "shap_values.npy")
        X = np.load(fd / "Xtest_for_shap.npy")
        ev = np.load(fd / "expected_value.npy", allow_pickle=True)
        ev_list.append(ev)

        if S.shape[0] > max_samples:
            idx = rng.choice(S.shape[0], size=max_samples, replace=False)
            S = S[idx]; X = X[idx]

        X_all.append(X); S_all.append(S)
    X = np.vstack(X_all); shap_vals = np.vstack(S_all)
    
    shap_vals, base_value = resolve_shap_array_and_base(S_all, ev_list, class_index=None)

    out_dir = Path(out_dir) / "global_plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # beeswarm
    plt.figure()
    shap.summary_plot(shap_vals, X, feature_names=feat_names, show=False, plot_size=(10, 6))
    plt.tight_layout(); plt.savefig(out_dir / "summary_beeswarm.png", dpi=200); plt.close()

    # bar (top-k)
    plt.figure()
    shap.summary_plot(shap_vals, X, feature_names=feat_names, plot_type="bar", max_display=topk, show=False, plot_size=(10, 6))
    plt.tight_layout(); plt.savefig(out_dir / "summary_bar_topk.png", dpi=200); plt.close()

    # dependence for top features
    imp = np.mean(np.abs(shap_vals), axis=0)
    order = np.argsort(imp)[::-1][:min(6, len(imp))]
    for i, j in enumerate(order):
        plt.figure()
        shap.dependence_plot(j, shap_vals, X, feature_names=feat_names, show=False)
        plt.tight_layout(); plt.savefig(out_dir / f"dependence_{i+1:02d}_{feat_names[j].replace(':','_')}.png", dpi=200); plt.close()

    # 4) Local sample selection for force & waterfall
    # Ranking options:
    #  - top_abs: largest sum(|phi|) across features
    #  - largest_pos: largest sum(phi)  (most positive push)
    #  - largest_neg: most negative sum(phi)
    #  - random: random picks
    contrib_abs = np.sum(np.abs(shap_vals), axis=1)
    contrib_sum = np.sum(shap_vals, axis=1)

    if local_strategy == "top_abs":
        idxs = np.argsort(contrib_abs)[::-1][:min(n_local, len(X))]
    elif local_strategy == "largest_pos":
        idxs = np.argsort(contrib_sum)[::-1][:min(n_local, len(X))]
    elif local_strategy == "largest_neg":
        idxs = np.argsort(contrib_sum)[:min(n_local, len(X))]
    elif local_strategy == "random":
        idxs = rng.choice(len(X), size=min(n_local, len(X)), replace=False)
    else:
        raise ValueError(f"Unknown local_strategy: {local_strategy}")


    # 5) Build local Explanation objects and save force/waterfall plots
    # Use the modern API if available; fall back to legacy.
    def to_explanation(i: int):
        return shap.Explanation(
            values=shap_vals[i],
            base_values=base_value,
            data=X[i],
            feature_names=feat_names
        )

    for rank, i in enumerate(np.atleast_1d(idxs), start=1):
        # WATERFALL
        try:
            plt.figure()
            shap.plots.waterfall(to_explanation(i), max_display=min(len(feat_names), 20), show=False)
            plt.tight_layout()
            plt.savefig(out_dir / f"local_waterfall_{rank:02d}_idx{i}.png", dpi=200)
            plt.close()
        except Exception:
            # Legacy fallback
            try:
                plt.figure()
                shap.waterfall_plot(to_explanation(i), max_display=min(len(feat_names), 20), show=False)
                plt.tight_layout()
                plt.savefig(out_dir / f"local_waterfall_{rank:02d}_idx{i}.png", dpi=200)
                plt.close()
            except Exception as e:
                print(f"[warn] Waterfall failed for sample {i}: {e}")

        # FORCE (matplotlib variant so we can save PNGs)
        try:
            plt.figure()
            shap.force_plot(
                base_value=base_value,
                shap_values=shap_vals[i],
                features=X[i],
                feature_names=feat_names,
                matplotlib=True,
                show=False
            )
            plt.tight_layout()
            plt.savefig(out_dir / f"local_force_{rank:02d}_idx{i}.png", dpi=200, bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"[warn] Force plot failed for sample {i}: {e}")

    # Optional: also save a CSV describing which samples were plotted and why
    try:
        meta = pd.DataFrame({
            "sample_index": np.atleast_1d(idxs),
            "sum_abs_shap": np.atleast_1d(contrib_abs)[np.atleast_1d(idxs)],
            "sum_shap": np.atleast_1d(contrib_sum)[np.atleast_1d(idxs)],
            "strategy": [local_strategy] * len(np.atleast_1d(idxs)),
        })
        meta.to_csv(out_dir / "local_plot_selection.csv", index=False)
    except Exception:
        pass



# USAGE:
"""
from ml_shap import compute_and_save_shap, make_shap_plots

# 1) compute + save per fold
out_dir = compute_and_save_shap(
    task_name="moca",
    model_type="SVM",
    modalities=["demographics","acoustic","acoustic_hmm","emotion"],
    fusion="select_vote",
    hard_vote=False,
    background_mode="kmeans",
    k_bg=50,
    n_jobs=-1,
    save_per_fold=True,
)

# 2) make all the pretty plots later (or in another notebook)
make_shap_plots(out_dir, topk=25, max_samples=4000)
"""