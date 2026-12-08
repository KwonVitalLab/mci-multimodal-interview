"""
Modality-only SHAP visualizations on top of saved SHAP artifacts.

This module collapses feature-level SHAP attributions into *modality-level*
contributions and draws plots that do **not** show any individual features.

Expected inputs (created by your SHAP pipeline with `save_per_fold=True`):
- iteration_*/fold_*/shap_values.npy     : SHAP values for that fold (n_samples, n_features)
- iteration_*/fold_*/Xtest_for_shap.npy      : Feature matrix aligned to the same columns (not required here)
- iteration_*/fold_*/feature_names.csv   : One name per column (e.g., "modality:feature")
- (optional) global_mean_abs_shap.csv    : Fallback when per-fold arrays are missing

Outputs:
- modality_bar_only.png      : Single bar chart with one bar per modality
- modality_violin_only.png   : Single figure with one violin per modality (requires per-fold arrays)

Definitions used:
- Per-sample **modality magnitude**: sum over features in that modality of |SHAP_ij|
- Bar (absolute mode): mean across samples of the modality magnitude
- Bar (share mode): per-sample (modality magnitude / sum over modalities), then averaged
- Violin: distribution of **signed** per-sample sums (sum over features of SHAP_ij)

Example:

from modality_shap_plotting import plot_modality_only

out_dir = "experiment_outputs/moca/SVM__demographics_acoustic_rppg_emotion__select_vote_shap"

# Mean absolute contributions + signed-violin distributions (one plot each)
plot_modality_only(out_dir, max_samples=5000, normalize_shares=False)

# Or: average share per modality instead of absolute magnitude
plot_modality_only(out_dir, max_samples=5000, normalize_shares=True)

"""
from __future__ import annotations 
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union
import matplotlib as mpl

def _aggregate_modality_magnitudes(
    S: np.ndarray,
    mod_cols: Dict[str, List[int]],
    dim_norm: str = "count"
) -> Dict[str, np.ndarray]:
    """
    Build per-sample modality magnitudes with optional dimension normalization.
    dim_norm: "none" (sum), "count" (divide by #features)
    Returns dict m -> vector (N,) of per-sample magnitudes.
    """
    mags = {}
    for m, cols in mod_cols.items():
        if not cols:
            continue
        block = S[:, cols]                      # (N, Dm) signed
        abs_block = np.abs(block)               # (N, Dm)
    
        A = abs_block.sum(axis=1)           # (N,)
        eff = abs_block.shape[1]

        if dim_norm == "count":
            mags[m] = A / max(1.0, eff)
        else:
            mags[m] = A                          
    return mags



def _get_modality(feature_name: str) -> str:
    """
    Extract the modality prefix from a feature name of the form "modality:feature".

    Parameters
    ----------
    feature_name : str
        A column label such as "demographics:age" or "rppg:c0_q50".
        If no colon is present, the feature is assigned to the "unknown" bucket.
    Returns
    -------
    str
        The modality name (substring before the first ':'), or "unknown" if none.
    """
    return feature_name.split(":", 1)[0] if ":" in feature_name else "unknown"

def _load_stacked_perfold(
    out_dir: Path,
    max_samples: int = 6000,
    seed: int = 42
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[str]]]:
    """
    Load and vertically stack per-fold SHAP arrays (if present).

    This function looks for all `iteration_*/fold_*` directories under `out_dir`,
    loads `shap_values.npy` (and `Xtest_for_shap.npy`, though X is not required here),
    and returns a concatenated (n_total_samples, n_features) SHAP matrix along
    with the feature names.

    Parameters
    ----------
    out_dir : Path
        Directory containing the SHAP run outputs for a task/model/modalities group.
    max_samples : int, default=6000
        If a given fold has more than `max_samples` rows, it will be randomly
        subsampled to this size to keep memory and plotting snappy.
    seed : int, default=42
        RNG seed for reproducible subsampling.

    Returns
    -------
    S : np.ndarray or None
        Stacked SHAP values across folds, shape (N, D). None if per-fold data missing.
    X : np.ndarray or None
        Stacked feature matrix across folds, shape (N, D). (Loaded but not used here.)
        None if per-fold data missing.
    feature_names : list[str] or None
        List of D feature names. None if per-fold data missing.

    Notes
    -----
    - If no per-fold directories are found, the function returns (None, None, None)
      to signal that the caller should fall back to global CSV aggregation.
    - Feature names are read from the first fold's `feature_names.csv`.
    """
    rng = np.random.default_rng(seed)
    fold_dirs = sorted(out_dir.glob("iteration_*/fold_*"))
    if not fold_dirs:
        return None, None, None

    feature_names = pd.read_csv(
        fold_dirs[0] / "feature_names.csv", header=None
    )[0].tolist()

    S_all, X_all = [], []
    for fd in tqdm(fold_dirs, desc="Loading per-fold SHAP"):
        S = np.load(fd / "shap_values.npy")
        # X is loaded for completeness; not needed for modality-only plots.
        X = np.load(fd / "Xtest_for_shap.npy")

        if S.shape[0] > max_samples:
            idx = rng.choice(S.shape[0], size=max_samples, replace=False)
            S = S[idx]
            X = X[idx]

        S_all.append(S)
        X_all.append(X)

    S = np.vstack(S_all)
    X = np.vstack(X_all)
    return S, X, feature_names


# --- NEW/UPDATED IMPORTS ---
import hashlib
import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------- NEW HELPERS ----------

def _apply_bold_fonts(ax: plt.Axes) -> None:
    """Make all axis text bold (labels, ticks, title)."""
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")

def _apply_bold_to_colorbar(cb: mpl.colorbar.Colorbar) -> None:
    """Bold colorbar label and tick labels (if a colorbar is used)."""
    cb.ax.yaxis.label.set_fontweight("bold")
    for tick in cb.ax.get_yticklabels():
        tick.set_fontweight("bold")

def _palette():
    # A fixed categorical palette (length 20). You can expand or change as needed.
    return list(plt.get_cmap("tab20").colors)

def _stable_color_for(name: str) -> Tuple[float, float, float]:
    """
    Deterministic color for a modality name, so colors persist across runs/tasks
    even without a user-provided color map.
    """
    h = int(hashlib.blake2b(name.encode("utf-8"), digest_size=2).hexdigest(), 16)
    pal = _palette()
    return pal[h % len(pal)]

def _get_color_for_modality(
    mod: str,
    modality_color_map: Optional[Dict[str, str]]
) -> Union[Tuple[float, float, float], str]:
    if modality_color_map and mod in modality_color_map:
        return modality_color_map[mod]
    return _stable_color_for(mod)

def _format_bar_value(val: float, share_mode: bool) -> str:
    return f"{val*100:.1f}%" if share_mode else f"{val:.2f}"

def _label_horizontal_bars_inside(ax: plt.Axes,
                                  bars,
                                  values: np.ndarray,
                                  share_mode: bool) -> None:
    """
    Write the value inside each horizontal bar.
    If a bar is very short, place the label just outside the bar to keep it readable.
    """
    ax_xmin, ax_xmax = ax.get_xlim()
    span = ax_xmax - ax_xmin
    for bar, v in zip(bars, values):
        width = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2
        txt = _format_bar_value(v, share_mode)
        # Place at mid-bar; if too small, bump outside slightly.
        if width >= 0.10 * span:
            x = bar.get_x() + width * 0.5
            ha = "center"
            color = "white"
        else:
            x = bar.get_x() + width + 0.01 * span
            ha = "left"
            color = "black"
        ax.text(x, y, txt, va="center", ha=ha, color=color, fontweight="bold")

# ---------- UPDATED plot_modality_only ----------

def plot_modality_only(
    out_dir: str,
    *,
    max_samples: int = 6000,
    normalize_shares: bool = False,
    fig_dpi: int = 1200,
    dim_norm: Optional[str] = None,   # optional: make annotation explicit
    global_shap: bool = False,
    fname = None,
    save_path = None,
    modality_name_map: Optional[Dict[str, str]] = None,
    modality_color_map: Optional[Dict[str, str]] = None
) -> None:
    """
    Create **modality-only** plots from saved SHAP artifacts—no feature rows shown.

    NEW:
    - modality_name_map: dict like {"rppg": "Cardiovascular", "acoustic": "Audio", ...}
      (keys must be the original modality prefixes from your feature names)
    - modality_color_map: dict like {"rppg": "#1f77b4", "acoustic": "#ff7f0e", ...}
      If not provided, a deterministic color is chosen per modality so it stays consistent
      across runs/tasks.
    - All text/fonts are bold.
    - Each bar shows its numeric contribution inside the bar (percentage when normalize_shares=True).
    - Violin colors match the modality color (not value-based), so the same modality
      always has the same color.
    """
    out_path = Path(out_dir)
    if save_path:
        modality_plots_path = Path(save_path)
        modality_plots_path.mkdir(parents=True, exist_ok=True)
    else:
        modality_plots_path = out_path / "glbl_modality_plots"
        modality_plots_path.mkdir(parents=True, exist_ok=True)

    # Make bold the default *within this function* without affecting global state
    rc_bold = {
        "font.weight": "bold",
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
    }

    with mpl.rc_context(rc_bold):
        # Try to load stacked per-fold SHAP and feature names
        S, X, feature_names = _load_stacked_perfold(out_path, max_samples=max_samples)

        # ----- Fallback: global CSV (bar only) -----
        if feature_names is None or global_shap:
            global_csv = out_path / "global_mean_abs_shap.csv"
            if not global_csv.exists():
                raise FileNotFoundError(
                    f"No per-fold artifacts or global CSV present in: {out_dir}"
                )

            gdf = pd.read_csv(global_csv)
            gdf["modality"] = gdf["feature"].map(_get_modality)

            agg = (
                gdf.groupby("modality")["mean_abs_shap"]
                .agg(total="sum", n_feats="size", mean_per_feat="mean")
                .reset_index()
            )
            # Sort by mean per feature (same as before)
            to_plot = agg.sort_values("mean_per_feat", ascending=False)

            mods = to_plot["modality"].tolist()
            vals = to_plot["mean_per_feat"].to_numpy()

            # Colors: stable per modality
            colors = [_get_color_for_modality(m, modality_color_map) for m in mods]
            # Pretty names (labels)
            labels = [modality_name_map.get(m, m) if modality_name_map else m for m in mods]

            fig, ax = plt.subplots(figsize=(8, max(3.8, 0.38 * len(mods))))
            bars = ax.barh(np.arange(len(mods)), vals, color=colors)
            ax.set_yticks(np.arange(len(mods)))
            ax.set_yticklabels(labels)
            ax.set_xlabel("|SHAP| (per-feature mean)")
            ax.set_title("Per-modality contribution (normalized by #features)")
            ax.invert_yaxis()
            _apply_bold_fonts(ax)

            # Numbers inside bars
            _label_horizontal_bars_inside(ax, bars, vals, share_mode=False)

            plt.tight_layout()
            if fname:
                png_path = modality_plots_path / f"{fname}_global_shap_modality_bar.png"
                svg_path = modality_plots_path / f"{fname}_global_shap_modality_bar.svg"
                pdf_path = modality_plots_path / f"{fname}_global_shap_modality_bar.pdf"
            else:
                save_p = modality_plots_path / "global_shap_modality_bar"
                png_path = modality_plots_path / f"global_shap_modality_bar.png"
                svg_path = modality_plots_path / f"global_shap_modality_bar.svg"
                pdf_path = modality_plots_path / f"global_shap_modality_bar.pdf"

            plt.savefig(png_path,format='png', dpi=fig_dpi)
            plt.savefig(svg_path, format='svg',dpi=fig_dpi)
            plt.savefig(pdf_path, format='pdf',dpi=fig_dpi)
            plt.close(fig)
            print(f"[saved] {save_p}")
            return  # No violins without per-sample SHAP arrays

        # ----- Per-fold path (bar + violin) -----

        # Build mapping of modality -> column indices
        mod_cols: Dict[str, List[int]] = defaultdict(list)
        for j, name in enumerate(feature_names):
            mod_cols[_get_modality(name)].append(j)

        # Absolute magnitudes (sum |SHAP| within modality), optionally normalized by feature count
        mag_by_mod = _aggregate_modality_magnitudes(S, mod_cols, dim_norm=dim_norm)
        modalities = list(mag_by_mod.keys())

        if normalize_shares:
            M = np.vstack([mag_by_mod[m] for m in modalities]).T  # (N, M)
            denom = M.sum(axis=1, keepdims=True) + 1e-12
            shares = M / denom
            vals = shares.mean(axis=0)
            x_label = "SHAP: Mean Contribution Share"
            title = "SHAP Per-Modality Contribution"
            prefix = "mean_share"
        else:
            vals = np.array([mag_by_mod[m].mean() for m in modalities])
            x_label = "Mean |SHAP| Contribution"
            title = "Per-Modality Contribution (mean of per-sample sums)"
            prefix = "mean_abs"

        # Sort descending
        order = np.argsort(vals)[::-1]
        mods_sorted = [modalities[i] for i in order]
        vals_sorted = vals[order]

        # Colors and pretty labels in the same order
        colors_sorted = [_get_color_for_modality(m, modality_color_map) for m in mods_sorted]
        labels_sorted = [modality_name_map.get(m, m) if modality_name_map else m for m in mods_sorted]

        # ----- BAR -----
        fig, ax = plt.subplots(figsize=(8, max(3.8, 0.38 * len(mods_sorted))))
        y = np.arange(len(mods_sorted))
        bars = ax.barh(y, vals_sorted, color=colors_sorted)
        ax.set_yticks(y)
        ax.set_yticklabels(labels_sorted)
        ax.set_xlabel(x_label)
        ax.set_title(title)
        ax.invert_yaxis()
        _apply_bold_fonts(ax)

        # Numbers inside bars
        _label_horizontal_bars_inside(ax, bars, vals_sorted, share_mode=normalize_shares)

        plt.tight_layout()
        if fname:
            png_path = modality_plots_path / f"{fname}_shap_div_feat_{dim_norm}_{prefix}_modality_bar.png"
            svg_path = modality_plots_path / f"{fname}_shap_div_feat_{dim_norm}_{prefix}_modality_bar.svg"
            pdf_path = modality_plots_path / f"{fname}_shap_div_feat_{dim_norm}_{prefix}_modality_bar.pdf"
            
        else:
            png_path = modality_plots_path / f"div_feat_{dim_norm}_{prefix}_modality_bar.png"
            svg_path = modality_plots_path / f"div_feat_{dim_norm}_{prefix}_modality_bar.svg"
            pdf_path = modality_plots_path / f"div_feat_{dim_norm}_{prefix}_modality_bar.pdf"
        # plt.savefig(bar_path, dpi=fig_dpi)
        plt.savefig(png_path,format='png', dpi=fig_dpi)
        plt.savefig(svg_path, format='svg',dpi=fig_dpi)
        plt.savefig(pdf_path, format='pdf',dpi=fig_dpi)
        plt.close(fig)
        print(f"[saved] {png_path}")
        print(f"[saved] {svg_path}")

        # ----- VIOLIN (signed sums), same modality colors as bar -----
        # signed_by_mod = {m: S[:, cols].sum(axis=1) for m, cols in mod_cols.items() if cols}
        # data = [signed_by_mod[m] for m in mods_sorted]

        # fig, ax = plt.subplots(figsize=(10, max(3.8, 0.52 * len(mods_sorted))))
        # parts = ax.violinplot(data, vert=False, showmeans=True, showextrema=True, showmedians=False)

        # # Color each violin body with its modality's stable color (consistent across tasks)
        # for body, color in zip(parts["bodies"], colors_sorted):
        #     body.set_facecolor(color)
        #     body.set_edgecolor("black")
        #     body.set_alpha(0.30)
        #     body.set_zorder(1)

        # # Optional: scatter the samples (use same color, slightly darker edge)
        # for yi, (vals_i, color) in enumerate(zip(data, colors_sorted), start=1):
        #     jitter = (np.random.rand(vals_i.shape[0]) - 0.5) * 0.12
        #     ax.scatter(
        #         vals_i, np.full_like(vals_i, yi, dtype=float) + jitter,
        #         s=10, alpha=0.75, c=[color], edgecolors="none", linewidths=0, zorder=3
        #     )

        # ax.set_yticks(np.arange(1, len(mods_sorted) + 1))
        # ax.set_yticklabels(labels_sorted)
        # ax.invert_yaxis()
        # ax.set_xlabel("SHAP value (impact on model)")
        # ax.set_title("Per-Modality Contribution Distribution (signed, per sample)")
        # _apply_bold_fonts(ax)

        # plt.tight_layout()
        # vio_path = modality_plots_path / f"div_feat_{dim_norm}_{prefix}_modality_violin_only.png"
        # plt.savefig(vio_path, dpi=fig_dpi)
        # plt.close(fig)
        # print(f"[saved] {vio_path}")

    
    
    
    
    