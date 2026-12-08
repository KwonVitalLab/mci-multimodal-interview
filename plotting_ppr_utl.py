import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import Normalize
from pathlib import Path
import textwrap
from typing import Sequence, List, Tuple

from matplotlib.ticker import FormatStrFormatter

def _ensure_cbar_end_ticks(cbar, vmin, vmax, decimals=2, bold=True, keep_existing=True):
    """Guarantee first/last ticks show vmin/vmax with numeric labels."""
    ticks = list(cbar.get_ticks()) if keep_existing else []
    # Keep only interior ticks, then add endpoints
    interior = [t for t in ticks if (t > vmin + 1e-9 and t < vmax - 1e-9)]
    tick_list = [vmin] + interior + [vmax]
    cbar.set_ticks(tick_list)

    # Format: e.g., 0.50
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))
    # Bold tick labels if you want
    if bold:
        for lbl in (cbar.ax.get_yticklabels() if cbar.orientation == "vertical"
                    else cbar.ax.get_xticklabels()):
            lbl.set_fontweight("bold")


def _shorten(s: str, max_chars: int = 18) -> str:
    return textwrap.shorten(str(s), width=max_chars, placeholder="…", break_long_words=False)

def _label_colorbar_ends(cbar, orientation="vertical", bold=True, fontsize=12, offset=0.04):
    ax = cbar.ax
    kw = {"fontsize": fontsize, "fontweight": "bold" if bold else None,
          "transform": ax.transAxes, "clip_on": False}
    if orientation == "vertical":
        ax.text(0.5, 1.0 + offset, "max", ha="center", va="bottom", **kw)
        ax.text(0.5, 0.0 - offset, "min", ha="center", va="top", **kw)
    else:
        ax.text(0.0 - offset, 0.5, "min", ha="right", va="center", **kw)
        ax.text(1.0 + offset, 0.5, "max", ha="left", va="center", **kw)

def plot_modalities_tasks_heatmaps_sns(
    aurocs_list: List[np.ndarray],
    features_list: List[np.ndarray],
    modalities: Sequence[str],
    tasks: Sequence[str],
    titles: Sequence[str],
    # appearance
    value_format: str = "{:.2f}",
    max_feature_chars: int = 18,
    cmap_name: str = "rocket_r",
    font_scale: float = 1.25,
    fontsize_ticks: int = 11,
    fontsize_title: int = 15,
    annot_fontsize: int = 11,
    bold: bool = True,
    row_label_fontsize: int = 10,        # <--- control row-label size
    # layout controls
    layout_vertical: bool = True,        # we’ll assume True here (2x1)
    vertical_width_multiplier: float = 4.0,  # <--- make each panel as wide as the previous total 2-across width
    fig_size_per_cell: Tuple[float, float] = (0.9, 0.9),
    cbar_width_ratio: float = 0.04,      # <--- very thin colorbar (as a fraction of panel width)
    cbar_location: str = "right",
    # saving
    save_path: str | None = None,
    save_dpi: int = 1200,
    save_transparent: bool = False,
    save_formats: Tuple[str, ...] = ("pdf", "png"),
):
    #assert len(aurocs_list) ==  and len(features_list) == 2 and len(titles) == 2
    n_modalities, n_tasks = len(modalities), len(tasks)

    # shape checks
    for k in range(len(aurocs_list)):
        A = np.asarray(aurocs_list[k], float)
        F = np.asarray(features_list[k], object)
        if A.shape != (n_modalities, n_tasks):
            raise ValueError(f"AUROC[{k}] shape {A.shape} != {(n_modalities, n_tasks)}")
        if F.shape != (n_modalities, n_tasks):
            raise ValueError(f"Features[{k}] shape {F.shape} != {(n_modalities, n_tasks)}")

    # shared color scale
    all_vals = np.concatenate([np.ravel(a) for a in aurocs_list])
    finite_vals = all_vals[np.isfinite(all_vals)]
    vmin = np.nanmin(finite_vals) if finite_vals.size else 0.0
    vmax = np.nanmax(finite_vals) if finite_vals.size else 1.0
    if np.isclose(vmin, vmax):
        vmin, vmax = 0.0, 1.0
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(cmap_name)

    # seaborn theme
    sns.set_theme(style="white", font_scale=font_scale)

    # --- Figure & GridSpec: make panels very wide + skinny colorbar column ---
    rows, cols = (len(aurocs_list), 1) if layout_vertical else (1, len(aurocs_list))

    # Panel width: if vertical, multiply width by len(aurocs_list) (2 or 3) to mimic the old 2/3-across total width
    panel_w = n_tasks * fig_size_per_cell[0] * (vertical_width_multiplier if layout_vertical else 1.0)
    panel_h = n_modalities * fig_size_per_cell[1]
    # add small margins
    fig_w = panel_w * cols + 0.1
    fig_h = panel_h * rows + 0.1

    fig = plt.figure(figsize=(fig_w, fig_h), constrained_layout=True)
    # 2 columns in the GridSpec: left = all panels, right = slim colorbar
    gs = fig.add_gridspec(nrows=rows, ncols=2, width_ratios=[1.0, cbar_width_ratio], wspace=0, hspace=0.04)

    axes = []
    for r in range(rows):
        ax = fig.add_subplot(gs[r, 0])
        axes.append(ax)
    cax = fig.add_subplot(gs[:, 1])  # shared colorbar axis (very thin)

    # --- Draw heatmaps ---
    mappables = []
    for k, ax in enumerate(axes):
        A = np.asarray(aurocs_list[k], float)
        F = np.asarray(features_list[k], object)

        # build annotation strings: "0.78\nBestFeat"
        annot = np.empty_like(A, dtype=object)
        for i in range(n_modalities):
            for j in range(n_tasks):
                val = A[i, j]
                val_text = "–" if np.isnan(val) else value_format.format(val)
                feat = "" if F[i, j] is None else _shorten(F[i, j], max_feature_chars)
                annot[i, j] = f"{val_text}\n{feat}"

        hm = sns.heatmap(
            A, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax,
            annot=annot, fmt="", annot_kws={"fontsize": annot_fontsize, "fontweight": "bold" if bold else None},
            linewidths=1, linecolor="white", square=False,
            cbar=False
        )
        mappables.append(hm.collections[0])

        # (optional but helpful)
        ax.set_aspect("auto")     # <- make sure the axes uses the full width
        ax.set_anchor("W")        # <- anchor to the left so no centering gap appears

        # ticks & labels
        ax.set_xticks(np.arange(n_tasks) + 0.5)
        ax.set_yticks(np.arange(n_modalities) + 0.5)

        # (a) Column labels only on the BOTTOM subplot
        if k < rows - 1:
            ax.set_xticklabels([])
            ax.tick_params(axis="x", length=0)
        else:
            ax.set_xticklabels(tasks, rotation=45, ha="right", fontsize=fontsize_ticks)
            if bold:
                for t in ax.get_xticklabels():
                    t.set_fontweight("bold")

        # (b) Row labels horizontal
        ax.set_yticklabels(modalities, rotation=0, fontsize=row_label_fontsize)
        if bold:
            for t in ax.get_yticklabels():
                t.set_fontweight("bold")

        # titles
        ax.set_title(titles[k], fontsize=fontsize_title, fontweight="bold" if bold else None, pad=2)

        # improve contrast of annotation text
        for t_idx, txt in enumerate(ax.texts):
            i = t_idx // n_tasks
            j = t_idx % n_tasks
            val = A[i, j]
            if np.isnan(val):
                txt.set_color("black")
            else:
                r, g, b, _ = cmap(norm(val))
                lum = 0.299*r + 0.587*g + 0.114*b
                txt.set_color("black" if lum > 0.6 else "white")

    # --- Shared, ultra-thin colorbar in cax ---
    orientation = "vertical"
    cbar = fig.colorbar(mappables[0], cax=cax, orientation=orientation)
    cbar.set_label("AUROC", rotation=90)
    if bold:
        cbar.ax.yaxis.label.set_fontweight("bold")
        for tick in cbar.ax.get_yticklabels():
            tick.set_fontweight("bold")

    #_label_colorbar_ends(cbar, orientation=orientation, bold=bold, fontsize=20, offset=0.04)
    _ensure_cbar_end_ticks(cbar, vmin=vmin, vmax=vmax, decimals=2, bold=True, keep_existing=True)

    # Save
    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix:
            fig.savefig(p, dpi=save_dpi, bbox_inches="tight", pad_inches=0.02, transparent=save_transparent)
        else:
            for ext in save_formats:
                fig.savefig(p.with_suffix(f".{ext}"), dpi=save_dpi, bbox_inches="tight",
                            pad_inches=0.02, transparent=save_transparent)

    return fig, np.array(axes)




# def _shorten(s: str, max_chars: int = 18) -> str:
#     return textwrap.shorten(str(s), width=max_chars, placeholder="…", break_long_words=False)

# def plot_modalities_tasks_heatmaps_sns(
#     aurocs_list: List[np.ndarray],
#     features_list: List[np.ndarray],
#     modalities: Sequence[str],
#     tasks: Sequence[str],
#     titles: Sequence[str],
#     value_format: str = "{:.2f}",
#     max_feature_chars: int = 18,
#     cmap_name: str = "mako",             # nice print-friendly Seaborn palette; try "rocket_r" too
#     fig_size_per_cell: Tuple[float, float] = (0.9, 0.9),
#     fontsize_ticks: int = 10,
#     fontsize_title: int = 14,
#     annot_fontsize: int = 10,
#     # saving
#     save_path: str | None = None,        # path without extension saves multiple formats
#     save_dpi: int = 600,
#     save_transparent: bool = False,
#     save_formats: Tuple[str, ...] = ("pdf", "png"),
# ):
#     assert len(aurocs_list) == 2 and len(features_list) == 2 and len(titles) == 2
#     n_modalities, n_tasks = len(modalities), len(tasks)

#     # shape checks
#     for k in range(2):
#         A = np.asarray(aurocs_list[k], float)
#         F = np.asarray(features_list[k], object)
#         if A.shape != (n_modalities, n_tasks):
#             raise ValueError(f"AUROC[{k}] shape {A.shape} != {(n_modalities, n_tasks)}")
#         if F.shape != (n_modalities, n_tasks):
#             raise ValueError(f"Features[{k}] shape {F.shape} != {(n_modalities, n_tasks)}")

#     # shared color scale
#     all_vals = np.concatenate([np.ravel(a) for a in aurocs_list])
#     finite_vals = all_vals[np.isfinite(all_vals)]
#     vmin = np.nanmin(finite_vals) if finite_vals.size else 0.0
#     vmax = np.nanmax(finite_vals) if finite_vals.size else 1.0
#     if np.isclose(vmin, vmax):
#         vmin, vmax = 0.0, 1.0
#     norm = Normalize(vmin=vmin, vmax=vmax)
#     cmap = plt.get_cmap(cmap_name)

#     # figure size
#     fig_w = n_tasks * fig_size_per_cell[0] * 2 + 2.0
#     fig_h = n_modalities * fig_size_per_cell[1] + 1.0
#     fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h), constrained_layout=True)

#     mappables = []
#     for k, ax in enumerate(axes):
#         A = np.asarray(aurocs_list[k], float)
#         F = np.asarray(features_list[k], object)

#         # build annotation strings: "0.78\nBestFeat"
#         annot = np.empty_like(A, dtype=object)
#         for i in range(n_modalities):
#             for j in range(n_tasks):
#                 val = A[i, j]
#                 val_text = "–" if np.isnan(val) else value_format.format(val)
#                 feat = "" if F[i, j] is None else _shorten(F[i, j], max_feature_chars)
#                 annot[i, j] = f"{val_text}\n{feat}"

#         # only first plot gets colorbar; we add a shared one later for crisp control
#         hm = sns.heatmap(
#             A, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax,
#             annot=annot, fmt="", annot_kws={"fontsize": annot_fontsize},
#             linewidths=1, linecolor="white", square=True,
#             cbar=False
#         )
#         mappables.append(hm.collections[0])

#         ax.set_xticks(np.arange(n_tasks) + 0.5)
#         ax.set_yticks(np.arange(n_modalities) + 0.5)
#         ax.set_xticklabels(tasks, rotation=45, ha="right", fontsize=fontsize_ticks)
#         ax.set_yticklabels(modalities, fontsize=fontsize_ticks)
#         ax.set_title(titles[k], fontsize=fontsize_title, pad=8)

#         # Improve contrast of annotation text based on background luminance
#         # (texts are in row-major order)
#         for t_idx, txt in enumerate(ax.texts):
#             i = t_idx // n_tasks
#             j = t_idx % n_tasks
#             val = A[i, j]
#             if np.isnan(val):
#                 txt.set_color("black")
#             else:
#                 r, g, b, _ = cmap(norm(val))
#                 lum = 0.299*r + 0.587*g + 0.114*b
#                 txt.set_color("black" if lum > 0.6 else "white")

#     # Shared colorbar
#     cbar = fig.colorbar(mappables[0], ax=axes.ravel().tolist(), location="right", shrink=0.9, pad=0.02)
#     cbar.set_label("AUROC", rotation=90)

#     # Save (vector + raster)
#     if save_path is not None:
#         p = Path(save_path)
#         p.parent.mkdir(parents=True, exist_ok=True)
#         if p.suffix:
#             fig.savefig(p, dpi=save_dpi, bbox_inches="tight", pad_inches=0.02, transparent=save_transparent)
#         else:
#             for ext in save_formats:
#                 fig.savefig(p.with_suffix(f".{ext}"), dpi=save_dpi, bbox_inches="tight",
#                             pad_inches=0.02, transparent=save_transparent)

#     return fig, axes
