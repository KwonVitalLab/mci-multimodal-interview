import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from pathlib import Path
from matplotlib.font_manager import FontProperties
LEGEND_BOLD = FontProperties(weight="bold")

# === Style ===
BOLD_RC = {
    "font.weight": "bold",      # everything uses bold by default
    "axes.labelweight": "bold", # x/y labels
    "axes.titleweight": "bold", # titles
    # If you have math in labels/titles, uncomment next line:
    # "mathtext.default": "bf",
}
sns.set_theme(style="whitegrid", font_scale=1.2, rc=BOLD_RC)
mpl.rcParams.update(BOLD_RC)
colors = {"Pre": "#1f77b4", "Post": "#ff7f0e"}  # blue/orange
sensitive_order = ["age_group", "education_group", "sex", "normcog"]

# NEW: pretty names in the same order as sensitive_order
sensitive_display = ["Age", "Education", "Sex", "Clinical \nDiagnosis of MCI"]
SENSITIVE_NAME = dict(zip(sensitive_order, sensitive_display))

# === Helper: plot grouped pre vs post ===
def post_plot_metric(df, metric_base, title, fname, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)

    sub = df[df["metric"].str.contains(metric_base)]
    if sub.empty:
        return
    
    # Reformat for seaborn (long form)
    plot_data = []
    for sens in sub["sensitive"].unique():
        sens_sub = sub[sub["sensitive"] == sens].sort_values("metric")
        for metric, val in zip(sens_sub["metric"], sens_sub["mean"]):
            phase = "Pre" if metric.endswith("_pre") else "Post"
            plot_data.append({"Sensitive": sens, "Phase": phase, "Value": val})
    sub_df = pd.DataFrame(plot_data)

    fig, ax = plt.subplots(figsize=(7,5))
    order = [s for s in sensitive_order if s in sub_df["Sensitive"].unique()]
    sns.barplot(data=sub_df, x="Sensitive", y="Value", hue="Phase",
                palette=colors, dodge=True, ax=ax, edgecolor="black",
                hue_order=["Pre", "Post"], order=order)  # <── Pre first

    ax.set_title(title, fontsize=14, weight="bold")
    ax.set_ylabel("Mean Value")
    ax.set_xticklabels([SENSITIVE_NAME.get(s, s) for s in order])
    ax.set_xlabel("")
    # ax.legend(title="", frameon=False, loc="upper right")
    ax.legend(title="", frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1),
    prop=LEGEND_BOLD,
    title_fontproperties=LEGEND_BOLD)

    ax.set_ylim(0, 1.10)  # fairness metrics are in [0,1]
    plt.tight_layout()
    fig.tight_layout(rect=(0, 0, 0.82, 1))  # leave room on the right
    fig.savefig(out_dir / fname, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved all plots (with Pre bars first) in: {out_dir.resolve()}")

def plot_grid_metric(df, out_dir):

    metric_groups = [
        ("eor_overall", "EOR (Overall)"),
        ("dp_diff", "DP Difference"),
        ("dpr_overall", "DPR (Overall)"),
        ("eor_priv", "EOR (Privileged)"),
        ("dpr_priv", "DPR (Privileged)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    legend_ax = axes[-1]        # use the 6th slot for legend
    legend_ax.axis("off")
    handles_labels = None

    plot_axes = axes[:-1]       # first 5 axes for plots

    for i, (metric_base, title) in enumerate(metric_groups):
        if i >= len(plot_axes):
            break
        ax = plot_axes[i]
        sub = df[df["metric"].str.contains(metric_base)]
        if sub.empty:
            ax.axis("off")
            continue

        plot_data = []
        for sens in sub["sensitive"].unique():
            sens_sub = sub[sub["sensitive"] == sens].sort_values("metric")
            for metric, val in zip(sens_sub["metric"], sens_sub["mean"]):
                phase = "Pre" if metric.endswith("_pre") else "Post"
                plot_data.append({"Sensitive": sens, "Phase": phase, "Value": val})
        sub_df = pd.DataFrame(plot_data)
        order = [s for s in sensitive_order if s in sub_df["Sensitive"].unique()]
        sns.barplot(data=sub_df, x="Sensitive", y="Value", hue="Phase",
                    palette=colors, dodge=True, ax=ax, edgecolor="black",
                    hue_order=["Pre", "Post"], order=order)  # <── Pre first

        ax.set_title(title, fontsize=13, weight="bold")
        ax.set_ylabel("Mean Value")
        ax.set_xticklabels([SENSITIVE_NAME.get(s, s) for s in order])
        ax.set_xlabel("")
        ax.set_ylim(0, 1.10)

        if handles_labels is None:
            handles_labels = ax.get_legend_handles_labels()
        if ax.get_legend():
            ax.get_legend().remove()

    # drop the legend into the empty 6th axis
    if handles_labels:
        h, l = handles_labels
        legend_ax.legend(h, l, title="", frameon=False, loc="center", prop=LEGEND_BOLD, title_fontproperties=LEGEND_BOLD,)

    plt.tight_layout()
    plt.savefig(out_dir / "all_metrics_pre_post.png", dpi=200)
    plt.close(fig)

    print(f"✅ Saved all plots (with Pre bars first) in: {out_dir.resolve()}")


def plot_ci_metric(df, metric_base, title, fname, out_dir, fig_dpi = 1200, legend=True):
    """
    Plot DPR and EOR
    """
    out_dir_95 = Path(out_dir) / "eor_dpr"
    out_dir_95.mkdir(exist_ok=True, parents=True)
    sub = df[df["metric"].str.contains(metric_base)]
    if sub.empty:
        return
    
    # Prepare data
    plot_data = []
    for _, row in sub.iterrows():
        phase = "Pre" if row["metric"].endswith("_pre") else "Post"
        plot_data.append({
            "Sensitive": row["sensitive"],
            "Phase": phase,
            "Value": row["mean"],
            "yerr_low": row["mean"] - row["ci95_low"],
            "yerr_high": row["ci95_high"] - row["mean"]
        })
    sub_df = pd.DataFrame(plot_data)

    # Force categorical order
    sub_df["Sensitive"] = pd.Categorical(sub_df["Sensitive"], categories=sensitive_order, ordered=True)

    fig, ax = plt.subplots(figsize=(7,5))
    order = [s for s in sensitive_order if s in sub_df["Sensitive"].unique()]

    sns.barplot(
        data=sub_df, x="Sensitive", y="Value", hue="Phase",
        palette=colors, dodge=True, ax=ax, edgecolor="black",
        hue_order=["Pre", "Post"], errorbar=None, order=order, legend=legend
    )

    # Add error bars + labels in fixed order
    width = 0.35
    for i, sens in enumerate(sensitive_order):
        for j, phase in enumerate(["Pre", "Post"]):
            row = sub_df[(sub_df["Sensitive"] == sens) & (sub_df["Phase"] == phase)]
            if row.empty:
                continue
            row = row.iloc[0]
            x = i + (j-0.5)*width  # Pre to left, Post to right
            y = row["Value"]
            ax.errorbar(
                x, y,
                yerr=[[row["yerr_low"]],[row["yerr_high"]]],
                fmt="none", ecolor="black", capsize=4, lw=1
            )
            ax.text(
                x, y + row["yerr_high"] + 0.03,
                f"{y:.2f} (±{(row['yerr_high']+row['yerr_low'])/2:.2f})",
                ha="center", va="bottom", fontsize=10, fontweight="bold"
            )
    if title:
        ax.set_title(title, fontsize=14, weight="bold")
    ax.set_ylabel("Mean Value")
    ax.set_xticklabels([SENSITIVE_NAME.get(s, s) for s in order])
    ax.set_ylim(0, 1.10)
    ax.set_xlabel("")
    if legend:
        print(legend)
        ax.legend(title="", frameon=True, loc="upper right", prop=LEGEND_BOLD, title_fontproperties=LEGEND_BOLD)
    # ax.legend(title="", frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1), prop=LEGEND_BOLD,
    # title_fontproperties=LEGEND_BOLD)
    fig.tight_layout(rect=(0, 0, 0.82, 1))  # leave room on the right

    ymax = max(sub_df["Value"] + sub_df["yerr_high"]) * 1.15
    #ax.set_ylim(0, min(1, ymax))

    plt.tight_layout()
    fig.savefig(out_dir_95 / fname, dpi=fig_dpi, bbox_inches="tight")
    plt.close(fig)

# def plot_grid_ci_metric(df, out_dir):
#     out_dir_95 = Path(out_dir) / "cis"
#     out_dir_95.mkdir(exist_ok=True, parents=True)
#     # === Multi-panel ===
#     metric_groups = [
#         ("eor_overall", "EOR (Overall)"),
#         ("dp_diff", "DP Difference"),
#         ("dpr_overall", "DPR (Overall)"),
#         ("eor_priv", "EOR (Privileged)"),
#         ("dpr_priv", "DPR (Privileged)"),
#     ]

#     fig, axes = plt.subplots(2, 3, figsize=(16, 9))
#     axes = axes.flatten()

#     legend_ax = axes[-1]        # use the 6th slot for legend
#     legend_ax.axis("off")
#     handles_labels = None

#     plot_axes = axes[:-1]       # first 5 axes for plots
#     for i, (metric_base, title) in enumerate(metric_groups):
#         if i >= len(axes):
#             break

#         ax = plot_axes[i]
        
#         sub = df[df["metric"].str.contains(metric_base)]
#         if sub.empty:
#             ax.axis("off")
#             continue

#         plot_data = []
#         for _, row in sub.iterrows():
#             phase = "Pre" if row["metric"].endswith("_pre") else "Post"
#             plot_data.append({
#                 "Sensitive": row["sensitive"],
#                 "Phase": phase,
#                 "Value": row["mean"],
#                 "yerr_low": row["mean"] - row["ci95_low"],
#                 "yerr_high": row["ci95_high"] - row["mean"]
#             })
#         sub_df = pd.DataFrame(plot_data)
#         sub_df["Sensitive"] = pd.Categorical(sub_df["Sensitive"], categories=sensitive_order, ordered=True)
#         order = [s for s in sensitive_order if s in sub_df["Sensitive"].unique()]
#         sns.barplot(
#             data=sub_df, x="Sensitive", y="Value", hue="Phase",
#             palette=colors, dodge=True, ax=ax, edgecolor="black",
#             hue_order=["Pre", "Post"], errorbar=None, order=order
#         )

#         width = 0.35
#         for k, sens in enumerate(sensitive_order):
#             for j, phase in enumerate(["Pre", "Post"]):
#                 row = sub_df[(sub_df["Sensitive"] == sens) & (sub_df["Phase"] == phase)]
#                 if row.empty:
#                     continue
#                 row = row.iloc[0]
#                 x = k + (j-0.5)*width
#                 y = row["Value"]
#                 ax.errorbar(
#                     x, y,
#                     yerr=[[row["yerr_low"]],[row["yerr_high"]]],
#                     fmt="none", ecolor="black", capsize=4, lw=1
#                 )
#                 ax.text(
#                     x, y + row["yerr_high"] + 0.03,
#                     f"{y:.2f} (±{(row['yerr_high']+row['yerr_low'])/2:.2f})",
#                     ha="center", va="bottom", fontsize=9
#                 )

#         ax.set_title(title, fontsize=13, weight="bold")
#         ax.set_ylabel("Mean Value")
#         ax.set_xticklabels([SENSITIVE_NAME.get(s, s) for s in order])
#         ax.set_xlabel("")
#         ymax = max(sub_df["Value"] + sub_df["yerr_high"]) * 1.15
#         ax.set_ylim(0, 1.10)
        
#         if handles_labels is None:
#             handles_labels = ax.get_legend_handles_labels()
#         if ax.get_legend():
#             ax.get_legend().remove()


#     # handles, labels = axes[0].get_legend_handles_labels()
#     # fig.legend(handles, labels, title="", frameon=False,
#     #         loc="center left", bbox_to_anchor=(1.01, 0.5))
#     # plt.tight_layout(rect=(0, 0, 0.86, 1))
#     # drop the legend into the empty 6th axis
#     if handles_labels:
#         h, l = handles_labels
#         legend_ax.legend(h, l, title="", frameon=False, loc="center")

#     plt.tight_layout()
#     plt.savefig(out_dir / "all_metrics_pre_post.png", dpi=200, bbox_inches="tight")

#     # plt.tight_layout()
#     # plt.savefig(out_dir_95 / "all_metrics_pre_post.png", dpi=200)
#     plt.close(fig)

#     print(f"✅ Saved all plots with fixed order and ±95% CI error bars in: {out_dir_95.resolve()}")


def plot_grid_ci_metric(df, out_dir):
    from matplotlib.patches import Patch
    out_dir_95 = Path(out_dir) / "cis"
    out_dir_95.mkdir(exist_ok=True, parents=True)

    x_display = globals().get("SENSITIVE_NAME", {})  # <- NEW

    metric_groups = [
        ("eor_overall", "EOR (Overall)"),
        ("dp_diff", "DP Difference"),
        ("dpr_overall", "DPR (Overall)"),
        ("eor_priv", "EOR (Privileged)"),
        ("dpr_priv", "DPR (Privileged)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    # Use last (6th) axis for legend
    legend_ax = axes[-1]
    legend_ax.axis("off")
    plot_axes = axes[:-1]

    # Prebuild legend handles
    legend_handles = [
        Patch(facecolor=colors["Pre"], edgecolor="black", label="Pre"),
        Patch(facecolor=colors["Post"], edgecolor="black", label="Post"),
    ]

    for i, (metric_base, title) in enumerate(metric_groups):
        if i >= len(plot_axes):
            break
        ax = plot_axes[i]

        sub = df[df["metric"].str.contains(metric_base)]
        if sub.empty:
            ax.axis("off")
            continue

        # Prepare tidy data with CI parts
        plot_data = []
        for _, row in sub.iterrows():
            phase = "Pre" if row["metric"].endswith("_pre") else "Post"
            plot_data.append({
                "Sensitive": row["sensitive"],
                "Phase": phase,
                "Value": row["mean"],
                "yerr_low": row["mean"] - row["ci95_low"],
                "yerr_high": row["ci95_high"] - row["mean"],
            })
        sub_df = pd.DataFrame(plot_data)

        # Enforce a stable order and pivot for robust indexing
        order = [s for s in sensitive_order if s in sub_df["Sensitive"].unique()]
        if not order:  # fallback if nothing intersects
            order = sorted(sub_df["Sensitive"].unique())

        mean_p = sub_df.pivot(index="Sensitive", columns="Phase", values="Value").reindex(order)
        lo_p   = sub_df.pivot(index="Sensitive", columns="Phase", values="yerr_low").reindex(order)
        hi_p   = sub_df.pivot(index="Sensitive", columns="Phase", values="yerr_high").reindex(order)

        xs = np.arange(len(order))
        pretty_labels = [x_display.get(s, s) for s in order]   # <- NEW

        bar_width = 0.38
        sep = 0.42  # center-to-center offset between the two hues
        offsets = {"Pre": -sep/2, "Post": +sep/2}

        # Draw bars + CIs (matplotlib so positions are exact)
        for phase in ("Pre", "Post"):
            vals = mean_p.get(phase)
            if vals is None:
                continue
            lo = lo_p.get(phase)
            hi = hi_p.get(phase)

            xpos = xs + offsets[phase]
            ax.bar(
                xpos, vals, width=bar_width,
                label=phase, color=colors[phase],
                edgecolor="black", linewidth=0.6, zorder=2
            )

            if lo is not None and hi is not None:
                yerr = np.vstack([lo, hi])
                ax.errorbar(
                    xpos, vals, yerr=yerr,
                    fmt="none", ecolor="black", capsize=4, lw=1, zorder=3
                )

                # Optional: compact value labels, clamped inside [0,1]
                ci_half = (lo + hi) / 2.0
                for xi, yi, ch, up in zip(xpos, vals, ci_half, vals + hi):
                    if pd.isna(yi):
                        continue
                    y_text = min(0.98, float(up) + 0.02)  # avoid clipping with ylim=[0,1]
                    ax.text(xi, y_text, f"{yi:.2f} (±{float(ch):.2f})",
                            ha="center", va="bottom", fontsize=9, fontweight="bold")

        ax.set_xticks(xs)
        ax.set_xticklabels(pretty_labels, rotation=0, ha="right")
        ax.set_title(title, fontsize=13, weight="bold")
        ax.set_ylabel("Mean Value")
        ax.set_xlabel("")
        ax.set_ylim(0, 1)  # <- fixed 0..1 across all grids

        # No per-axis legend
        if ax.get_legend():
            ax.get_legend().remove()

    # Put legend into the empty 6th slot
    legend_ax.legend(legend_handles, ["Pre", "Post"], title="", frameon=False, loc="center", prop=LEGEND_BOLD,
    title_fontproperties=LEGEND_BOLD)

    plt.tight_layout()
    plt.savefig(out_dir_95 / "all_metrics_pre_post.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved CI grid with legend in 6th slot: { (out_dir_95 / 'all_metrics_pre_post.png').resolve() }")




########## PLOTTING AUROC/F1-Score
import numpy as np

def _prepare_long(df_summ: pd.DataFrame, prefer_source: str = "per-iteration") -> pd.DataFrame:
    """
    Normalize df_summ into long form with columns:
    ['sensitive','group','metric_base','phase','mean','lo','hi','n','source'].
    """
    # Pick the preferred source if present; otherwise fall back to whatever exists.
    if "source" in df_summ.columns and (df_summ["source"] == prefer_source).any():
        dfx = df_summ[df_summ["source"] == prefer_source].copy()
    else:
        dfx = df_summ.copy()

    # Keep only AUROC/F1 metrics (pre & post)
    keep = dfx["metric"].isin(["auroc_pre","auroc_post","f1_pre","f1_post"])
    dfx = dfx.loc[keep].copy()
    if dfx.empty:
        raise ValueError("No AUROC/F1 metrics found in df_summ (expected auroc_*/f1_*).")

    # Parse metric → base + phase
    def _split_metric(m):
        base = "AUROC" if m.startswith("auroc") else "F1"
        phase = "Pre" if m.endswith("_pre") else "Post"
        return pd.Series([base, phase], index=["metric_base","phase"])

    dfx[["metric_base","phase"]] = dfx["metric"].apply(_split_metric)
    dfx.rename(columns={"ci95_low":"lo","ci95_high":"hi"}, inplace=True)

    # Clean + order columns
    cols = ["sensitive","group","metric_base","phase","mean","lo","hi","n"]
    if "source" in dfx.columns:
        cols.append("source")
    dfx = dfx[cols].copy()

    # Drop NaNs in mean
    dfx = dfx[~dfx["mean"].isna()].copy()
    return dfx

def _bar_with_ci(
    ax, df, x_order, hue_order=("Pre","Post"),
    width=0.32,                 # narrower bars
    rotate=15, ylabel="", title="",
    show_values=True, decimals=2,
    x_display=None,             # NEW: pretty names map/list
    hue_gap=1.15,               # NEW: more gap between Pre/Post
    legend = True
):
    import numpy as np
    # print(legend, title)
    annot_fontsize = 10
    headroom = 0.08

    # positions
    xcats = list(x_order if x_order is not None else df["x"].unique())
    xs = np.arange(len(xcats))

    # symmetric offsets for hues with extra gap
    offsets = {}
    for idx, h in enumerate(hue_order):
        offsets[h] = (idx - (len(hue_order)-1)/2) * (width * hue_gap)

    max_hi_seen = -np.inf

    for idx_h, h in enumerate(hue_order):
        sub = df[df["phase"] == h].copy()
        sub["xpos"] = sub["x"].map({c: i for i, c in enumerate(xcats)}).astype(float)

        xpos = sub["xpos"].to_numpy() + offsets[h]
        y    = sub["mean"].to_numpy()
        lo   = sub["lo"].to_numpy()
        hi   = sub["hi"].to_numpy()

        yerr = np.vstack([y - lo, hi - y])

        bars = ax.bar(
            xpos, y, width=width, label=h,
            color=colors[h], edgecolor="black", linewidth=0.6, zorder=2
        )
        ax.errorbar(xpos, y, yerr=yerr, fmt="none", capsize=4, linewidth=1.1,
                    color="black", zorder=3)

        max_hi_seen = max(max_hi_seen, np.nanmax(hi))

        if show_values:
            # Stagger annotation heights per hue to avoid overlap
            base_offset = 6 if idx_h == 0 else 18  # Pre lower, Post higher
            for xi, yi, lo_i, hi_i in zip(xpos, y, y - lo, hi - y):
                if not np.isfinite(yi):
                    continue
                ci_half = (lo_i + hi_i) / 2.0
                y_anchor = yi + hi_i
                ax.annotate(
                    f"{yi:.{decimals}f} ± {ci_half:.{decimals}f}",
                    xy=(xi, y_anchor), xycoords="data",
                    xytext=(0, base_offset), textcoords="offset points",
                    ha="center", va="bottom",
                    fontsize=annot_fontsize,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                              edgecolor="none", alpha=0.75),
                    zorder=4, clip_on=False,
                    fontweight="bold"
                )

    ax.set_xticks(xs)
    if isinstance(x_display, dict):
        labels = [x_display.get(c, c) for c in xcats]
    elif isinstance(x_display, (list, tuple)) and len(x_display) == len(xcats):
        labels = list(x_display)
    else:
        labels = xcats
    ax.set_xticklabels(labels, rotation=rotate, ha="center")

    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if legend:
        ax.legend(frameon=False)
    ax.margins(x=0.03, y=0.05)


def plot_prepost_by_attribute(
    df_summ: pd.DataFrame,
    metrics = ("F1",),
    prefer_source: str = "per-iteration",
    legend=True,
    title = True
):
    """
    Uses group=='OVERALL'. One subplot per metric (AUROC, F1).
    """
    dfl = _prepare_long(df_summ, prefer_source=prefer_source)
    dfa = dfl[dfl["group"] == "OVERALL"].copy()
    if dfa.empty:
        raise ValueError("No OVERALL rows found. Ensure df_summ contains group=='OVERALL' for attribute-level plotting.")

    # Limit to requested metrics
    dfa = dfa[dfa["metric_base"].isin(metrics)].copy()

    # order + pretty names
    order = [s for s in sensitive_order if s in dfa["sensitive"].unique()] \
            if sensitive_order else sorted(dfa["sensitive"].unique())

    # Prepare x column
    dfa["x"] = dfa["sensitive"]

    # dynamic width so bars/labels don't collide
    ncols = len(metrics)
    fig_w = max(8.0, 1.4 * len(order) + 3)   # <-- wider figure
    fig, axes = plt.subplots(1, ncols, figsize=(fig_w, 5.2), sharey=False)
    if ncols == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        sub = dfa[(dfa["metric_base"] == metric) & (dfa["sensitive"].isin(order))].copy()

        _bar_with_ci(
            ax,
            df=sub,
            x_order=order,
            hue_order=("Pre","Post"),
            width=0.32,                # narrower bars
            rotate=0,
            ylabel=f"{metric} Score",
            title=f"{metric} Score" if title else None,
            x_display=SENSITIVE_NAME,  # <-- pretty names
            hue_gap=1.18,              # a tad more separation
            legend = legend
        )

        ax.set_ylim(0, 1)

        if legend:
            ax.legend(title="", frameon=False, loc="upper right", prop=LEGEND_BOLD, title_fontproperties=LEGEND_BOLD)
        # legend outside
        # if ax.get_legend():
        #     ax.legend(title="", frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))

    # leave space on the right for legend; extra bottom for long x labels
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    return fig, axes

def plot_prepost_by_group(
    df_summ: pd.DataFrame,
    metrics = ("AUROC","F1"),
    prefer_source: str = "per-iteration",
    max_cols: int = 2,
):
    """
    Per-group bars (exclude OVERALL), faceted by sensitive attribute.
    Each facet shows Pre/Post for all groups of that attribute, for both metrics.
    Returns a dict: {(metric, sensitive): (fig, ax)} for flexibility.
    """
    dfl = _prepare_long(df_summ, prefer_source=prefer_source)
    dfg = dfl[dfl["group"].astype(str) != "OVERALL"].copy()
    if dfg.empty:
        raise ValueError("No group-specific rows found (group!='OVERALL').")

    results = {}
    # Order attributes
    if sensitive_order:
        sens_list = [s for s in sensitive_order if s in dfg["sensitive"].unique()]
    else:
        sens_list = sorted(dfg["sensitive"].unique())

    for metric in metrics:
        for sens in sens_list:
            sub = dfg[(dfg["sensitive"] == sens) & (dfg["metric_base"] == metric)].copy()
            if sub.empty:
                continue

            # Order groups as they appear (or alphabetical)
            group_order = sorted(sub["group"].unique())

            # Build figure
            fig, ax = plt.subplots(1, 1, figsize=(max(6.5, 1.6*len(group_order)), 4.8))
            sub["x"] = sub["group"]

            _bar_with_ci(
                ax,
                df=sub,
                x_order=group_order,
                hue_order=("Pre","Post"),
                width=0.38,
                rotate=25,
                ylabel=metric,
                title=f"{metric}: {sens} groups (Pre vs Post)",
            )

            if metric in ("AUROC","F1"):
                ax.set_ylim(0.0, 1.10)

            fig.tight_layout()
            results[(metric, sens)] = (fig, ax)

    return results

from pathlib import Path
import re
import matplotlib.pyplot as plt

def _slug(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(s)).strip('_')

def save_metrics_plots(
    df_summ,
    out_dir,
    prefer_source="per-iteration",
    dpi=1200,
    formats=("png","pdf","svg"),
    per_group=True,
    fname = None,
    legend = True,
    title = True
):
    """
    Saves:
      - group_prepost_{metric}_{sensitive}.{ext}: one per (metric, attribute)
    Returns a dict of saved filepaths.
    """
    out_dir = Path(out_dir)
    # metrics_dir = out_dir / "metrics"
    metrics_dir = out_dir / "dp"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    saved = {"attribute": [], "groups": []}

    # --- Attribute-level (OVERALL) figure with AUROC & F1 side-by-side
    fig_attr, _ = plot_prepost_by_attribute(
        df_summ,
        metrics=("F1",),
        prefer_source=prefer_source,
        legend = legend,
        title = title
    )
    for ext in formats:
        if fname:
            fpath = metrics_dir / f"{fname}_attr_prepost_F1.{ext}"
        else:
            fpath = metrics_dir / f"attr_prepost_F1.{ext}"
        fig_attr.savefig(fpath, bbox_inches="tight", dpi=dpi)
        saved["attribute"].append(str(fpath))
    plt.close(fig_attr)

    # --- Group-level figures (one per (metric, attribute))
    if per_group:
        plots = plot_prepost_by_group(
            df_summ,
            metrics=("F1",),
            prefer_source=prefer_source,
        )
        for (metric, sens), (fig, _ax) in plots.items():
            base = f"group_prepost_{_slug(metric)}_{_slug(sens)}"
            for ext in formats:
                fpath = metrics_dir / f"{base}.{ext}"
                fig.savefig(fpath, bbox_inches="tight", dpi=dpi)
                saved["groups"].append(str(fpath))
            plt.close(fig)

    return saved
