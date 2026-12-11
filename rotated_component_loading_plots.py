"""
Figure 4A: varimax-rotated component (RC) loadings. For each stage, one
bar chart per RC and one diverging lollipop chart of the seven features
with the largest absolute loading on each RC.

Input:  RESULTS_DIR/shap/<stage>/rotate/cluster_phenotypes_rc.xlsx (varimax_rotation.py)
Output: plots in the same folder
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import config

# --- Paths ---

def clean_label(s):
    s = str(s).replace("_", " ")
    return s[:1].upper() + s[1:]

for dom in config.STAGES:
    OUTPUT_DIR = config.stage_dir("shap", os.path.join(dom, "rotate"))
    ROTATED_LOADINGS_PATH = os.path.join(OUTPUT_DIR, "cluster_phenotypes_rc.xlsx")

    # =====================================================================
    # Load rotated loadings (produced by the varimax rotation script)
    # =====================================================================
    rotated_df = pd.read_excel(ROTATED_LOADINGS_PATH, sheet_name="rotated_loadings")

    feature_col = rotated_df.columns[0]
    rc_names = list(rotated_df.columns[1:])   # e.g. ['RC1','RC2','RC3','RC4']

    feature_cols = rotated_df[feature_col].values
    L = rotated_df[rc_names].values          # (n_features, n_rcs)

    # Optional: human-readable names for each RC, once you've named them
    # from the top-loading features. Leave as None to just use "RC1" etc.
    RC_LABELS = None
    # Example:
    # RC_LABELS = {
    #     "RC1": "Complexity/Discontinuity Variability",
    #     "RC2": "Background Slowing",
    # }

    # ── RC LOADING BAR CHARTS — one figure per rotated component ────────────────
    print("\nGenerating RC loading bar charts...")

    for j, rcname in enumerate(rc_names):
        comp_loadings = L[:, j]   # (n_features,) loadings for this rotated component

        # Sort by loading value ascending for horizontal bar plot
        sort_idx     = np.argsort(comp_loadings)
        feats_sorted = [feature_cols[i] for i in sort_idx]
        loads_sorted = comp_loadings[sort_idx]

        colors = ["#EE1313" if v > 0 else "#1313E3" for v in loads_sorted]

        fig, ax = plt.subplots(figsize=(10, max(6, len(feature_cols) * 0.28 + 2)))

        bars = ax.barh(
            feats_sorted, loads_sorted,
            color=colors, edgecolor="white", linewidth=0.5, height=0.7,
        )

        display_name = RC_LABELS[rcname] if RC_LABELS and rcname in RC_LABELS else rcname

        ax.set_xlabel("Loading", fontsize=15)
        ax.set_title(
            f"{display_name}",
            fontsize=15, fontweight="bold",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(
            handles=[
                Patch(color="#EE1313", label="Positive loading"),
                Patch(color="#1313E3", label="Negative loading"),
            ],
            fontsize=9, loc="lower right", framealpha=0.85,
        )

        fig.tight_layout()
        load_path = os.path.join(OUTPUT_DIR, f"{rcname}_loadings.png")
        plt.savefig(load_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved -> {load_path}")

    # ── RC LOADING DIVERGING LOLLIPOP CHARTS — one figure per rotated component ──
    print("\nGenerating RC loading lollipop charts...")

    TOP_N = 7

    LOLLIPOP_COLOR = "#3E69AE"

    max_n = TOP_N if TOP_N is not None else L.shape[0]
    FIGSIZE = (10, max(6, max_n * 0.3 + 2))

    # Fixed axes position in figure-relative coords (left, bottom, width, height)
    # Leave enough left margin for the longest label across ALL components.
    AXES_RECT = [0.40, 0.10, 0.35, 0.45]

    for j, rcname in enumerate(rc_names):
        comp_loadings = L[:, j]
        base_color = LOLLIPOP_COLOR

        abs_order = np.argsort(-np.abs(comp_loadings))
        if TOP_N is not None:
            abs_order = abs_order[:TOP_N]

        sel_feats = feature_cols[abs_order]
        sel_loads = comp_loadings[abs_order]

        signed_order = np.argsort(-sel_loads)
        feats_sorted = sel_feats[signed_order]
        loads_sorted = sel_loads[signed_order]

        colors = [base_color] * len(loads_sorted)

        n = len(loads_sorted)
        y_pos = np.arange(n)[::-1]

        fig = plt.figure(figsize=FIGSIZE)
        ax = fig.add_axes(AXES_RECT)  # fixed position/size, same for every component

        for y, v, c in zip(y_pos, loads_sorted, colors):
            ax.hlines(y=y, xmin=0, xmax=v, color=c, linewidth=2, zorder=1)

        ax.scatter(loads_sorted, y_pos, color=colors, s=80, edgecolor="white",
                linewidth=0.8, zorder=2)

        ax.set_yticks(y_pos)
        ytick_labels = [clean_label(f) for f in feats_sorted]
        ax.set_yticklabels(ytick_labels)
        ax.axvline(0, color="black", linewidth=0.8, zorder=0)

        max_abs = np.max(np.abs(loads_sorted))
        pad = max_abs * 0.15
        ax.set_xlim(-(max_abs + pad), max_abs + pad)

        display_name = RC_LABELS[rcname] if RC_LABELS and rcname in RC_LABELS else rcname

        ax.set_xlabel("Loading", fontsize=13)
        ax.set_title(f"{display_name}", fontsize=15, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis='x', labelsize=12, pad=1)
        ax.tick_params(axis='y', labelsize=10, pad=2)

        load_path = os.path.join(OUTPUT_DIR, f"{rcname}_loadings_lollipop.png")
        # No bbox_inches="tight" here — that's what was cropping to label width.
        plt.savefig(load_path, dpi=300)
        plt.close()
        print(f"  Saved -> {load_path}")
