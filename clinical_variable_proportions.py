"""
Figure 2B-G: prevalence (%) of each binary clinical / EEG-report variable
in each final cluster, with 95% Wilson score confidence intervals. These
variables were not used to derive the clusters.

Clusters are the final-stage (spec+info+temp) Leiden labels numbered by
favorable-outcome rate (config.ordered_cluster_labels).

Input:  config.CLINICAL_FILE, one row per patient: IDs + 0/1 indicator columns
        (a Cluster_Leiden column, if present, is ignored);
        RESULTS_DIR/grid_search/spec+info+temp/final_cluster_assignments.xlsx
Output: RESULTS_DIR/clinical/<variable>_by_cluster.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import proportion_confint

import config

# --- Paths ---
INPUT_PATH  = config.CLINICAL_FILE
OUTPUT_DIR  = config.stage_dir("clinical")

ID_COL      = "IDs"
CLUSTER_COL = "Cluster_Leiden"
FINAL_STAGE = "spec+info+temp"

# --- Load data: clinical variables + final cluster labels from the pipeline ---
clin = pd.read_excel(INPUT_PATH, sheet_name=0)
clin = clin.drop(columns=[c for c in (CLUSTER_COL, "cluster") if c in clin.columns])
labels = config.ordered_cluster_labels(FINAL_STAGE)[[ID_COL, "cluster"]].rename(columns={"cluster": CLUSTER_COL})
df = clin.merge(labels, on=ID_COL, how="inner", validate="one_to_one")

# All columns except ID and cluster are treated as binary clinical variables
clinical_vars = [c for c in df.columns if c not in (ID_COL, CLUSTER_COL)]

clusters = sorted(df[CLUSTER_COL].dropna().unique())
n_clusters = len(clusters)

DOT_COLOR = "#3F7FD3"   # single color, matches your lollipop style

# ── Generate one figure per clinical variable ────────────────────────────
for var in clinical_vars:

    pct_list, lo_list, hi_list, n_list = [], [], [], []

    for cl in clusters:
        sub = df.loc[df[CLUSTER_COL] == cl, var].dropna()
        n = len(sub)
        k = int(sub.sum())  # number with variable present (==1)

        pct = (k / n * 100) if n > 0 else np.nan

        if n > 0:
            ci_low, ci_high = proportion_confint(k, n, alpha=0.05, method="wilson")
            ci_low *= 100
            ci_high *= 100
        else:
            ci_low, ci_high = np.nan, np.nan

        pct_list.append(pct)
        lo_list.append(ci_low)
        hi_list.append(ci_high)
        n_list.append(n)

    pct_arr = np.array(pct_list)
    lo_arr  = np.array(lo_list)
    hi_arr  = np.array(hi_list)
    n_arr   = np.array(n_list)

    # Error bar half-widths (distance from point estimate to CI bound)
    err_low  = pct_arr - lo_arr
    err_high = hi_arr - pct_arr

    # Order clusters numerically (0, 1, 2, ...) and invert the axis so
    # cluster 0 appears at the top and the highest cluster is at the bottom
    order = np.argsort(clusters)
    clusters_sorted = [str(int(clusters[i])) for i in order]
    pct_sorted       = pct_arr[order]
    err_low_sorted   = err_low[order]
    err_high_sorted  = err_high[order]
    n_sorted         = n_arr[order]

    y_pos = np.arange(n_clusters)

    fig, ax = plt.subplots(figsize=(4.5, 3))

    # Point estimates with asymmetric Wilson CI error bars (no stems)
    ax.errorbar(
        pct_sorted, y_pos,
        xerr=[err_low_sorted, err_high_sorted],
        fmt="o", color=DOT_COLOR, ecolor=DOT_COLOR,
        elinewidth=1.5, capsize=4, markersize=8,
        markeredgecolor="white", markeredgewidth=0.8,
        zorder=2,
    )
    # Percentage label directly above each dot
    for x, y in zip(pct_sorted, y_pos):
        if np.isnan(x):
            continue
        ax.annotate(
            f"{x:.1f}%",
            xy=(x, y),
            xytext=(0, 6),              # 6 points above the dot
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=9, fontweight="bold",
            color="black",
            zorder=3,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"C{c} (n={int(n)})" for c, n in zip(clusters_sorted, n_sorted)],
        fontsize=10,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Patients (%) with 95% CI", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.4, alpha=0.4)
    ax.set_xlim(-8, 108)
    ax.set_xticks(range(0, 101, 20))

    fig.tight_layout()

    safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in str(var))
    out_path = os.path.join(OUTPUT_DIR, f"{safe_name}_by_cluster.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out_path}")

print(f"\nDone. Generated {len(clinical_vars)} figures in {OUTPUT_DIR}")
