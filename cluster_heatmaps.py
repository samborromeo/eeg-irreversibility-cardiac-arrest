"""
Figure 2A (final stage) and Figure S1 (earlier stages): heatmaps of
cluster-mean, subject-level z-scored EEG features, with Kruskal-Wallis
tests across clusters and pairwise Mann-Whitney U tests (BH-FDR).

Clusters are the final Leiden labels of each stage, numbered C0, C1, ... in
descending order of favorable-outcome rate (config.ordered_cluster_labels).
The imputer is a no-op here because the features are complete.

Input:  config.FEATURE_WORKBOOK; RESULTS_DIR/grid_search/<stage>/final_cluster_assignments.xlsx
Output: RESULTS_DIR/figures/heatmap/<stage>.png and <stage>_significance_testing.xlsx
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from scipy.stats import kruskal
from itertools import combinations
from statsmodels.stats.multitest import multipletests

import config

SHEETS = config.STAGES

for sheet in SHEETS:
    stage_df = config.load_stage(sheet)
    feature_cols = config.feature_columns(stage_df)
    labels = config.ordered_cluster_labels(sheet)[["IDs", "cluster"]]
    df = stage_df[["IDs"] + feature_cols].merge(labels, on="IDs", how="inner", validate="one_to_one")
    df = df.drop(columns="IDs")
    OUTPUT_DIR = config.stage_dir("figures", "heatmap")

    imputer = IterativeImputer(max_iter=10, random_state=42, initial_strategy="mean")
    df[feature_cols] = imputer.fit_transform(df[feature_cols])
    df[feature_cols] = (df[feature_cols] - df[feature_cols].mean()) / df[feature_cols].std()

    heatmap_data = df.groupby("cluster")[feature_cols].mean()
    cluster_sizes = df.groupby("cluster").size()

    plt.figure(figsize=(13, 5))
    ax = sns.heatmap(
        heatmap_data,
        annot=False,
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Mean subject-level z-score",
            "shrink": 1,      # length: 60% of the default height
            "aspect": 25,       # higher = thinner bar (default is 20)
            "pad": 0.01,        # gap between heatmap and colorbar
        },
        vmin=-1.5,
        vmax=1.5
    )

    ylabels = [f"C{int(c)} (n={cluster_sizes[c]})" for c in heatmap_data.index]

    xlabels = [c.replace("_", " ") for c in heatmap_data.columns]
    ax.set_xticklabels(xlabels, rotation=45, ha="right", fontsize=8, fontweight="bold")
    ax.set_yticklabels(ylabels, rotation=0, fontsize=10, fontweight="bold")
    cbar = ax.collections[0].colorbar
    cbar.set_label("Mean subject-level z-score", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, sheet +'.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # ── Significance testing ──────────────────────────────────────────────────────

    clusters = sorted(df["cluster"].unique())

    # -- Kruskal-Wallis (overall, all clusters) -----------------------------------
    kw_rows = []
    for feat in feature_cols:
        groups = [df.loc[df["cluster"] == c, feat].dropna().values for c in clusters]
        # need at least 2 groups with data
        groups = [g for g in groups if len(g) > 0]
        if len(groups) >= 2:
            stat, p = kruskal(*groups)
        else:
            stat, p = float("nan"), float("nan")
        kw_rows.append({"Feature": feat, "H_statistic": stat, "p_value": p})

    kw_df = pd.DataFrame(kw_rows).sort_values("p_value")
    kw_df["significant"] = kw_df["p_value"] < 0.05

    # -- Pairwise Mann-Whitney per feature per cluster pair -----------------------
    from scipy.stats import mannwhitneyu

    pair_rows = []
    for c1, c2 in combinations(clusters, 2):
        for feat in feature_cols:
            g1 = df.loc[df["cluster"] == c1, feat].dropna().values
            g2 = df.loc[df["cluster"] == c2, feat].dropna().values
            if len(g1) > 0 and len(g2) > 0:
                stat, p = mannwhitneyu(g1, g2, alternative="two-sided")
            else:
                stat, p = float("nan"), float("nan")
            pair_rows.append({
                "Feature":      feat,
                "Cluster_A":    c1,
                "Cluster_B":    c2,
                "U_statistic":  stat,
                "p_value":      p,
                "significant":  p < 0.05
            })

    pair_df = pd.DataFrame(pair_rows).sort_values(["Feature", "p_value"])
    kw_pvals = kw_df["p_value"].values
    reject, pvals_corrected, _, _ = multipletests(kw_pvals, method="fdr_bh")
    kw_df["p_value_fdr"] = pvals_corrected
    kw_df["significant_fdr"] = reject

    # -- FDR correction on pairwise Mann-Whitney ----------------------------------
    # Correct within each cluster pair separately (more conservative than global)
    pair_df["p_value_fdr"] = float("nan")
    pair_df["significant_fdr"] = False

    for (c1, c2), group_idx in pair_df.groupby(["Cluster_A", "Cluster_B"]).groups.items():
        pvals = pair_df.loc[group_idx, "p_value"].values
        reject, pvals_corrected, _, _ = multipletests(pvals, method="fdr_bh")
        pair_df.loc[group_idx, "p_value_fdr"] = pvals_corrected
        pair_df.loc[group_idx, "significant_fdr"] = reject
    # -- Per-cluster descriptive stats --------------------------------------------
    desc_rows = []
    for c in clusters:
        sub = df[df["cluster"] == c][feature_cols]
        stats = sub.describe().T  # index = features
        stats.insert(0, "Cluster", c)
        desc_rows.append(stats)

    desc_df = pd.concat(desc_rows).reset_index().rename(columns={"index": "Feature"})

    # -- Export to Excel ----------------------------------------------------------
    excel_path = os.path.join(OUTPUT_DIR, sheet + "_significance_testing.xlsx")

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        kw_df.to_excel(writer,   sheet_name="KruskalWallis_Overall", index=False)
        pair_df.to_excel(writer, sheet_name="Pairwise_MannWhitney",  index=False)
        desc_df.to_excel(writer, sheet_name="Descriptive_Stats",     index=False)

    print(f"Significance results saved to {excel_path}")
    print(f"\nKruskal-Wallis significant features:")
    print(f"  Uncorrected (p<0.05): {kw_df['significant'].sum()} / {len(kw_df)}")
    print(f"  FDR corrected:        {kw_df['significant_fdr'].sum()} / {len(kw_df)}")
