"""
Varimax rotation of the retained PCA loadings of each stage, and the same
rotation applied to the patient PC scores (Methods, "Interpretation";
Figure 4). Rotation is applied after clustering and does not change cluster
membership.

Cluster labels are already numbered by favorable-outcome rate (cluster 0 =
highest; ties broken by higher mean z-scored raw delta power), see
config.ordered_cluster_labels; the ordering is recorded in the
"cluster_reordering" sheet.

Input:  RESULTS_DIR/shap/<stage>/pca_loadings.xlsx and patient_pc_scores.xlsx
        (both from cluster_tree_analysis.py, i.e. from the same PCA)
Output: RESULTS_DIR/shap/<stage>/rotate/cluster_phenotypes_rc.xlsx
            rotated_loadings, patient_rc_scores, cluster_means_raw,
            cluster_means_zscored, cluster_reordering
"""

import os
import numpy as np
import pandas as pd
from factor_analyzer.rotator import Rotator

import config

ID_COL = "IDs"
CLUSTER_COL = "cluster"
EXCLUDE_COLS_LOADINGS = ["communality"]

for dom in config.STAGES:
    print(f"\n{'=' * 70}\nSTAGE: {dom}\n{'=' * 70}")

    SHAP_DIR = os.path.join(config.RESULTS_DIR, "shap", dom)
    LOADINGS_PATH = os.path.join(SHAP_DIR, "pca_loadings.xlsx")
    SCORES_PATH = os.path.join(SHAP_DIR, "patient_pc_scores.xlsx")
    OUTPUT_DIR = config.stage_dir("shap", os.path.join(dom, "rotate"))

    # STEP 1: rotate loadings
    loadings_df = pd.read_excel(LOADINGS_PATH)
    feature_col = loadings_df.columns[0]
    pc_cols = [c for c in loadings_df.columns
               if c not in EXCLUDE_COLS_LOADINGS and c != feature_col]
    loadings = loadings_df[pc_cols].astype(float).values

    rotator = Rotator(method="varimax")
    rotated_loadings = rotator.fit_transform(loadings)
    rotation_matrix = rotator.rotation_

    rc_cols = [f"RC{k+1}" for k in range(rotated_loadings.shape[1])]
    rotated_loadings_df = pd.DataFrame(rotated_loadings, columns=rc_cols)
    rotated_loadings_df.insert(0, feature_col, loadings_df[feature_col].values)

    # STEP 2: patient PC scores + ordered cluster labels
    scores_df = pd.read_excel(SCORES_PATH)
    assert list(scores_df.columns[2:]) == pc_cols, (
        f"[{dom}] loadings PCs {pc_cols} do not match score PCs {list(scores_df.columns[2:])}")
    pc_scores = scores_df[pc_cols].astype(float).values

    # Record of the cluster ordering (computed in config.ordered_cluster_labels)
    base = config.load_stage(dom)[[ID_COL, "Favorable", "raw_delta_power"]]
    rec = scores_df[[ID_COL, CLUSTER_COL]].merge(base, on=ID_COL, validate="one_to_one")
    rec["delta_z"] = (rec["raw_delta_power"] - rec["raw_delta_power"].mean()) / rec["raw_delta_power"].std()
    cluster_order_df = (rec.groupby(CLUSTER_COL)
                           .agg(n=(ID_COL, "size"),
                                pct_favorable=("Favorable", lambda s: 100 * s.mean()),
                                mean_delta_z=("delta_z", "mean"))
                           .reset_index())
    print("\nCluster order (0 = most favorable):")
    print(cluster_order_df.round(3))

    # STEP 3: project into RC space
    rc_scores = pc_scores @ rotation_matrix
    rc_scores_df = pd.DataFrame(rc_scores, columns=rc_cols)
    rc_scores_df.insert(0, CLUSTER_COL, scores_df[CLUSTER_COL].values)
    rc_scores_df.insert(0, ID_COL, scores_df[ID_COL].values)

    # STEP 4: cluster phenotype tables
    phenotype_table = rc_scores_df.groupby(CLUSTER_COL)[rc_cols].mean()
    z_scores = (rc_scores_df[rc_cols] - rc_scores_df[rc_cols].mean()) / rc_scores_df[rc_cols].std()
    z_scores[CLUSTER_COL] = rc_scores_df[CLUSTER_COL].values
    phenotype_table_z = z_scores.groupby(CLUSTER_COL)[rc_cols].mean()

    # STEP 5: save
    output_path = os.path.join(OUTPUT_DIR, "cluster_phenotypes_rc.xlsx")
    with pd.ExcelWriter(output_path) as writer:
        rotated_loadings_df.to_excel(writer, sheet_name="rotated_loadings", index=False)
        rc_scores_df.to_excel(writer, sheet_name="patient_rc_scores", index=False)
        phenotype_table.to_excel(writer, sheet_name="cluster_means_raw")
        phenotype_table_z.to_excel(writer, sheet_name="cluster_means_zscored")
        cluster_order_df.to_excel(writer, sheet_name="cluster_reordering", index=False)

    print(f"Saved: {output_path}")
    print("\nRaw RC means:\n", phenotype_table.round(3))
    print("\nZ-scored RC means:\n", phenotype_table_z.round(3))
