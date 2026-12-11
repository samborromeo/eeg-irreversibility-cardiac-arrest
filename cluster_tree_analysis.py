"""
PCA of each stage's features, with per-PC loading plots, and a random-forest
+ SHAP description of the final clusters in PC space.

Its required outputs for the rest of the pipeline are the PCA loadings and
patient PC scores, which varimax_rotation.py rotates (Figure 4). The PC-space
random-forest / SHAP outputs are descriptive and not reported; the reported
surrogate model is fitted on rotated components in cluster_shap_analysis.py.

Cluster labels are the final Leiden labels of each stage from the grid
search, numbered by favorable-outcome rate (config.ordered_cluster_labels).

Input:  config.FEATURE_WORKBOOK; RESULTS_DIR/grid_search/<stage>/
Output: RESULTS_DIR/shap/<stage>/pca_loadings.xlsx, patient_pc_scores.xlsx, plots
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import shap

from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

import config

load_hyperparameters = config.load_hyperparameters

# CONFIG
SHEETS = config.STAGES

for sheet in SHEETS:

    ID_COL       = "IDs"
    OUTCOME_COL  = "Favorable"
    OUTPUT_DIR   = config.stage_dir("shap", sheet)
    hp = load_hyperparameters(sheet)

    K_IMPUTE     = hp["k_impute"] # KNN imputation neighbors
    N_PCA        = hp["n_pcs"]      # PCA components fed to the graph

    RF_N_ESTIMATORS  = 500
    RF_MAX_DEPTH     = None
    RF_RANDOM_STATE  = 42

    SHAP_MAX_DISPLAY = 20   # top-N PCs shown in SHAP plot (max = N_PCA)

    # Feature profile co nfig
    LOADING_THRESHOLD = 0.3   # |loading| >= this to count as "strongly loaded"

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    def clean_label(s):
        s = str(s).replace("_", " ")
        return s[:1].upper() + s[1:]

    # ── 1. LOAD ──────────────────────────────────────────────────────────────────
    print("Loading data...")
    df = config.load_stage(sheet).dropna(subset=[OUTCOME_COL]).reset_index(drop=True)
    print(f"  {len(df)} patients")

    feature_cols = config.feature_columns(df)
    print(f"  {len(feature_cols)} features")
    X_raw = df[feature_cols].values
    TOP_FEATURES_PER_CLUSTER = len(feature_cols)  # max features shown in profile plot

    # ── 2. KNN IMPUTE -> Z-SCORE ─────────────────────────────────────────────────
    print("\nImputing & scaling...")
    X_imp = KNNImputer(n_neighbors=K_IMPUTE).fit_transform(X_raw)
    X_sc  = StandardScaler().fit_transform(X_imp)

    # ── 3. PCA ───────────────────────────────────────────────────────────────────
    print(f"\nPCA -> {N_PCA} components...")
    pca   = PCA(n_components=N_PCA)
    X_pca = pca.fit_transform(X_sc)
    var   = pca.explained_variance_ratio_
    print("  " + "  ".join(f"PC{i+1}={v*100:.1f}%" for i, v in enumerate(var)))
    print(f"  Total: {var.sum()*100:.1f}%")

    pc_names = [f"PC{i+1}" for i in range(N_PCA)]

    # L: (n_features x N_PCA) — loadings matrix, the bridge between spaces
    # pca.components_ is (N_PCA x n_features), so .T gives (n_features x N_PCA)
    L = pca.components_.T

    # Export full loadings table
    loadings_df = pd.DataFrame(L, index=feature_cols, columns=pc_names)
    loadings_df["communality"] = (L ** 2).sum(axis=1)
    loadings_df.sort_values("communality", ascending=False).to_excel(
        os.path.join(OUTPUT_DIR, "pca_loadings.xlsx"), engine="openpyxl"
    )
    print("  Saved pca_loadings.xlsx")

    # ── PCA LOADING BAR CHARTS — one figure per component ────────────────────────
    print("\nGenerating PCA loading bar charts...")

    for j, pcname in enumerate(pc_names):
        comp_loadings = L[:, j]   # (n_features,) loadings for this component

        # Sort by loading value ascending for horizontal bar plot
        sort_idx      = np.argsort(comp_loadings)
        feats_sorted  = [feature_cols[i] for i in sort_idx]
        loads_sorted  = comp_loadings[sort_idx]

        colors = ["#EE1313" if v > 0 else "#1313E3" for v in loads_sorted]

        fig, ax = plt.subplots(figsize=(10, max(6, len(feature_cols) * 0.28 + 2)))

        bars = ax.barh(
            feats_sorted, loads_sorted,
            color=colors, edgecolor="white", linewidth=0.5, height=0.7,
        )

        ax.set_xlabel("Loading", fontsize=10)
        ax.set_title(
            f"{pcname}",
            fontsize=12, fontweight="bold",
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
        load_path = os.path.join(OUTPUT_DIR, f"{pcname}_loadings.png")
        plt.savefig(load_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved -> {load_path}")

    # ── 4. FINAL CLUSTER LABELS (grid-search winner, ordered by % favorable) ─────
    labels_df = config.ordered_cluster_labels(sheet)
    labels_df = df[[ID_COL]].merge(labels_df, on=ID_COL, how="left", validate="one_to_one")
    assert labels_df["cluster"].notna().all(), "patients without a cluster label"
    cluster_labels = labels_df["cluster"].astype(int).values
    n_clusters     = cluster_labels.max() + 1
    unique, counts = np.unique(cluster_labels, return_counts=True)
    print(f"\n  {n_clusters} clusters")
    for c, cnt in zip(unique, counts):
        print(f"    Cluster {c}: {cnt} patients "
              f"({df['Favorable'].values[cluster_labels == c].mean() * 100:.1f}% favorable)")

    # Patient PC scores (same PCA as pca_loadings.xlsx), read by varimax_rotation.py
    pc_scores_df = pd.DataFrame(X_pca, columns=pc_names)
    pc_scores_df.insert(0, "cluster", cluster_labels)
    pc_scores_df.insert(0, ID_COL, df[ID_COL].values)
    pc_scores_df.to_excel(os.path.join(OUTPUT_DIR, "patient_pc_scores.xlsx"), index=False, engine="openpyxl")
    print("  Saved patient_pc_scores.xlsx")

    # ── PATIENT CLUSTER ASSIGNMENTS ───────────────────────────────────────────
    patient_assignments = pd.DataFrame({
        "ID":           df[ID_COL].values,
        "cluster":      cluster_labels,
        "cluster_label": [f"Cluster_{c}" for c in cluster_labels],
    })

    # Merge back any outcome/clinical columns for context
    for col in [OUTCOME_COL, "WLST", "Discharge_CPC"]:
        if col in df.columns:
            patient_assignments[col] = df[col].values

    patient_assignments.sort_values("cluster").to_excel(
        os.path.join(OUTPUT_DIR, "patient_cluster_assignments.xlsx"),
        index=False, engine="openpyxl",
    )
    print("\n  Saved patient_cluster_assignments.xlsx")
    print(patient_assignments.to_string(index=False))
    # ── PATIENTS GROUPED BY CLUSTER ────────────────────────────────────────────
    print("\nPatients grouped by cluster:")
    for c in range(n_clusters):
        ids_in_cluster = patient_assignments.loc[
            patient_assignments["cluster"] == c, "ID"
        ].tolist()
        print(f"  Cluster {c} (n={len(ids_in_cluster)}) - " + ", ".join(str(i) for i in ids_in_cluster))
    # ── 5. RANDOM FOREST ON X_PCA ────────────────────────────────────────────────
    print("\nTraining Random Forest on PCA space...")
    rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH,
        random_state=RF_RANDOM_STATE, oob_score=True, n_jobs=-1,
    )
    rf.fit(X_pca, cluster_labels)
    print(f"  OOB accuracy: {rf.oob_score_:.4f}")
    # ── AUC (macro-averaged One-vs-Rest, using OOB probability estimates) ─────────

    oob_proba = rf.oob_decision_function_   # (n_samples, n_classes), OOB probabilities

    if n_clusters == 2:
        # Binary case: use probability of class 1
        auc = roc_auc_score(cluster_labels, oob_proba[:, 1])
        print(f"  OOB AUC (binary):         {auc:.4f}")
    else:
        # Multiclass: macro One-vs-Rest AUC using OOB probas
        y_bin = label_binarize(cluster_labels, classes=list(range(n_clusters)))
        auc_macro = roc_auc_score(y_bin, oob_proba, multi_class="ovr", average="macro")
        auc_weighted = roc_auc_score(y_bin, oob_proba, multi_class="ovr", average="weighted")
        print(f"  OOB AUC (macro OvR):      {auc_macro:.4f}")
        print(f"  OOB AUC (weighted OvR):   {auc_weighted:.4f}")

        # Per-cluster AUC
        for c in range(n_clusters):
            auc_c = roc_auc_score(
                (cluster_labels == c).astype(int), oob_proba[:, c]
            )
            print(f"    Cluster {c} vs rest AUC: {auc_c:.4f}  (n={counts[c]})")
    # ── 5-FOLD CROSS-VALIDATED AUC ────────────────────────────────────────────────
    print("\n5-Fold CV AUC...")
    skf         = StratifiedKFold(n_splits=5, shuffle=True, random_state=RF_RANDOM_STATE)
    y_bin_full  = label_binarize(cluster_labels, classes=list(range(n_clusters)))

    fold_aucs_macro    = []
    fold_aucs_weighted = []
    fold_aucs_per_cluster = [[] for _ in range(n_clusters)]

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_pca, cluster_labels)):
        X_tr, X_val = X_pca[train_idx], X_pca[val_idx]
        y_tr, y_val = cluster_labels[train_idx], cluster_labels[val_idx]

        rf_fold = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH,
            random_state=RF_RANDOM_STATE, n_jobs=-1,
        )
        rf_fold.fit(X_tr, y_tr)
        proba_val = rf_fold.predict_proba(X_val)  # (n_val, n_classes)

        # Ensure column order matches classes 0..n_clusters-1
        class_order = list(rf_fold.classes_)

        if n_clusters == 2:
            col = class_order.index(1)
            fold_auc = roc_auc_score(y_val, proba_val[:, col])
            fold_aucs_macro.append(fold_auc)
            print(f"  Fold {fold+1}: AUC = {fold_auc:.4f}")
        else:
            y_val_bin = label_binarize(y_val, classes=list(range(n_clusters)))

            # Reorder proba columns to match 0..n_clusters-1 in case a fold
            # is missing a class (edge case with small clusters)
            proba_reordered = np.zeros((len(val_idx), n_clusters))
            for col_i, cls in enumerate(class_order):
                proba_reordered[:, cls] = proba_val[:, col_i]

            try:
                auc_m = roc_auc_score(y_val_bin, proba_reordered,
                                    multi_class="ovr", average="macro")
                auc_w = roc_auc_score(y_val_bin, proba_reordered,
                                    multi_class="ovr", average="weighted")
            except ValueError as e:
                print(f"  Fold {fold+1}: skipped ({e})")
                continue

            fold_aucs_macro.append(auc_m)
            fold_aucs_weighted.append(auc_w)

            per_c_str = ""
            for c in range(n_clusters):
                if y_val_bin[:, c].sum() == 0:
                    fold_aucs_per_cluster[c].append(np.nan)
                    per_c_str += f"  C{c}=N/A"
                else:
                    auc_c = roc_auc_score(y_val_bin[:, c], proba_reordered[:, c])
                    fold_aucs_per_cluster[c].append(auc_c)
                    per_c_str += f"  C{c}={auc_c:.4f}"

            print(f"  Fold {fold+1}: macro={auc_m:.4f}  weighted={auc_w:.4f} |{per_c_str}")

    # ── SUMMARY ───────────────────────────────────────────────────────────────────
    print(f"\n  CV AUC summary (5-fold):")
    if n_clusters == 2:
        print(f"    Mean AUC: {np.mean(fold_aucs_macro):.4f}  ±  {np.std(fold_aucs_macro):.4f}")
    else:
        print(f"    Macro   mean ± sd:    {np.mean(fold_aucs_macro):.4f} ± {np.std(fold_aucs_macro):.4f}")
        if fold_aucs_weighted:
            print(f"    Weighted mean ± sd:   {np.mean(fold_aucs_weighted):.4f} ± {np.std(fold_aucs_weighted):.4f}")
        for c in range(n_clusters):
            vals = [v for v in fold_aucs_per_cluster[c] if not np.isnan(v)]
            if vals:
                print(f"    Cluster {c} vs rest:   {np.mean(vals):.4f} ± {np.std(vals):.4f}  (n={counts[c]})")
    # ── 6. SHAP IN PC SPACE ───────────────────────────────────────────────────────
    print(f"\nComputing SHAP values...  (shap {shap.__version__})")
    explainer   = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_pca)

    # Normalise across SHAP versions
    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_list = [shap_values[:, :, c] for c in range(shap_values.shape[2])]
    elif isinstance(shap_values, list):
        shap_list = shap_values
    else:
        raise ValueError(f"Unexpected shap_values type: {type(shap_values)}")

    n_show = min(SHAP_MAX_DISPLAY, N_PCA)

    # ── 7. PER-CLUSTER: SHAP BEESWARM + CLINICAL FEATURE PROFILE ─────────────────
    print("\nGenerating per-cluster plots...")

    # Shared title suffix reused across both figures for each cluster

    overall_mean = X_sc.mean(axis=0)   # ~0 after StandardScaler

    for c in range(n_clusters):
        print(f"  Cluster {c} (n={counts[c]})...")

        cluster_mask = cluster_labels == c
        sv_c         = shap_list[c]    # (n_samples, N_PCA)

        assert sv_c.shape == X_pca.shape, \
            f"Shape mismatch: shap={sv_c.shape}  X_pca={X_pca.shape}"

        # ── SHAP: rank PCs by mean |SHAP| for this cluster ───────────────────────
        mean_abs_c = np.abs(sv_c).mean(axis=0)
        shap_order = np.argsort(mean_abs_c)[::-1]

        sv_ordered    = sv_c[:, shap_order]
        X_ordered     = X_pca[:, shap_order]
        names_ordered = [pc_names[i] for i in shap_order]

        # ── PC CONTRIBUTION TABLE — how much each PC drives this cluster ─────────
        pc_contribution_df = pd.DataFrame({
            "pc":                pc_names,
            "mean_abs_shap":     mean_abs_c,
            "rank":              pd.Series(mean_abs_c).rank(ascending=False).astype(int).values,
            "pct_of_total_shap": mean_abs_c / mean_abs_c.sum() * 100,
        }).sort_values("rank").reset_index(drop=True)

        pc_contribution_df.to_excel(
            os.path.join(OUTPUT_DIR, f"cluster{c}_pc_contributions.xlsx"),
            index=False, engine="openpyxl",
        )

        # ── FIGURE 1: SHAP BEESWARM ───────────────────────────────────────────────
        fig_shap, ax_shap = plt.subplots(figsize=(10, 6))
        plt.sca(ax_shap)
        shap.summary_plot(
            sv_ordered, X_ordered,
            feature_names = names_ordered,
            plot_type     = "dot",
            max_display   = n_show,
            show          = False,
            color_bar     = True,
        )
        plt.gca().set_title(f"Cluster {c}", fontsize=12, fontweight="bold")
        plt.gca().set_xlabel("SHAP value", fontsize=10)

        shap_path = os.path.join(OUTPUT_DIR, f"cluster{c}_shap.png")
        fig_shap.savefig(shap_path, dpi=150, bbox_inches="tight")
        plt.close(fig_shap)
        print(f"    Saved -> {shap_path}")
    # ── FIGURE: PC CONTRIBUTION BAR CHART ────────────────────────────────────
        fig_pc, ax_pc = plt.subplots(figsize=(7, 4))

        bar_vals   = mean_abs_c[shap_order]           # already sorted best -> worst
        bar_names  = [pc_names[i] for i in shap_order]
        bar_pcts   = bar_vals / bar_vals.sum() * 100

        # Color bars by rank — darkest = most contributing
        bar_alphas = np.linspace(1.0, 0.35, len(bar_vals))
        for idx, (name, val, pct, alpha) in enumerate(
            zip(bar_names, bar_vals, bar_pcts, bar_alphas)
        ):
            ax_pc.barh(
                name, val,
                color="#4C72B0", alpha=alpha,
                edgecolor="white", linewidth=0.5, height=0.6,
            )

        ax_pc.set_xlabel("Mean |SHAP|",
                        fontsize=9)
        ax_pc.set_title(
            f"PC contribution to cluster {c} separation",
            fontsize=11, fontweight="bold",
        )
        ax_pc.spines[["top", "right"]].set_visible(False)
        ax_pc.invert_yaxis()   # highest contribution at top
        fig_pc.tight_layout()

        contrib_path = os.path.join(OUTPUT_DIR, f"cluster{c}_pc_contributions.png")
        fig_pc.savefig(contrib_path, dpi=150, bbox_inches="tight")
        plt.close(fig_pc)
        print(f"    Saved -> {contrib_path}")

    # ── CLINICAL FEATURE PROFILE ─────────────────────────────────────────────
        profile_rows = []
        for pc_idx in range(N_PCA):
            pc_loadings  = L[:, pc_idx]
            pc_shap_mean = mean_abs_c[pc_idx]

            for feat_idx in range(len(feature_cols)):
                profile_rows.append({
                    "feature":        feature_cols[feat_idx],
                    "pc":             pc_names[pc_idx],
                    "pc_shap_weight": pc_shap_mean,
                    "loading":        pc_loadings[feat_idx],
                    "loading_sign":   "positive" if pc_loadings[feat_idx] > 0 else "negative",
                    "cluster_z_mean": X_sc[cluster_mask, feat_idx].mean(),
                })

        profile_df = pd.DataFrame(profile_rows)
        profile_df["abs_loading"] = profile_df["loading"].abs()
        profile_df["abs_z"]       = profile_df["cluster_z_mean"].abs()

        # Excel: full table, one row per feature x PC
        profile_df.sort_values(
            ["pc", "abs_z"], ascending=[True, False]
        ).to_excel(
            os.path.join(OUTPUT_DIR, f"cluster{c}_feature_profile.xlsx"),
            index=False, engine="openpyxl",
        )

        # Bar chart: one row per feature, PC label = PC with largest |loading|
        bar_df = (
            profile_df
            .sort_values("abs_loading", ascending=False)
            .drop_duplicates(subset="feature")
            .sort_values("cluster_z_mean")
            .reset_index(drop=True)
        )
        n_feat = len(bar_df)

        # ── FIGURE 2: CLINICAL FEATURE PROFILE ───────────────────────────────────
        fig_prof, ax_prof = plt.subplots(figsize=(10, max(5, n_feat * 0.35 + 2)))

        bar_colors = [
            "#E05A2B" if sign == "positive" else "#4C72B0"
            for sign in bar_df["loading_sign"]
        ]

        bars = ax_prof.barh(
            bar_df["feature"],
            bar_df["cluster_z_mean"],
            color=bar_colors,
            edgecolor="white",
            linewidth=0.5,
            height=0.65,
        )

        ax_prof.axvline(0, color="black", linewidth=1.0, linestyle="-")

        for bar, val in zip(bars, bar_df["cluster_z_mean"]):
            x_offset = 0.04 if val >= 0 else -0.04
            ha       = "left" if val >= 0 else "right"

        for i, row in bar_df.iterrows():
            ax_prof.text(
                ax_prof.get_xlim()[0] if ax_prof.get_xlim()[0] < 0 else 0,
                i,
                f"  {row['pc']}",
                va="center", ha="left", fontsize=7,
                color="gray", style="italic",
            )

        ax_prof.set_xlabel(
            "Mean z-score relative to population (0 = population mean)", fontsize=10
        )
        ax_prof.set_title(
            "What this cluster looks like clinically",
            fontsize=12, fontweight="bold",
        )
        ax_prof.spines[["top", "right"]].set_visible(False)
        ax_prof.legend(
            handles=[
                Patch(color="#E05A2B", label="High in this cluster (positive loading)"),
                Patch(color="#4C72B0", label="Low in this cluster (negative loading)"),
            ],
            fontsize=9, loc="lower right", framealpha=0.85,
        )
        fig_prof.tight_layout()

        prof_path = os.path.join(OUTPUT_DIR, f"cluster{c}_feature_profile.png")
        fig_prof.savefig(prof_path, dpi=150, bbox_inches="tight")
        plt.close(fig_prof)
        print(f"    Saved -> {prof_path}")

    # ── 8. CROSS-CLUSTER SUMMARY HEATMAP ─────────────────────────────────────────

    print("\nGenerating cross-cluster heatmap...")

    cluster_means = np.array([
        X_sc[cluster_labels == c, :].mean(axis=0)
        for c in range(n_clusters)
    ])

    top_feat_idx   = np.arange(len(feature_cols))
    top_feat_names = feature_cols
    heatmap_data   = cluster_means[:, top_feat_idx].T   # transpose: rows = features, cols = clusters

    fig, ax = plt.subplots(
        figsize=(1.8* n_clusters + 3, max(8, len(top_feat_names) * 0.35))
    )
    im = ax.imshow(
        heatmap_data,          # rows = features, cols = clusters
        aspect="auto",
        cmap="RdBu_r",
        vmin=-1.5, vmax=1.5,
    )
    cbar = fig.colorbar(im, ax=ax, location="right", shrink=0.8, pad=0.08)
    cbar.set_label("Cluster mean of subject-level z-score", labelpad=10)

    # Clusters on the x-axis (bottom)
    ax.set_xticks(range(n_clusters))
    ax.set_xticklabels(
        [
            f"C{c}\n(n={counts[c]})"
            for c in range(n_clusters)
        ],
        fontsize=9, rotation=0, ha="center",
    )

    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")

    # Features on the y-axis (right)
    ax.set_yticks(range(len(top_feat_names)))
    ax.set_yticklabels([clean_label(f) for f in top_feat_names], fontsize=9)
    ax.yaxis.tick_left()
    ax.yaxis.set_label_position("left")

    plt.tight_layout()
    heatmap_path = os.path.join(OUTPUT_DIR, "cross_cluster_heatmap.png")
    plt.savefig(heatmap_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {heatmap_path}")

    pd.DataFrame(
        cluster_means,
        index=[f"Cluster_{c}" for c in range(n_clusters)],
        columns=feature_cols,
    ).to_excel(
        os.path.join(OUTPUT_DIR, "cross_cluster_mean_zscores.xlsx"),
        engine="openpyxl",
    )
    print("  Saved cross_cluster_mean_zscores.xlsx")

    print("\nDone.")
    print("  cluster{c}_shap.png            — SHAP beeswarm (which PCs drove the cluster)")
    print("  cluster{c}_feature_profile.png — clinical bar chart (what it means clinically)")
    print("  cross_cluster_heatmap.png      — all clusters side by side")
    print("  pca_loadings.xlsx              — full loadings table for reference")
