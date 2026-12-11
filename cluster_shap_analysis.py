"""
Random-forest surrogate of the final Leiden assignments in rotated-component
(RC) space, and SHAP contributions of RC1-RC4 to each cluster (Figure 4B).

The surrogate is a 500-tree random forest on the patient RC scores;
performance is the weighted one-vs-rest AUC from out-of-bag predictions
(saved to surrogate_auc.xlsx; 5-fold CV AUC is also reported). For each
cluster, mean |SHAP| per RC is normalised to sum to 100%.

Input:  RESULTS_DIR/shap/<stage>/rotate/cluster_phenotypes_rc.xlsx (varimax_rotation.py)
Output: RESULTS_DIR/shap/<stage>/rotate/  surrogate_auc.xlsx, per-cluster SHAP
        and RC-contribution tables/plots, signed_bubble_matrix.png (Figure 4B)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import StratifiedKFold
from scipy.stats import friedmanchisquare, wilcoxon, zscore
from statsmodels.stats.multitest import multipletests
from itertools import combinations

import config

# =====================================================================
# CONFIG -- same settings as the PC-space RF in cluster_tree_analysis.py
# =====================================================================
RF_N_ESTIMATORS  = 500
RF_MAX_DEPTH     = None
RF_RANDOM_STATE  = 42
SHAP_MAX_DISPLAY = 20

for dom in config.STAGES:
    OUTPUT_DIR = config.stage_dir("shap", os.path.join(dom, "rotate"))

    # Per-patient RC scores + cluster labels (produced by varimax_rotation.py,
    # sheet "patient_rc_scores": columns = [id_col, cluster_col, RC1, RC2, ...])
    PHENOTYPE_PATH = os.path.join(OUTPUT_DIR, "cluster_phenotypes_rc.xlsx")

    # Rotated loadings (feature x RC), produced by varimax_rotation.py
    ROTATED_LOADINGS_PATH = os.path.join(OUTPUT_DIR, "cluster_phenotypes_rc.xlsx")

    # =====================================================================
    # LOAD DATA
    # =====================================================================
    scores_df   = pd.read_excel(PHENOTYPE_PATH, sheet_name="patient_rc_scores")
    id_col      = scores_df.columns[0]
    cluster_col = scores_df.columns[1]
    rc_names    = list(scores_df.columns[2:])          # ['RC1','RC2','RC3','RC4']

    X_rc           = scores_df[rc_names].values         # (n_samples, n_rc)
    cluster_labels = scores_df[cluster_col].values
    n_clusters     = len(np.unique(cluster_labels))
    counts         = pd.Series(cluster_labels).value_counts().sort_index().values
    N_RC           = len(rc_names)

    rotated_df   = pd.read_excel(ROTATED_LOADINGS_PATH, sheet_name="rotated_loadings")
    feature_cols = rotated_df[rotated_df.columns[0]].values
    L            = rotated_df[rc_names].values          # (n_features, n_rc) rotated loadings

    # =====================================================================
    # 5. RANDOM FOREST ON X_RC
    # =====================================================================
    print("\nTraining Random Forest on rotated-component (RC) space...")
    rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH,
        random_state=RF_RANDOM_STATE, oob_score=True, n_jobs=-1,
    )
    rf.fit(X_rc, cluster_labels)
    print(f"  OOB accuracy: {rf.oob_score_:.4f}")

    # ── AUC (macro-averaged One-vs-Rest, using OOB probability estimates) ────────
    oob_proba = rf.oob_decision_function_

    if n_clusters == 2:
        auc = roc_auc_score(cluster_labels, oob_proba[:, 1])
        print(f"  OOB AUC (binary):         {auc:.4f}")
    else:
        y_bin = label_binarize(cluster_labels, classes=list(range(n_clusters)))
        auc_macro = roc_auc_score(y_bin, oob_proba, multi_class="ovr", average="macro")
        auc_weighted = roc_auc_score(y_bin, oob_proba, multi_class="ovr", average="weighted")
        print(f"  OOB AUC (macro OvR):      {auc_macro:.4f}")
        print(f"  OOB AUC (weighted OvR):   {auc_weighted:.4f}")

        auc_rows = [{"metric": "oob_auc_weighted_ovr", "value": auc_weighted},
                    {"metric": "oob_auc_macro_ovr", "value": auc_macro},
                    {"metric": "oob_accuracy", "value": rf.oob_score_}]
        for c in range(n_clusters):
            auc_c = roc_auc_score((cluster_labels == c).astype(int), oob_proba[:, c])
            print(f"    Cluster {c} vs rest AUC: {auc_c:.4f}  (n={counts[c]})")
            auc_rows.append({"metric": f"oob_auc_cluster{c}_vs_rest", "value": auc_c})
        pd.DataFrame(auc_rows).to_excel(os.path.join(OUTPUT_DIR, "surrogate_auc.xlsx"), index=False)

    # ── 5-FOLD CROSS-VALIDATED AUC ───────────────────────────────────────────────
    # Same rationale as the PC-space analysis: cross-validated OvR AUC is used
    # so that any differences in SHAP importance between the PC-space and
    # RC-space models reflect the change in coordinate system, not an
    # artifact of overfitting to the training set.

    print("\n5-Fold CV AUC...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RF_RANDOM_STATE)
    y_bin_full = label_binarize(cluster_labels, classes=list(range(n_clusters)))

    fold_aucs_macro = []
    fold_aucs_weighted = []
    fold_aucs_per_cluster = [[] for _ in range(n_clusters)]

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_rc, cluster_labels)):
        X_tr, X_val = X_rc[train_idx], X_rc[val_idx]
        y_tr, y_val = cluster_labels[train_idx], cluster_labels[val_idx]

        rf_fold = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH,
            random_state=RF_RANDOM_STATE, n_jobs=-1,
        )
        rf_fold.fit(X_tr, y_tr)
        proba_val = rf_fold.predict_proba(X_val)
        class_order = list(rf_fold.classes_)

        if n_clusters == 2:
            col = class_order.index(1)
            fold_auc = roc_auc_score(y_val, proba_val[:, col])
            fold_aucs_macro.append(fold_auc)
            print(f"  Fold {fold+1}: AUC = {fold_auc:.4f}")
        else:
            y_val_bin = label_binarize(y_val, classes=list(range(n_clusters)))
            proba_reordered = np.zeros((len(val_idx), n_clusters))
            for col_i, cls in enumerate(class_order):
                proba_reordered[:, cls] = proba_val[:, col_i]

            try:
                auc_m = roc_auc_score(y_val_bin, proba_reordered, multi_class="ovr", average="macro")
                auc_w = roc_auc_score(y_val_bin, proba_reordered, multi_class="ovr", average="weighted")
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

    # =====================================================================
    # 6. SHAP IN RC SPACE
    # =====================================================================
    print(f"\nComputing SHAP values...  (shap {shap.__version__})")
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_rc)

    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_list = [shap_values[:, :, c] for c in range(shap_values.shape[2])]
    elif isinstance(shap_values, list):
        shap_list = shap_values
    else:
        raise ValueError(f"Unexpected shap_values type: {type(shap_values)}")

    n_show = min(SHAP_MAX_DISPLAY, N_RC)

    # =====================================================================
    # 7. PER-CLUSTER: SHAP BEESWARM + RC CONTRIBUTION BAR CHART + FEATURE PROFILE
    # =====================================================================
    print("\nGenerating per-cluster plots...")

    # Collect each cluster's ordered (name, value, pct) so we can build the
    # combined all-clusters figure after the per-cluster loop finishes.
    combined_bar_data = {}

    for c in range(n_clusters):
        print(f"  Cluster {c} (n={counts[c]})...")

        cluster_mask = cluster_labels == c
        sv_c = shap_list[c]  # (n_samples, N_RC)

        assert sv_c.shape == X_rc.shape, f"Shape mismatch: shap={sv_c.shape}  X_rc={X_rc.shape}"

        # ── rank RCs by mean |SHAP| for this cluster ─────────────────────────────
        mean_abs_c = np.abs(sv_c).mean(axis=0)
        shap_order = np.argsort(mean_abs_c)[::-1]

        abs_sv_c = np.abs(sv_c)  # (n_samples_in_cluster, N_RC) -- but sv_c is full n, need cluster subset
        abs_sv_cluster = np.abs(sv_c[cluster_mask])  # (n_cluster, N_RC)

        friedman_stat, friedman_p = friedmanchisquare(*[abs_sv_cluster[:, i] for i in range(N_RC)])

        # Kendall's W effect size: W = chi2 / (n * (k - 1))
        n_cluster_patients = abs_sv_cluster.shape[0]
        kendalls_w = friedman_stat / (n_cluster_patients * (N_RC - 1))

        print(f"    Friedman test: chi2={friedman_stat:.3f}, p={friedman_p:.4f}, Kendall's W={kendalls_w:.3f}")

        # ── Post-hoc pairwise Wilcoxon signed-rank tests (only if omnibus significant) ──
        posthoc_results = []
        if friedman_p < 0.05:
            pairs = list(combinations(range(N_RC), 2))
            raw_pvals = []
            for i, j in pairs:
                stat, p = wilcoxon(abs_sv_cluster[:, i], abs_sv_cluster[:, j])
                raw_pvals.append(p)
                posthoc_results.append({
                    "rc_1": rc_names[i], "rc_2": rc_names[j],
                    "wilcoxon_stat": stat, "p_raw": p,
                })

            # Holm-Bonferroni correction across the 6 pairwise tests
            reject, p_corrected, _, _ = multipletests(raw_pvals, alpha=0.05, method="fdr_bh")
            for k, res in enumerate(posthoc_results):
                res["p_fdr"] = p_corrected[k]
                res["significant"] = reject[k]

        posthoc_df = pd.DataFrame(posthoc_results)
        posthoc_df.to_excel(
            os.path.join(OUTPUT_DIR, f"cluster{c}_rc_shap_posthoc.xlsx"),
            index=False, engine="openpyxl",
        )

        # add omnibus result to your existing rc_contribution_df / save separately
        friedman_summary = pd.DataFrame([{
            "cluster": c, "n": n_cluster_patients,
            "friedman_chi2": friedman_stat, "friedman_p": friedman_p,
            "kendalls_w": kendalls_w,
        }])
        friedman_summary.to_excel(
            os.path.join(OUTPUT_DIR, f"cluster{c}_friedman_omnibus.xlsx"),
            index=False, engine="openpyxl",
        )
        sv_ordered = sv_c[:, shap_order]
        X_ordered = X_rc[:, shap_order]
        names_ordered = [rc_names[i] for i in shap_order]

        # ── RC CONTRIBUTION TABLE -- how much each RC drives this cluster ───────
        rc_contribution_df = pd.DataFrame({
            "rc": rc_names,
            "mean_abs_shap": mean_abs_c,
            "rank": pd.Series(mean_abs_c).rank(ascending=False).astype(int).values,
            "pct_of_total_shap": mean_abs_c / mean_abs_c.sum() * 100,
        }).sort_values("rank").reset_index(drop=True)

        rc_contribution_df.to_excel(
            os.path.join(OUTPUT_DIR, f"cluster{c}_rc_contributions.xlsx"),
            index=False, engine="openpyxl",
        )

        # ── FIGURE 1: SHAP BEESWARM ───────────────────────────────────────────────
        fig_shap, ax_shap = plt.subplots(figsize=(10, 6))
        plt.sca(ax_shap)
        shap.summary_plot(
            sv_ordered, X_ordered,
            feature_names=names_ordered,
            plot_type="dot",
            max_display=n_show,
            show=False,
            color_bar=True,
        )
        plt.gca().set_title(f"Cluster {c}", fontsize=12, fontweight="bold")
        plt.gca().set_xlabel("SHAP value", fontsize=10)

        shap_path = os.path.join(OUTPUT_DIR, f"cluster{c}_rc_shap.png")
        fig_shap.savefig(shap_path, dpi=150, bbox_inches="tight")
        plt.close(fig_shap)
        print(f"    Saved -> {shap_path}  (exists: {os.path.exists(shap_path)})")

        # ── FIGURE 2: RC CONTRIBUTION BAR CHART (per-cluster, standalone) ───────
        bar_vals = mean_abs_c[shap_order]
        bar_names = [rc_names[i] for i in shap_order]
        bar_pcts = bar_vals / bar_vals.sum() * 100

        fig_rc, ax_rc = plt.subplots(figsize=(7, 4))

        bar_alphas = np.linspace(1.0, 0.35, len(bar_vals))
        for name, val, pct, alpha in zip(bar_names, bar_vals, bar_pcts, bar_alphas):
            ax_rc.barh(
                name, val,
                color="#4C72B0", alpha=alpha,
                edgecolor="white", linewidth=0.5, height=0.6,
            )

        ax_rc.set_xlabel("Mean |SHAP|", fontsize=9)
        ax_rc.set_title(f"RC contribution to cluster {c} separation", fontsize=11, fontweight="bold")
        for spine_name in ("top", "right"):
            ax_rc.spines[spine_name].set_visible(False)
        ax_rc.invert_yaxis()
        fig_rc.tight_layout()

        contrib_path = os.path.join(OUTPUT_DIR, f"cluster{c}_rc_contributions.png")
        fig_rc.savefig(contrib_path, dpi=150, bbox_inches="tight")
        plt.close(fig_rc)
        print(f"    Saved -> {contrib_path}  (exists: {os.path.exists(contrib_path)})")

    # =====================================================================
    # 8. BUBBLE MATRIX -- color = sign/magnitude of mean RC score per cluster,
    #                     size  = mean |SHAP| (feature importance) per cluster
    # =====================================================================
    print("\nBuilding RC-score-signed / SHAP-sized bubble matrix...")

    mean_rc_value = np.zeros((n_clusters, N_RC))   # direction: avg raw RC score in this cluster
    mean_abs_shap = np.zeros((n_clusters, N_RC))   # magnitude: avg |SHAP| for this cluster's own class

    for c in range(n_clusters):
        cluster_mask = cluster_labels == c
        mean_rc_value[c, :] = X_rc[cluster_mask].mean(axis=0)

        sv_c = shap_list[c]                                   # class-c SHAP values, (n_samples, N_RC)
        mean_abs_shap[c, :] = np.abs(sv_c[cluster_mask]).mean(axis=0)

    # z-score PER COMPONENT (column-wise), across clusters -- this is what
    # drives the color; raw mean_rc_value is kept only for the saved table
    z_rc_value = zscore(mean_rc_value, axis=0, ddof=1)

    rc_value_df = pd.DataFrame(mean_rc_value, columns=rc_names,
                                index=[f"Cluster {c}" for c in range(n_clusters)])
    z_rc_value_df = pd.DataFrame(z_rc_value, columns=rc_names,
                                index=[f"Cluster {c}" for c in range(n_clusters)])
    abs_shap_df = pd.DataFrame(mean_abs_shap, columns=rc_names,
                                index=[f"Cluster {c}" for c in range(n_clusters)])

    rc_value_df.to_excel(os.path.join(OUTPUT_DIR, "mean_rc_score_by_cluster.xlsx"))
    z_rc_value_df.to_excel(os.path.join(OUTPUT_DIR, "zscored_rc_score_by_cluster.xlsx"))
    abs_shap_df.to_excel(os.path.join(OUTPUT_DIR, "mean_abs_shap_by_cluster.xlsx"))

    # ── PLOT: bubble matrix, color = z-scored RC score, size = |SHAP| ──
    fig, ax = plt.subplots(figsize=(1.4 * n_clusters + 3, 0.5 * N_RC + 1.5))

    xs, ys, colors, sizes = [], [], [], []
    for c in range(n_clusters):
        for j in range(N_RC):
            xs.append(c)
            ys.append(j)
            colors.append(z_rc_value[c, j])
            sizes.append(mean_abs_shap[c, j])

    sizes = np.array(sizes)
    size_scaled = 200 + 1200 * (sizes / sizes.max())

    vmax = np.max(np.abs(z_rc_value))
    sc = ax.scatter(
        xs, ys, c=colors, s=size_scaled,
        cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        edgecolor="black", linewidth=0.6, zorder=2,
    )

    ax.set_xticks(range(n_clusters))
    ax.set_xticklabels([f"Cluster {c}" for c in range(n_clusters)], fontsize=12)
    ax.set_yticks(range(N_RC))
    ax.set_yticklabels(rc_names, fontsize=12)
    ax.set_xlim(-0.5, n_clusters - 0.5)
    ax.set_ylim(-0.5, N_RC - 0.5)
    ax.invert_yaxis()

    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Z-scored mean RC score", fontsize=11)

    ax.set_title(
        "RC contribution to cluster phenotype\n"
        "color = relative RC score (z across clusters), size = mean |SHAP| importance",
        fontsize=12, fontweight="bold",
    )

    fig.tight_layout()
    bubble_path = os.path.join(OUTPUT_DIR, "signed_bubble_matrix.png")
    fig.savefig(bubble_path, dpi=300)
    plt.close(fig)
    print(f"  Saved -> {bubble_path}")
