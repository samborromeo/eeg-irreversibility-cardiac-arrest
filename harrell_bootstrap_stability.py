"""
Bootstrap robustness of the patient clustering at each stage (Methods,
"Clustering robustness"; Figure 1).

For each stage, standardisation and PCA are fitted once on the full cohort
and held fixed. For each of 500 bootstrap resamples the KNN graph is rebuilt
and Leiden is re-run; every patient of the original cohort is then assigned
to the nearest bootstrap-cluster centroid in PCA space. Agreement with the
full-cohort solution is the ARI; separation is the silhouette coefficient in
the original PCA space. The same resamples (same seed) are used at every
stage, so stages can be compared pairwise.

Hyperparameters per stage are read from the grid-search output. The
null-dataset reference (shuffled / Gaussian data) and the imputation check
are also computed; they are not reported in the manuscript, and the
imputation check is skipped because the stage features are complete.

Input:  config.FEATURE_WORKBOOK; RESULTS_DIR/grid_search/<stage>/best_solution_summary.xlsx
Output: RESULTS_DIR/harrell_bootstrap/<stage>/bootstrap_iterations.xlsx (Figure 1) and summaries
"""

import os
import traceback
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import KNNImputer, IterativeImputer
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score
import igraph as ig
import leidenalg as la
from tqdm import tqdm

import config

# =============================================================================
# CONFIGURATION
# =============================================================================
OUT_ROOT = os.path.join(config.RESULTS_DIR, "harrell_bootstrap")

DOMAINS = config.STAGES

RANDOM_STATE = 42
N_BOOTSTRAP = 500
N_IMPUTATIONS = 5
N_NULL = 200
N_BOOT_NULL = 100
NULL_TYPES = ["gaussian", "permutation"]
SKIP_IF_DONE = True   # skip a domain if its final summary file already exists

# =============================================================================
# HYPERPARAMETER LOADER
# =============================================================================
load_hyperparameters = config.load_hyperparameters

# =============================================================================
# HELPER FUNCTIONS (hyperparameters passed explicitly)
# =============================================================================
def build_knn_graph(data_matrix, k_neighbors):
    # k counts the patient itself (j = 0 is the point), so each patient is
    # linked to its k - 1 nearest other patients (k = 11 -> 10 neighbours).
    nbrs = NearestNeighbors(n_neighbors=k_neighbors, metric="euclidean").fit(data_matrix)
    distances, indices = nbrs.kneighbors(data_matrix)
    edges, weights = [], []
    for i in range(len(data_matrix)):
        for j in range(1, k_neighbors):
            edges.append((i, indices[i, j]))
            weights.append(1.0 / (1.0 + distances[i, j]))
    g = ig.Graph()
    g.add_vertices(len(data_matrix))
    g.add_edges(edges)
    g.es["weight"] = weights
    return g

def graph_modularity(g, labels, resolution):
    """Weighted modularity of `labels` on graph `g`, at the Leiden resolution."""
    return float(g.modularity([int(l) for l in labels], weights="weight",
                              resolution=resolution))

def perform_clustering(data_matrix, k_neighbors, resolution, seed=42, return_graph=False):
    g = build_knn_graph(data_matrix, k_neighbors)
    partition = la.find_partition(
        g, la.RBConfigurationVertexPartition,
        weights="weight", resolution_parameter=resolution, seed=seed
    )
    optimiser = la.Optimiser()
    optimiser.set_rng_seed(seed)
    optimiser.optimise_partition(partition, n_iterations=-1)
    labels = np.array(partition.membership)
    return (labels, g) if return_graph else labels

def perform_multiple_imputation(X_raw, n_imputations=5, random_state=42):
    out = []
    for i in range(n_imputations):
        imp = IterativeImputer(random_state=random_state + i * 1000, max_iter=10,
                               sample_posterior=True, verbose=0)
        out.append(imp.fit_transform(X_raw))
    return out

def make_null_dataset(X_raw, X_imputed, kind, rng):
    n, p = X_raw.shape
    if kind == "permutation":
        X_null = X_raw.copy()
        for j in range(p):
            X_null[:, j] = X_raw[rng.permutation(n), j]
        return X_null
    if kind == "gaussian":
        mu = X_imputed.mean(axis=0)
        cov = np.cov(X_imputed, rowvar=False)
        X_null = rng.multivariate_normal(mu, cov, size=n)
        X_null[np.isnan(X_raw)] = np.nan
        return X_null
    raise ValueError(f"Unknown null type: {kind}")

def pipeline_metrics(X_raw_null, n_boot, rng, hp):
    if np.isnan(X_raw_null).any():
        Xi = KNNImputer(n_neighbors=hp["k_impute"]).fit_transform(X_raw_null)
    else:
        Xi = X_raw_null
    Xs = StandardScaler().fit_transform(Xi)
    Xp = PCA(n_components=hp["n_pcs"]).fit_transform(Xs)
    n = Xp.shape[0]

    full = perform_clustering(Xp, hp["k_graph"], hp["resolution"],
                              seed=int(rng.integers(0, 2**31 - 1)))
    k_full = len(np.unique(full))
    out = {"n_clusters": k_full, "full_silhouette": np.nan,
           "median_boot_silhouette": np.nan, "median_ari": np.nan,
           "mean_boot_clusters": np.nan}
    if k_full < 2:
        return out

    out["full_silhouette"] = silhouette_score(Xp, full)
    sils, aris, ks = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bp = Xp[idx]
        bl = perform_clustering(bp, hp["k_graph"], hp["resolution"],
                                seed=int(rng.integers(0, 2**31 - 1)))
        ids = np.unique(bl)
        ks.append(len(ids))
        centers = np.array([bp[bl == c].mean(axis=0) for c in ids])
        d = np.linalg.norm(Xp[:, None, :] - centers[None, :, :], axis=2)
        proj = ids[np.argmin(d, axis=1)]
        if len(np.unique(proj)) > 1:
            sils.append(silhouette_score(Xp, proj))
            aris.append(adjusted_rand_score(full, proj))
    if sils:
        out["median_boot_silhouette"] = float(np.median(sils))
        out["median_ari"] = float(np.median(aris))
    out["mean_boot_clusters"] = float(np.mean(ks))
    return out

def empirical_p(observed, null_vals):
    v = np.asarray(null_vals, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan
    return (1 + np.sum(v >= observed)) / (1 + len(v))

# =============================================================================
# PER-DOMAIN ANALYSIS
# =============================================================================
def run_domain(domain):
    hp = load_hyperparameters(domain)
    N_PCA_COMPONENTS = hp["n_pcs"]
    LEIDEN_RESOLUTION = hp["resolution"]
    K_NEIGHBORS = hp["k_graph"]
    impute_neighbors = hp["k_impute"]

    OUTPUT_DIR = config.stage_dir("harrell_bootstrap", domain)
    fname = f"harrell_bootstrap_leiden_res{LEIDEN_RESOLUTION}_k{K_NEIGHBORS}_with_MI_check.xlsx"
    if SKIP_IF_DONE and os.path.exists(os.path.join(OUTPUT_DIR, fname)):
        print(f"[{domain}] already done, skipping.")
        return None

    print("=" * 80)
    print(f"DOMAIN: {domain}")
    print(f"Hyperparameters: PCs={N_PCA_COMPONENTS}, resolution={LEIDEN_RESOLUTION}, "
          f"k_graph={K_NEIGHBORS}, k_impute={impute_neighbors}")
    print("=" * 80)
    pd.DataFrame({"Metric": list(hp.keys()), "Value": list(hp.values())}).to_excel(
        os.path.join(OUTPUT_DIR, "hyperparameters_used.xlsx"), index=False)

    # ---- Load & preprocess ----
    main_df = config.load_stage(domain).dropna(subset=["Favorable"]).reset_index(drop=True)
    n_patients = len(main_df)
    feature_columns = config.feature_columns(main_df)
    X = main_df[feature_columns].values.astype(float)
    y_true = main_df["Favorable"].values   # descriptive only
    print(f"Patients: {n_patients} | Features: {len(feature_columns)} | "
          f"Favorable: {sum(y_true == 1)} | Unfavorable: {sum(y_true == 0)}")

    missing_mask = np.isnan(X)
    missing_count = int(missing_mask.sum())
    missing_pct = missing_count / X.size * 100
    print(f"Missing values: {missing_count} ({missing_pct:.2f}%)")

    # ---- Imputation stability ----
    mean_ari_imputations = np.nan
    imputation_results, imputed_datasets = [], []
    if missing_count > 0:
        imputed_datasets = perform_multiple_imputation(X, N_IMPUTATIONS, RANDOM_STATE)
        d01 = np.abs(imputed_datasets[0] - imputed_datasets[1])[missing_mask]
        print(f"Imputation variability (imp1 vs imp2): mean diff={d01.mean():.6f}, max={d01.max():.6f}")
        if d01.max() < 1e-6:
            print("WARNING: imputations are identical.")

        for m in tqdm(range(N_IMPUTATIONS), desc="Imputation stability"):
            Xs_m = StandardScaler().fit_transform(imputed_datasets[m])
            pca_m = PCA(n_components=N_PCA_COMPONENTS)
            Xp_m = pca_m.fit_transform(Xs_m)
            cl_m, g_m = perform_clustering(Xp_m, K_NEIGHBORS, LEIDEN_RESOLUTION,
                                           seed=RANDOM_STATE, return_graph=True)
            sil_m = silhouette_score(Xp_m, cl_m) if len(np.unique(cl_m)) > 1 else np.nan
            mod_m = graph_modularity(g_m, cl_m, LEIDEN_RESOLUTION)
            imputation_results.append({"imputation": m + 1, "clusters": cl_m,
                                       "n_clusters": len(np.unique(cl_m)),
                                       "silhouette": sil_m, "modularity": mod_m})

        aris = [adjusted_rand_score(imputation_results[i]["clusters"], imputation_results[j]["clusters"])
                for i in range(N_IMPUTATIONS) for j in range(i + 1, N_IMPUTATIONS)]
        mean_ari_imputations = float(np.mean(aris))
        print(f"Mean ARI between imputations: {mean_ari_imputations:.4f} "
              f"(range {np.min(aris):.4f}-{np.max(aris):.4f})")
        for r in imputation_results:
            print(f"  Imputation {r['imputation']}: {r['n_clusters']} clusters, "
                  f"silhouette {r['silhouette']:.4f}, modularity {r['modularity']:.4f}")

    # ---- KNN imputation for main analysis ----
    if missing_count > 0:
        X_imputed = KNNImputer(n_neighbors=impute_neighbors).fit_transform(X)
    else:
        X_imputed = X.copy()

    X_scaled = StandardScaler().fit_transform(X_imputed)
    pca = PCA(n_components=N_PCA_COMPONENTS)
    X_pca = pca.fit_transform(X_scaled)
    variance_explained = pca.explained_variance_ratio_
    print(f"Variance explained by {N_PCA_COMPONENTS} PCs: {variance_explained.sum() * 100:.2f}%")

    # ---- Step 1: full-data clustering ----
    np.random.seed(RANDOM_STATE)
    full_clusters, g_full = perform_clustering(X_pca, K_NEIGHBORS, LEIDEN_RESOLUTION,
                                               seed=RANDOM_STATE, return_graph=True)
    n_clusters_full = len(np.unique(full_clusters))
    full_silhouette = silhouette_score(X_pca, full_clusters)
    full_modularity = graph_modularity(g_full, full_clusters, LEIDEN_RESOLUTION)
    print(f"Full data: {n_clusters_full} clusters, silhouette {full_silhouette:.4f}, "
          f"modularity {full_modularity:.4f}")
    for c, cnt in zip(*np.unique(full_clusters, return_counts=True)):
        print(f"  Cluster {c}: {cnt}")

    # ---- Step 2: Harrell bootstrap ----
    # Silhouette / modularity "projected": bootstrap-derived labels (assigned to all
    # patients via nearest bootstrap centroid) scored on the ORIGINAL data / full graph.
    # Modularity "own graph": bootstrap partition scored on its own bootstrap graph
    # (apparent, optimistic by construction; descriptive only).
    bootstrap_silhouettes, bootstrap_n_clusters, bootstrap_ari_vs_full, optimism = [], [], [], []
    bootstrap_mod_proj, bootstrap_mod_own, optimism_mod = [], [], []
    np.random.seed(RANDOM_STATE)
    for _ in tqdm(range(N_BOOTSTRAP), desc="Bootstrap"):
        boot_idx = np.random.choice(n_patients, size=n_patients, replace=True)
        boot_pca = X_pca[boot_idx, :]
        boot_labels, g_boot = perform_clustering(boot_pca, K_NEIGHBORS, LEIDEN_RESOLUTION,
                                                 seed=RANDOM_STATE, return_graph=True)
        mod_own = graph_modularity(g_boot, boot_labels, LEIDEN_RESOLUTION)

        ids = np.unique(boot_labels)
        centers = np.array([boot_pca[boot_labels == c].mean(axis=0) for c in ids])
        dist = np.linalg.norm(X_pca[:, None, :] - centers[None, :, :], axis=2)
        boot_clusters_full = ids[np.argmin(dist, axis=1)]

        if len(np.unique(boot_clusters_full)) > 1:
            s = silhouette_score(X_pca, boot_clusters_full)
            m = graph_modularity(g_full, boot_clusters_full, LEIDEN_RESOLUTION)
            optimism.append(s - full_silhouette)
            optimism_mod.append(m - full_modularity)
        else:
            s, m = np.nan, np.nan
            optimism.append(np.nan)
            optimism_mod.append(np.nan)
        bootstrap_ari_vs_full.append(adjusted_rand_score(full_clusters, boot_clusters_full))
        bootstrap_silhouettes.append(s)
        bootstrap_mod_proj.append(m)
        bootstrap_mod_own.append(mod_own)
        bootstrap_n_clusters.append(len(ids))

    optimism = np.array(optimism)
    optimism_mod = np.array(optimism_mod)
    bootstrap_silhouettes = np.array(bootstrap_silhouettes)
    bootstrap_mod_proj = np.array(bootstrap_mod_proj)
    bootstrap_mod_own = np.array(bootstrap_mod_own)
    bootstrap_ari_vs_full = np.array(bootstrap_ari_vs_full)
    bootstrap_n_clusters = np.array(bootstrap_n_clusters)
    valid = ~np.isnan(optimism)
    optimism = optimism[valid]
    optimism_mod = optimism_mod[valid]
    bootstrap_silhouettes = bootstrap_silhouettes[valid]
    bootstrap_mod_proj = bootstrap_mod_proj[valid]
    bootstrap_mod_own = bootstrap_mod_own[valid]
    bootstrap_ari_vs_full = bootstrap_ari_vs_full[valid]
    bootstrap_n_clusters_valid = bootstrap_n_clusters[valid]

    # ---- Step 3: optimism correction ----
    mean_optimism = float(np.mean(optimism))
    optimism_corrected_silhouette = full_silhouette - mean_optimism
    median_boot_silhouette = float(np.median(bootstrap_silhouettes))
    boot_sil_lo, boot_sil_hi = np.percentile(bootstrap_silhouettes, [2.5, 97.5])
    print(f"Silhouette: optimism {mean_optimism:.4f} | corrected {optimism_corrected_silhouette:.4f} | "
          f"median boot {median_boot_silhouette:.4f} ({boot_sil_lo:.4f}-{boot_sil_hi:.4f})")

    mean_optimism_mod = float(np.mean(optimism_mod))
    corrected_modularity = full_modularity - mean_optimism_mod
    median_boot_mod = float(np.median(bootstrap_mod_proj))
    boot_mod_lo, boot_mod_hi = np.percentile(bootstrap_mod_proj, [2.5, 97.5])
    median_boot_mod_own = float(np.median(bootstrap_mod_own))
    print(f"Modularity: full {full_modularity:.4f} | optimism {mean_optimism_mod:.4f} | "
          f"corrected {corrected_modularity:.4f} | median boot (projected) {median_boot_mod:.4f} "
          f"({boot_mod_lo:.4f}-{boot_mod_hi:.4f}) | median own-graph {median_boot_mod_own:.4f}")

    # ---- Step 4: null reference ----
    observed = {"full_silhouette": full_silhouette,
                "median_boot_silhouette": median_boot_silhouette,
                "median_ari": float(np.median(bootstrap_ari_vs_full))}
    null_summary_rows = []
    for t_idx, kind in enumerate(NULL_TYPES):
        rng = np.random.default_rng(RANDOM_STATE + 100 + t_idx)
        rows = []
        for b in tqdm(range(N_NULL), desc=f"Null ({kind})"):
            X_null = make_null_dataset(X, X_imputed, kind, rng)
            m = pipeline_metrics(X_null, N_BOOT_NULL, rng, hp)
            m["null_id"] = b + 1
            rows.append(m)
        null_df = pd.DataFrame(rows)

        share_one = (null_df["n_clusters"] < 2).mean()
        valid_null = null_df[null_df["n_clusters"] >= 2]
        matched = valid_null[valid_null["n_clusters"] == n_clusters_full]
        print(f"[{kind}] null k median {null_df['n_clusters'].median():.0f} "
              f"(observed {n_clusters_full}); single-cluster share {share_one * 100:.1f}%; "
              f"matched-k datasets {len(matched)}")

        for subset_name, sub in [("all_valid", valid_null), ("matched_k", matched)]:
            if len(sub) < 10:
                continue
            for metric, obs_val in observed.items():
                nv = sub[metric].dropna().values
                if len(nv) == 0:
                    continue
                row = {"null_type": kind, "subset": subset_name, "metric": metric,
                       "observed": obs_val, "null_median": np.median(nv),
                       "null_p95": np.percentile(nv, 95), "null_p99": np.percentile(nv, 99),
                       "gap_vs_null_median": obs_val - np.median(nv),
                       "empirical_p": empirical_p(obs_val, nv),
                       "n_null_used": len(nv), "null_share_single_cluster": share_one}
                null_summary_rows.append(row)
                print(f"  [{subset_name}] {metric:24s} obs={obs_val:.4f} | null med={row['null_median']:.4f} | "
                      f"p={row['empirical_p']:.4f}")
        null_df.to_excel(os.path.join(OUTPUT_DIR, f"null_distribution_{kind}.xlsx"),
                         index=False, engine="openpyxl")
    pd.DataFrame(null_summary_rows).to_excel(
        os.path.join(OUTPUT_DIR, "null_reference_summary.xlsx"), index=False, engine="openpyxl")

    # ---- Save results ----
    summary = {
        "Full_Data_Silhouette": full_silhouette,
        "Median_Boot_Silhouette": median_boot_silhouette,
        "Boot_Silhouette_CI_Low": boot_sil_lo, "Boot_Silhouette_CI_High": boot_sil_hi,
        "Mean_Optimism": mean_optimism, "Corrected_Silhouette": optimism_corrected_silhouette,
        "Full_Data_Modularity": full_modularity,
        "Median_Boot_Modularity": median_boot_mod,
        "Boot_Modularity_CI_Low": boot_mod_lo, "Boot_Modularity_CI_High": boot_mod_hi,
        "Mean_Optimism_Modularity": mean_optimism_mod,
        "Corrected_Modularity": corrected_modularity,
        "Median_Boot_Modularity_OwnGraph": median_boot_mod_own,
        "Mean_ARI_vs_Full": np.mean(bootstrap_ari_vs_full), "SD_ARI": np.std(bootstrap_ari_vs_full),
        "Median_ARI": np.median(bootstrap_ari_vs_full),
        "Min_ARI": np.min(bootstrap_ari_vs_full), "Max_ARI": np.max(bootstrap_ari_vs_full),
        "N_Clusters_Full": n_clusters_full,
        "Mean_N_Clusters_Bootstrap": np.mean(bootstrap_n_clusters),
        "SD_N_Clusters": np.std(bootstrap_n_clusters),
        "N_Bootstraps": N_BOOTSTRAP, "N_Patients": n_patients,
        "N_PCA": N_PCA_COMPONENTS, "VarExplained": round(variance_explained.sum() * 100, 2),
        "K_Neighbors": K_NEIGHBORS, "K_Impute": impute_neighbors, "Resolution": LEIDEN_RESOLUTION,
        "N_Null": N_NULL, "N_Boot_Null": N_BOOT_NULL,
    }
    if missing_count > 0:
        summary.update({"Missing_Data_Pct": missing_pct, "N_Imputations": N_IMPUTATIONS,
                        "Mean_ARI_Between_Imputations": mean_ari_imputations})

    pd.DataFrame({"Metric": list(summary.keys()), "Value": list(summary.values())}).to_excel(
        os.path.join(OUTPUT_DIR, fname), index=False, engine="openpyxl")

    pd.DataFrame({
        "Iteration": range(1, len(optimism) + 1), "Optimism": optimism,
        "Bootstrap_Silhouette": bootstrap_silhouettes,
        "Optimism_Modularity": optimism_mod,
        "Bootstrap_Modularity_Projected": bootstrap_mod_proj,
        "Bootstrap_Modularity_OwnGraph": bootstrap_mod_own,
        "ARI_vs_Full": bootstrap_ari_vs_full,
        "N_Clusters": bootstrap_n_clusters_valid,
    }).to_excel(os.path.join(OUTPUT_DIR, "bootstrap_iterations.xlsx"), index=False, engine="openpyxl")

    cluster_df = pd.DataFrame({
        "IDs": main_df["IDs"].values, "Favorable": main_df["Favorable"].values,
        "Cluster": full_clusters, "Mean_ARI": np.mean(bootstrap_ari_vs_full),
        "Optimism_Corrected_Silhouette": optimism_corrected_silhouette,
        "Optimism_Corrected_Modularity": corrected_modularity,
    })
    if missing_count > 0:
        cluster_df["Mean_ARI_Between_Imputations"] = mean_ari_imputations
    if "WLST" in main_df.columns:
        cluster_df["WLST"] = main_df["WLST"].values
    cluster_df.to_excel(os.path.join(OUTPUT_DIR, "leiden_clusters_harrell.xlsx"),
                        index=False, engine="openpyxl")

    if missing_count > 0:
        pd.DataFrame({
            "Imputation": [r["imputation"] for r in imputation_results],
            "N_Clusters": [r["n_clusters"] for r in imputation_results],
            "Silhouette": [r["silhouette"] for r in imputation_results],
            "Modularity": [r["modularity"] for r in imputation_results],
        }).to_excel(os.path.join(OUTPUT_DIR, "imputation_stability_check.xlsx"),
                    index=False, engine="openpyxl")
        for m, X_imp in enumerate(imputed_datasets):
            imp_df = pd.DataFrame(X_imp, columns=feature_columns)
            imp_df.insert(0, "IDs", main_df["IDs"].values)
            imp_df.insert(1, "Favorable", main_df["Favorable"].values)
            imp_df.to_excel(os.path.join(OUTPUT_DIR, f"imputed_values_imputation_{m + 1}.xlsx"),
                            index=False, engine="openpyxl")

    print(f"[{domain}] saved to {OUTPUT_DIR}")
    return {"Domain": domain, **summary}

# =============================================================================
# LOOP OVER DOMAINS
# =============================================================================
all_rows, failures = [], {}
for domain in DOMAINS:
    try:
        row = run_domain(domain)
        if row is not None:
            all_rows.append(row)
    except Exception as e:
        failures[domain] = repr(e)
        print(f"\n!!! [{domain}] FAILED: {e!r}")
        traceback.print_exc()

if all_rows:
    os.makedirs(OUT_ROOT, exist_ok=True)
    pd.DataFrame(all_rows).to_excel(os.path.join(OUT_ROOT, "all_domains_summary.xlsx"),
                                    index=False, engine="openpyxl")
    print(f"\nCombined summary saved: {os.path.join(OUT_ROOT, 'all_domains_summary.xlsx')}")
if failures:
    print("\nFailed domains:", failures)
