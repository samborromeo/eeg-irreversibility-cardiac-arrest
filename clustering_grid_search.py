"""
Grid search over the clustering hyperparameters of each stage (number of
PCA components, KNN-graph k, Leiden resolution), selecting the combination
with the highest mean bootstrap adjusted Rand index (ARI), as described in
the Methods. The winner of each stage is re-validated with 500 bootstrap
resamples.

KNN imputation is part of the pipeline but is a no-op here: the stage
features have no missing values.

Input:  config.FEATURE_WORKBOOK, one sheet per stage
Output: RESULTS_DIR/grid_search/<stage>/
            best_solution_summary.xlsx      winning hyperparameters (read by later scripts)
            final_cluster_assignments.xlsx  Leiden labels of the winning model
            grid_search_all_results.xlsx, grid_search_top10.xlsx
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score
import igraph as ig
import leidenalg as la
from tqdm import tqdm
import itertools
import warnings

import config

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================
SHEETS = config.STAGES

def impute_and_preprocess(X_raw, k_impute, n_components, random_state=42):
    """Impute, scale, and PCA-reduce data."""
    # Impute
    if np.isnan(X_raw).sum() > 0:
        imputer = KNNImputer(n_neighbors=k_impute)
        X_imputed = imputer.fit_transform(X_raw)
    else:
        X_imputed = X_raw.copy()

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    # PCA
    pca = PCA(n_components=n_components, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)

    return X_pca

def build_knn_graph(data_matrix, k_neighbors):
    """Build the KNN graph, edge weight 1 / (1 + Euclidean distance).
    k counts the patient itself: kneighbors() returns each point as its own
    first neighbour (j = 0), which is skipped, so every patient is linked to
    its k - 1 nearest other patients (k = 11 -> 10 neighbours)."""
    nbrs = NearestNeighbors(n_neighbors=k_neighbors, metric='euclidean').fit(data_matrix)
    distances, indices = nbrs.kneighbors(data_matrix)

    edges = []
    weights = []
    for i in range(len(data_matrix)):
        for j in range(1, k_neighbors):
            neighbor_idx = indices[i, j]
            distance = distances[i, j]
            edges.append((i, neighbor_idx))
            weights.append(1.0 / (1.0 + distance))

    g = ig.Graph()
    g.add_vertices(len(data_matrix))
    g.add_edges(edges)
    g.es['weight'] = weights
    return g

def perform_clustering(data_matrix, k_neighbors, resolution, seed=42):
    """Perform Leiden clustering."""
    g = build_knn_graph(data_matrix, k_neighbors)

    partition = la.find_partition(
        g,
        la.RBConfigurationVertexPartition,
        weights='weight',
        resolution_parameter=resolution,
        seed=seed
    )

    optimiser = la.Optimiser()
    optimiser.optimise_partition(partition, n_iterations=-1)

    return np.array(partition.membership)

def bootstrap_ari(X_pca, full_clusters, k_neighbors, resolution, n_bootstrap, random_state=42):
    """
    Run Harrell-style bootstrap and return mean ARI, optimism, and cluster count stats.
    """
    n_patients = X_pca.shape[0]
    n_components = X_pca.shape[1]
    n_clusters_full = len(np.unique(full_clusters))
    full_silhouette = silhouette_score(X_pca, full_clusters) if n_clusters_full > 1 else np.nan

    ari_scores = []
    optimism_scores = []
    boot_cluster_counts = []

    np.random.seed(random_state)

    for _ in range(n_bootstrap):
        boot_idx = np.random.choice(n_patients, size=n_patients, replace=True)
        boot_pca = X_pca[boot_idx, :]

        boot_clusters = perform_clustering(boot_pca, k_neighbors, resolution, seed=random_state)
        n_boot_clusters = len(np.unique(boot_clusters))
        boot_cluster_counts.append(n_boot_clusters)

        # Project full data onto bootstrap cluster centers
        boot_centers = np.zeros((n_boot_clusters, n_components))
        for cid in np.unique(boot_clusters):
            mask = boot_clusters == cid
            boot_centers[cid] = boot_pca[mask].mean(axis=0)

        dists = np.zeros((n_patients, n_boot_clusters))
        for j in range(n_boot_clusters):
            dists[:, j] = np.linalg.norm(X_pca - boot_centers[j], axis=1)
        projected = np.argmin(dists, axis=1)

        ari = adjusted_rand_score(full_clusters, projected)
        ari_scores.append(ari)

        if len(np.unique(projected)) > 1 and not np.isnan(full_silhouette):
            boot_sil = silhouette_score(X_pca, projected)
            optimism_scores.append(boot_sil - full_silhouette)

    mean_ari = np.mean(ari_scores)
    sd_ari = np.std(ari_scores)
    mean_optimism = np.mean(optimism_scores) if optimism_scores else np.nan
    corrected_silhouette = full_silhouette - mean_optimism if not np.isnan(mean_optimism) else np.nan
    mean_boot_clusters = np.mean(boot_cluster_counts)
    sd_boot_clusters = np.std(boot_cluster_counts)

    return {
        'mean_ari': mean_ari,
        'sd_ari': sd_ari,
        'mean_optimism': mean_optimism,
        'full_silhouette': full_silhouette,
        'corrected_silhouette': corrected_silhouette,
        'n_clusters_full': n_clusters_full,
        'mean_boot_clusters': mean_boot_clusters,
        'sd_boot_clusters': sd_boot_clusters,
        'ari_scores': ari_scores
    }

for sheet in SHEETS:

    OUTPUT_DIR = config.stage_dir("grid_search", sheet)
    RANDOM_STATE = 42
    N_BOOTSTRAP = 100          # Iterations during grid search
    N_BOOTSTRAP_FINAL = 500    # Iterations for final validation on winner

    # Grid search space
    K_IMPUTE_VALUES     = [3, 4, 5]
    K_GRAPH_VALUES      = [6, 7, 8, 9, 10, 11, 12]
    RESOLUTION_VALUES   = [0.5, 0.6, 0.7, 0.8]
    N_COMPONENTS_VALUES = [4, 5, 6]

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # =============================================================================
    # HELPER FUNCTIONS
    # =============================================================================

    # =============================================================================
    # LOAD DATA
    # =============================================================================
    print("=" * 80)
    print("LEIDEN CLUSTERING GRID SEARCH")
    print("=" * 80)
    print()

    print("Loading data...")
    main_df = config.load_stage(sheet)
    main_df = main_df.dropna(subset=['Favorable']).reset_index(drop=True)
    n_patients = len(main_df)
    print(f"Loaded: {n_patients} patients")

    feature_columns = config.feature_columns(main_df)
    print(f"Features: {len(feature_columns)}")

    X_raw = main_df[feature_columns].values
    y_true = main_df['Favorable'].values   # descriptive only; never used for clustering

    missing_count = np.isnan(X_raw).sum()
    print(f"Missing values: {missing_count} ({missing_count/X_raw.size*100:.2f}%)")

    # =============================================================================
    # GRID SEARCH
    # =============================================================================
    combinations = list(itertools.product(
        K_IMPUTE_VALUES,
        K_GRAPH_VALUES,
        RESOLUTION_VALUES,
        N_COMPONENTS_VALUES
    ))

    total = len(combinations)
    print(f"\nGrid search: {len(K_IMPUTE_VALUES)} k_impute × {len(K_GRAPH_VALUES)} k_graph × "
        f"{len(RESOLUTION_VALUES)} resolution × {len(N_COMPONENTS_VALUES)} n_components "
        f"= {total} combinations")
    print(f"Bootstrap iterations per combination: {N_BOOTSTRAP}")
    print(f"Total clustering runs: {total * N_BOOTSTRAP:,}")
    print()
    print("=" * 80)
    print("RUNNING GRID SEARCH...")
    print("=" * 80)

    results = []

    for combo_idx, (k_impute, k_graph, resolution, n_components) in enumerate(tqdm(combinations, desc="Grid search")):
        try:
            # Preprocess
            X_pca = impute_and_preprocess(X_raw, k_impute, n_components, RANDOM_STATE)

            # Full data clustering
            np.random.seed(RANDOM_STATE)
            full_clusters = perform_clustering(X_pca, k_graph, resolution, seed=RANDOM_STATE)
            n_clusters = len(np.unique(full_clusters))

            # Skip degenerate solutions
            if n_clusters < 2:
                results.append({
                    'k_impute': k_impute, 'k_graph': k_graph,
                    'resolution': resolution, 'n_components': n_components,
                    'n_clusters': n_clusters, 'mean_ari': np.nan,
                    'sd_ari': np.nan, 'full_silhouette': np.nan,
                    'corrected_silhouette': np.nan, 'mean_optimism': np.nan,
                    'mean_boot_clusters': np.nan, 'sd_boot_clusters': np.nan,
                    'status': 'SKIPPED_1_CLUSTER'
                })
                continue

            # Bootstrap validation
            boot_results = bootstrap_ari(
                X_pca, full_clusters, k_graph, resolution,
                N_BOOTSTRAP, RANDOM_STATE
            )

            results.append({
                'k_impute': k_impute,
                'k_graph': k_graph,
                'resolution': resolution,
                'n_components': n_components,
                'n_clusters': n_clusters,
                'mean_ari': boot_results['mean_ari'],
                'sd_ari': boot_results['sd_ari'],
                'full_silhouette': boot_results['full_silhouette'],
                'corrected_silhouette': boot_results['corrected_silhouette'],
                'mean_optimism': boot_results['mean_optimism'],
                'mean_boot_clusters': boot_results['mean_boot_clusters'],
                'sd_boot_clusters': boot_results['sd_boot_clusters'],
                'status': 'OK'
            })

        except Exception as e:
            results.append({
                'k_impute': k_impute, 'k_graph': k_graph,
                'resolution': resolution, 'n_components': n_components,
                'n_clusters': np.nan, 'mean_ari': np.nan,
                'sd_ari': np.nan, 'full_silhouette': np.nan,
                'corrected_silhouette': np.nan, 'mean_optimism': np.nan,
                'mean_boot_clusters': np.nan, 'sd_boot_clusters': np.nan,
                'status': f'ERROR: {str(e)}'
            })

    # =============================================================================
    # RESULTS ANALYSIS
    # =============================================================================
    results_df = pd.DataFrame(results)
    valid_df = results_df[results_df['status'] == 'OK'].copy()

    print(f"\n{'='*80}")
    print("GRID SEARCH COMPLETE")
    print('='*80)
    print(f"Total combinations run: {total}")
    print(f"Valid solutions: {len(valid_df)}")
    print(f"Skipped/errored: {total - len(valid_df)}")

    # Find winner by mean ARI
    best_idx = valid_df['mean_ari'].idxmax()
    best = valid_df.loc[best_idx]

    print(f"\n{'='*80}")
    print("BEST COMBINATION (by Mean ARI)")
    print('='*80)
    print(f"  k_impute:     {int(best['k_impute'])}")
    print(f"  k_graph:      {int(best['k_graph'])}")
    print(f"  resolution:   {best['resolution']}")
    print(f"  n_components: {int(best['n_components'])}")
    print(f"  n_clusters:   {int(best['n_clusters'])}")
    print(f"  Mean ARI:     {best['mean_ari']:.4f} ± {best['sd_ari']:.4f}")
    print(f"  Silhouette:   {best['full_silhouette']:.4f}")
    print(f"  Corrected:    {best['corrected_silhouette']:.4f}")
    print(f"  Optimism:     {best['mean_optimism']:.4f}")
    print(f"  Boot clusters:{best['mean_boot_clusters']:.1f} ± {best['sd_boot_clusters']:.1f}")

    # Top 10
    print(f"\n{'='*80}")
    print("TOP 10 COMBINATIONS BY MEAN ARI")
    print('='*80)
    top10 = valid_df.nlargest(10, 'mean_ari')[
        ['k_impute', 'k_graph', 'resolution', 'n_components',
        'n_clusters', 'mean_ari', 'sd_ari', 'corrected_silhouette', 'mean_boot_clusters']
    ].reset_index(drop=True)
    print(top10.to_string(index=True))

    # =============================================================================
    # FINAL VALIDATION ON WINNER
    # =============================================================================
    print(f"\n{'='*80}")
    print(f"FINAL VALIDATION ON WINNER (n={N_BOOTSTRAP_FINAL} bootstraps)")
    print('='*80)

    best_k_impute     = int(best['k_impute'])
    best_k_graph      = int(best['k_graph'])
    best_resolution   = best['resolution']
    best_n_components = int(best['n_components'])

    X_pca_best = impute_and_preprocess(X_raw, best_k_impute, best_n_components, RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    final_clusters = perform_clustering(X_pca_best, best_k_graph, best_resolution, seed=RANDOM_STATE)

    final_boot = bootstrap_ari(
        X_pca_best, final_clusters, best_k_graph, best_resolution,
        N_BOOTSTRAP_FINAL, RANDOM_STATE
    )

    print(f"\nFinal Validation Results:")
    print(f"  Mean ARI:            {final_boot['mean_ari']:.4f} ± {final_boot['sd_ari']:.4f}")
    print(f"  Apparent silhouette: {final_boot['full_silhouette']:.4f}")
    print(f"  Optimism:            {final_boot['mean_optimism']:.4f}")
    print(f"  Corrected silhouette:{final_boot['corrected_silhouette']:.4f}")
    print(f"  N clusters (full):   {final_boot['n_clusters_full']}")
    print(f"  Boot clusters:       {final_boot['mean_boot_clusters']:.1f} ± {final_boot['sd_boot_clusters']:.1f}")

    # Cluster breakdown
    print(f"\nCluster Breakdown (final solution):")
    print("=" * 60)
    for cluster_id in sorted(np.unique(final_clusters)):
        mask = final_clusters == cluster_id
        n = mask.sum()
        n_fav = ((final_clusters == cluster_id) & (y_true == 1)).sum()
        n_unfav = ((final_clusters == cluster_id) & (y_true == 0)).sum()
        print(f"  Cluster {cluster_id}: n={n:2d} | Favorable={n_fav} ({n_fav/n*100:.1f}%) | Unfavorable={n_unfav} ({n_unfav/n*100:.1f}%)")

    # =============================================================================
    # SAVE RESULTS
    # =============================================================================
    print(f"\n{'='*80}")
    print("SAVING RESULTS")
    print('='*80)

    # Full grid search results sorted by ARI
    results_df_sorted = results_df.sort_values('mean_ari', ascending=False)
    results_df_sorted.to_excel(
        os.path.join(OUTPUT_DIR, "grid_search_all_results.xlsx"),
        index=False, engine='openpyxl'
    )
    print("✓ Saved full grid search results")

    # Top 10
    top10.to_excel(
        os.path.join(OUTPUT_DIR, "grid_search_top10.xlsx"),
        index=False, engine='openpyxl'
    )
    print("✓ Saved top 10 results")

    # Final cluster assignments
    cluster_df = pd.DataFrame({
        'IDs': main_df['IDs'].values,
        'Favorable': y_true,
        'Cluster': final_clusters,
        'WLST': main_df['WLST'].values if 'WLST' in main_df.columns else np.nan,
        'Discharge_CPC': main_df['Discharge_CPC'].values if 'Discharge_CPC' in main_df.columns else np.nan,
    })
    cluster_df.to_excel(
        os.path.join(OUTPUT_DIR, "final_cluster_assignments.xlsx"),
        index=False, engine='openpyxl'
    )
    print("✓ Saved final cluster assignments")

    # Summary of best solution
    summary_df = pd.DataFrame({
        'Metric': [
            'k_impute', 'k_graph', 'resolution', 'n_components',
            'n_clusters', 'mean_ari', 'sd_ari',
            'full_silhouette', 'mean_optimism', 'corrected_silhouette',
            'mean_boot_clusters', 'sd_boot_clusters',
            'n_bootstrap_grid', 'n_bootstrap_final', 'n_patients'
        ],
        'Value': [
            best_k_impute, best_k_graph, best_resolution, best_n_components,
            final_boot['n_clusters_full'],
            final_boot['mean_ari'], final_boot['sd_ari'],
            final_boot['full_silhouette'], final_boot['mean_optimism'],
            final_boot['corrected_silhouette'],
            final_boot['mean_boot_clusters'], final_boot['sd_boot_clusters'],
            N_BOOTSTRAP, N_BOOTSTRAP_FINAL, n_patients
        ]
    })
    summary_df.to_excel(
        os.path.join(OUTPUT_DIR, "best_solution_summary.xlsx"),
        index=False, engine='openpyxl'
    )
    print("✓ Saved best solution summary")

    print(f"\n✨ All results saved to: {OUTPUT_DIR}")
    print(f"\nWorkflow: Grid({total} combos) → Best params → Final validation({N_BOOTSTRAP_FINAL} bootstraps)")
    print(f"Best: k_impute={best_k_impute}, k_graph={best_k_graph}, "
        f"resolution={best_resolution}, n_components={best_n_components} "
        f"→ ARI={final_boot['mean_ari']:.4f}")
