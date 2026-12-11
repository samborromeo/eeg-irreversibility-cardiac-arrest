"""
vif_mi_feature_selection.py
===========================
Staged VIF and/or kNN mutual-information (MI) variable clustering, with multiple imputation and validation.
(The "new_only" / staged form of the earlier VIFstep_MI script, with the MI neighbour count tuned by permutation.)

SELECTION  --selection-mode both | vif | mi
  both  stage s: VIF among the features first introduced at stage s, then MI clustering of the survivors
  vif   VIF only (no clustering)
  mi    MI clustering only (no VIF)
  Stages are independent: selected(s) = selected(s-1) + representatives of the features introduced at stage s.

MI VARIABLE CLUSTERING (per stage)
  1. columns are rank-transformed to (0, 1) (copula transform), so MI is invariant to monotone rescaling and
     its null depends only on (n, k)
  2. kNN (Kraskov) MI between every pair, symmetrised; distance = max(MI) - MI; hierarchical clustering
     (--linkage average | complete)
  3. cut (--cut-mode):
       permutation            MI >= tau, tau = family-wise (1 - alpha) permutation threshold
       k                      a fixed number of clusters (--n-feat-clusters, the original behaviour)
       gap (default)          the first big jump between consecutive merge heights (heights are divided by max(MI),
                              so the gap settings are scale-free): a gap is big if >= --gap-factor x the median gap
                              between merges and >= --gap-min. If the first big gap follows merge i
                              (1-based), the first i - 1 merges are kept: the merge immediately below the gap is
                              not kept, so a big gap after the first merge gives no merges. No big gap -> no merges. With --gap-floor permutation (default), a stage whose
                              strongest pair does not exceed the permutation tau gets no merges at all (the analogue of
                              "nothing merges until a high distance").
  4. representative (--representative pc1_r2 | medoid): highest R^2 with the cluster PC1 (original rule; ties ->
     lowest max |corr| with already selected features) or highest mean MI to the other members

TUNING THE kNN COUNT BY PERMUTATION (--mi-knn N to force a value instead)
  For every k in --mi-k-grid and every stage (VIF survivors on the posterior mean of --pilot-n pilot imputations):
    null  = MI between independent columns (permuted ranks) estimated with the same estimator
    tau_k = family-wise (1 - alpha) threshold for the largest of the p(p-1)/2 pairwise MIs
            (Sidak: single-pair null quantile at (1 - alpha)^(1/m); exponential tail when too few null draws)
    score = number of observed pairs with MI > tau_k (detection power under family-wise error control);
            ties -> mean z of the significant pairs, then max z, then larger k
  The k with the best score is used for that stage everywhere (ensemble, bootstrap, nulls).

IMPUTATION / VALIDATION
  imputation ensemble (IterativeImputer x K_VALUES x N_SEEDS) with the full staged selection on each,
  consensus feature set, reference clustering on the posterior mean, bootstrap ARI (imputation inside each
  resample), shuffle / gaussian permutation nulls through the full pipeline.

OUTPUTS (only those relevant to the mode)
  vifstep_validation.xlsx   summary, feature_fate, stage_summary, mi_knn_tuning, cut_threshold, clusters,
                            clusters_all_runs, vif_drops_by_run, jaccard_by_k, imputation_runs,
                            incomplete_feature_check, leiden_seed_check, boot_raw, perm_raw, config
  dendrogram_stage<s>.png, mi_knn_tuning_stage<s>.png, mi_null_stage<s>.png (+ .csv), merge_heights_stage<s>.png (gap)
  feature_selection_frequency.png, ari.png, null_distributions.png

MANUSCRIPT RUN (Supplementary Table S1; Results: Jaccard 0.86, permutation P = 0.01)
    python vif_mi_feature_selection.py
  The defaults below are the settings of that run: --selection-mode both --cut-mode gap --gap-factor 1.5
  (gap-min 0.05, permutation floor), 500 bootstrap resamples, 1,000 permutations, 6 x 50 imputations.
  Outputs used in the manuscript (vifstep_validation.xlsx):
    feature_fate / clusters        retained features and their clusters (Table S1)
    summary: reselect_jaccard_mean bootstrap Jaccard similarity of the re-selected vs the consensus set (0.86)
    summary: shuffle_p             permutation P of the pipeline silhouette against 1,000 column-shuffled
                                   datasets passed through the full selection + clustering pipeline (0.01)
  Inputs: three spreadsheets, one per stage, each holding all features up to that stage (see SHEETS). The
  third sheet of the manuscript run also contains `full_slopes`, a cross-day slope feature with 40 missing
  values; it is the only incomplete column and the reason the imputation ensemble is used. It is not part of
  the reported feature set and was excluded before patient clustering.
  The internal reference clustering of this script (K_GRAPH = 10, 4 PCs, resolution 0.8) is used only for the
  validation statistics above; the reported patient clustering is done by clustering_grid_search.py.

Other modes
    python vif_mi_feature_selection.py --quick                    # small, fast check run
    python vif_mi_feature_selection.py --selection-mode mi        # MI clustering only
    python vif_mi_feature_selection.py --selection-mode vif       # VIF only
    python vif_mi_feature_selection.py --cut-mode permutation     # cut at the family-wise permutation threshold
    python vif_mi_feature_selection.py --mi-knn 3 --cut-mode k    # fixed k for MI and a fixed number of clusters
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================
# One spreadsheet per stage, each with all features up to that stage (participant-level, one row per patient):
#   spectral; + complexity / connectivity; + irreversibility (and full_slopes in the manuscript run, see above)
SHEETS = [os.path.join(config.DATA_DIR, "freq_based_metrics_rda.xlsx"),
          os.path.join(config.DATA_DIR, "jaco+freq_rda.xlsx"),
          os.path.join(config.DATA_DIR, "jaco+freq+irr+slopes_rda.xlsx")]
SHEET_NAMES = ["spec", "spec+info", "spec+info+temp"]
OUTPUT_DIR = os.path.join(config.RESULTS_DIR, "feature_selection")
META_COLS = ["IDs", "Outcome", "WLST", "Discharge_CPC"]

K_GRAPH = 10                  # internal validation clustering only (see docstring); k counts the patient itself
RESOLUTION = 0.8
N_COMPONENTS = 4
VIF_THRESHOLD = 5.0

# ---- MI clustering ----
CUT_MODE = "gap"              # "permutation" | "k" | "gap"  (manuscript: gap)
N_FEAT_CLUSTERS = 8           # --cut-mode k
GAP_FACTOR = 1.5              # manuscript value; --cut-mode gap: a gap is big if >= GAP_FACTOR x the median gap between merges ...
GAP_MIN = 0.05                # ... and >= GAP_MIN (heights are divided by max(MI), so this is a fraction of it)
GAP_FLOOR = "permutation"     # "permutation": no merges if the strongest pair does not exceed tau | "none"
LINKAGE = "average"           # "average" (original) | "complete" (every pair in a cluster has MI >= the cut)
REPRESENTATIVE = "pc1_r2"     # "pc1_r2" (original) | "medoid"
MI_ALPHA = 0.05               # family-wise level of the permutation threshold
MI_K_GRID = [2, 3, 5, 7, 10, 15]
MI_K_FIXED = None             # a number forces the kNN count for every stage (no tuning)
MI_K_DEFAULT = 3              # fallback for stages with < 2 features to tune on
MI_NULL_PAIRS = 12000         # independent-pair MI draws behind every null (per n, k)
PILOT_N = 20                  # pilot imputations whose mean is used to tune k

# ---- imputation ensemble ----
K_VALUES = [3, 4, 5, 6, 7, 8]
N_SEEDS = 50
IMPUTE_MAX_ITER = 10
CONSENSUS_FREQ = 0.5
CONSENSUS_RULE = "frequency"

# ---- validation ----
N_BOOT = 500
N_PERM = 1000
OOB_KNN = 5
BOOT_RESELECT = True
NULL_TYPES = ["shuffle", "gaussian"]
SEED_SENSITIVITY_N = 20
RANDOM_STATE = 42
NULL_CODE = {"shuffle": 10, "gaussian": 11}

C_BLUE, C_ORANGE, C_GRAY, C_INK, C_RED = "#2a78d6", "#eb6834", "#c3c2b7", "#0b0b0b", "#d62728"

def load_raw(paths, names, outcome_col="Outcome"):
    """Read every sheet (dropna IDs/Outcome, first of duplicated IDs), align patients on IDs.
    Returns the RAW master matrix (NaNs kept), feature names, column indices of each stage's sheet,
    the stage names per feature (step at which a feature is first introduced) and the patient IDs."""
    frames, stage_cols = [], []
    for path, name in zip(paths, names):
        df = pd.read_excel(path, engine="openpyxl").dropna(subset=["IDs", outcome_col])
        n_dup = int(df["IDs"].duplicated().sum())
        df = df.drop_duplicates("IDs").set_index("IDs")
        feats = [c for c in df.columns if c not in META_COLS]
        frames.append(df[feats].astype(float))
        stage_cols.append(feats)
        print(f"  ok {name}: {len(df)} patients, {len(feats)} features, "
              f"{int(df[feats].isna().sum().sum())} missing values"
              + (f", {n_dup} duplicated IDs dropped" if n_dup else ""))
    common = set(frames[0].index)
    for f in frames[1:]:
        common &= set(f.index)
    ids = [i for i in frames[-1].index if i in common]
    for name, f in zip(names, frames):
        lost = len(f) - len(ids)
        if lost:
            print(f"  ! {name}: {lost} patients are not in every sheet and were dropped")
    if len(ids) < 30:
        raise SystemExit(f"Only {len(ids)} patients shared by all sheets - check the IDs column.")
    all_names = []
    for feats in stage_cols:
        for c in feats:
            if c not in all_names:
                all_names.append(c)
    cols = []
    for c in all_names:
        srcs = [f.loc[ids, c].to_numpy() for f in frames if c in f.columns]
        if any(not np.allclose(srcs[0], s, equal_nan=True) for s in srcs[1:]):
            print(f"  ! feature '{c}' differs between sheets; using the last sheet's values")
        cols.append(srcs[-1])
    X = np.column_stack(cols)
    midx = {c: i for i, c in enumerate(all_names)}
    stage_idx = [[midx[c] for c in feats] for feats in stage_cols]
    return X, all_names, stage_cols, stage_idx, ids

def imputer_seed(k, s):
    return int(np.random.SeedSequence([RANDOM_STATE, int(k), int(s)]).generate_state(1)[0] % (2 ** 31 - 1))

def impute_rows(R, k, seed, other=None):
    """Fit IterativeImputer(BayesianRidge, sample_posterior=True) on R (NaNs allowed) and return the
    imputed R and, if given, `other` imputed with the FITTED imputer (no information flows back from
    `other`). Values are clipped to the observed range of R. No NaNs anywhere -> returned unchanged."""
    if not np.isnan(R).any() and (other is None or not np.isnan(other).any()):
        return R.copy(), (None if other is None else other.copy())
    p = R.shape[1]
    with np.errstate(all="ignore"):
        lo, hi = np.nanmin(R, axis=0), np.nanmax(R, axis=0)
    lo, hi = np.where(np.isfinite(lo), lo, -np.inf), np.where(np.isfinite(hi), hi, np.inf)
    imp = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, max_iter=IMPUTE_MAX_ITER,
                           n_nearest_features=min(int(k), p - 1), initial_strategy="mean",
                           skip_complete=True, keep_empty_features=True, min_value=lo, max_value=hi,
                           random_state=seed)
    Xi = imp.fit_transform(R)
    Xo = imp.transform(other) if other is not None else None
    return Xi, Xo

def vif_values(Xlin):
    R = np.nan_to_num(np.corrcoef(Xlin, rowvar=False))
    np.fill_diagonal(R, 1.0)
    try:
        Rinv = np.linalg.inv(R + 1e-10 * np.eye(len(R)))
    except np.linalg.LinAlgError:
        Rinv = np.linalg.pinv(R)
    return np.diag(Rinv)

def prune_vif(Xs, names, threshold):
    """Greedy VIF pruning over ALL given columns: drop the highest-VIF column (ties -> first), recompute,
    repeat until every VIF is below `threshold`. Returns (indices kept, names dropped)."""
    active = list(range(len(names)))
    dropped = []
    while len(active) >= 2:
        v = vif_values(Xs[:, active])
        if v.max() < threshold:
            break
        k = int(np.argmax(v))
        dropped.append(names[active[k]])
        active.pop(k)
    gone = set(dropped)
    keep = [i for i, n in enumerate(names) if n not in gone]
    return keep, dropped

def cluster_r2(Xc):
    if Xc.shape[1] == 1:
        return np.array([1.0])
    pc1 = PCA(n_components=1, random_state=RANDOM_STATE).fit_transform(Xc).ravel()
    r2 = np.zeros(Xc.shape[1])
    for j in range(Xc.shape[1]):
        f = Xc[:, j]
        ss_tot = np.sum((f - f.mean()) ** 2)
        if ss_tot == 0:
            continue
        slope = np.dot(pc1, f) / np.dot(pc1, pc1)
        resid = f - slope * pc1
        r2[j] = 1.0 - np.dot(resid, resid) / ss_tot
    return r2

def _factor(R):
    w, V = np.linalg.eigh(np.nan_to_num(R))
    return V * np.sqrt(np.clip(w, 0, None))

def build_null_models(Xraw):
    R = pd.DataFrame(Xraw).corr().to_numpy()          # pairwise-complete correlations
    R = np.nan_to_num(R)
    np.fill_diagonal(R, 1.0)
    return dict(A_gauss=_factor(R), nan_mask=np.isnan(Xraw))

def draw_null(kind, ctx, rng):
    X = ctx["Xraw"]
    n, p = X.shape
    if kind == "shuffle":          # each column (with its NaNs) permuted independently
        return np.column_stack([rng.permutation(X[:, j]) for j in range(p)])
    if kind == "gaussian":         # same correlation matrix, no subgroups, same NaN mask
        Z = rng.standard_normal((n, p)) @ ctx["null_models"]["A_gauss"].T
        Z[ctx["null_models"]["nan_mask"]] = np.nan
        return Z
    raise ValueError(kind)

def ensemble_job(item, ctx):
    """One imputation (k, seed): impute, run the full selection, cluster."""
    warnings.filterwarnings("ignore")
    k, s = item
    Xi, _ = impute_rows(ctx["Xraw"], k, imputer_seed(k, s))
    fit = fit_from_imputed(Xi, ctx, RANDOM_STATE)
    return dict(k=k, seed=s, Xi=Xi, selected=fit["selected"], info=fit["info"], ok=fit["ok"],
                silhouette=fit.get("silhouette", np.nan), n_clusters=fit.get("n_clusters", 0),
                labels=fit.get("labels"))

def recluster_job(m, ctx):
    """Cluster imputation m with the consensus feature set; ARI vs the reference clustering."""
    warnings.filterwarnings("ignore")
    fit = fit_from_imputed(ctx["ens"][m]["Xi"], ctx, RANDOM_STATE, selected=ctx["consensus"])
    ari = adjusted_rand_score(ctx["ref_labels"], fit["labels"]) if fit["ok"] else np.nan
    return dict(run=m, cons_silhouette=fit.get("silhouette", np.nan), cons_n_clusters=fit.get("n_clusters", 0),
                cons_ari_vs_ref=ari)

def boot_job(b, ctx):
    warnings.filterwarnings("ignore")
    P, Xraw = ctx["P"], ctx["Xraw"]
    n = len(Xraw)
    rng = np.random.default_rng([P["seed"], 1, b])
    idx = rng.integers(0, n, n)
    uniq = np.unique(idx)
    oob = np.setdiff1d(np.arange(n), uniq)
    seed = int(rng.integers(0, 2 ** 31 - 1))
    k = int(rng.choice(P["k_values"]))
    imp_seed = int(rng.integers(0, 2 ** 31 - 1))
    Xi_fit, Xi_oob = impute_rows(Xraw[uniq], k, imp_seed, other=Xraw[oob] if len(oob) else None)
    ref_lab, ref_sel = ctx["ref_labels"], ctx["consensus"]
    modes = [("fixed", ref_sel)] + ([("reselect", None)] if P["boot_reselect"] else [])
    rows = []
    for mode, sel in modes:
        rec = dict(mode=mode, boot=b, n_fit=len(uniq), n_oob=len(oob), ari_inbag=np.nan, ari_oob=np.nan,
                   n_clusters=0, n_selected=0, jaccard=np.nan, error="")
        try:
            fit = fit_from_imputed(Xi_fit, ctx, seed, selected=sel)
            rec["n_selected"] = len(fit["selected"])
            if fit["ok"]:
                rec["ari_inbag"] = adjusted_rand_score(ref_lab[uniq], fit["labels"])
                rec["n_clusters"] = fit["n_clusters"]
                if len(oob) >= 5:
                    Zo = fit["pca"].transform(fit["scaler"].transform(Xi_oob)[:, fit["sel_idx"]])
                    knn = KNeighborsClassifier(n_neighbors=min(P["oob_knn"], len(fit["Z"])))
                    pred = knn.fit(fit["Z"], fit["labels"]).predict(Zo)
                    rec["ari_oob"] = adjusted_rand_score(ref_lab[oob], pred)
                if mode == "reselect":
                    a, c = set(fit["selected"]), set(ref_sel)
                    rec["jaccard"] = len(a & c) / len(a | c) if (a | c) else np.nan
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        rows.append(rec)
    return rows

def perm_job(i, ctx):
    warnings.filterwarnings("ignore")
    P = ctx["P"]
    rows = []
    for kind in P["null_types"]:
        rng = np.random.default_rng([P["seed"], NULL_CODE[kind], i])
        Xn = draw_null(kind, ctx, rng)
        k = int(rng.choice(P["k_values"]))
        imp_seed = int(rng.integers(0, 2 ** 31 - 1))
        seed = int(rng.integers(0, 2 ** 31 - 1))
        rec = dict(null=kind, perm=i, silhouette=np.nan, n_clusters=0, n_selected=0, error="")
        try:
            Xi, _ = impute_rows(Xn, k, imp_seed)
            fit = fit_from_imputed(Xi, ctx, seed)
            rec["n_selected"] = len(fit["selected"])
            if fit["ok"]:
                rec["silhouette"], rec["n_clusters"] = fit["silhouette"], fit["n_clusters"]
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        rows.append(rec)
    return rows

def pmap(func, items, ctx, n_jobs, desc):
    items = list(items)
    res = Parallel(n_jobs=n_jobs)(delayed(func)(it, ctx) for it in tqdm(items, desc=desc))
    return res

def jaccard_matrix(S):
    """S: boolean (runs x features). Pairwise Jaccard between runs."""
    S = S.astype(float)
    inter = S @ S.T
    sz = S.sum(1)
    union = sz[:, None] + sz[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 1.0)

def jaccard_by_k(J, ks):
    ks = np.asarray(ks)
    uniq = sorted(set(ks.tolist()))
    M = np.zeros((len(uniq), len(uniq)))
    for a, ka in enumerate(uniq):
        for b, kb in enumerate(uniq):
            block = J[np.ix_(ks == ka, ks == kb)]
            if ka == kb:
                m = ~np.eye(len(block), dtype=bool)
                M[a, b] = block[m].mean() if m.any() else np.nan
            else:
                M[a, b] = block.mean()
    return pd.DataFrame(M, index=[f"k={k}" for k in uniq], columns=[f"k={k}" for k in uniq])

def incomplete_feature_check(ctx, ens):
    """For every feature with missing values: its VIF inside its own VIFstep block (a) on observed rows only
    (rows where the whole block is observed), (b) on the posterior-mean imputed data, (c) across the
    imputations (mean / min / max)."""
    Xraw, names, P = ctx["Xraw"], ctx["names"], ctx["P"]
    miss = np.where(np.isnan(Xraw).any(0))[0]
    first_step, seen = {}, set()
    for s, cols in enumerate(ctx["stage_cols"]):
        for c in cols:
            if c not in seen:
                first_step[c] = s
                seen.add(c)
    rows = []
    for j in miss:
        f = names[j]
        s = first_step[f]
        block = [c for c in ctx["stage_cols"][s] if first_step[c] == s]
        bix = [ctx["midx"][c] for c in block]
        pos = block.index(f)
        obs = ~np.isnan(Xraw[:, bix]).any(1)
        n_obs = int(obs.sum())
        v_obs = np.nan
        if n_obs > len(bix) + 2:
            v_obs = vif_values(StandardScaler().fit_transform(Xraw[obs][:, bix]))[pos]
        vs = np.array([vif_values(StandardScaler().fit_transform(m["Xi"][:, bix]))[pos] for m in ens])
        vbar = vif_values(StandardScaler().fit_transform(ctx["Xbar"][:, bix]))[pos]
        rows.append(dict(feature=f, step=s + 1, n_block_features=len(bix), pct_missing=round(100 * np.isnan(Xraw[:, j]).mean(), 1),
                         n_rows_observed_block=n_obs, vif_observed_rows_only=v_obs, vif_posterior_mean=vbar,
                         vif_imputations_mean=vs.mean(), vif_imputations_min=vs.min(), vif_imputations_max=vs.max(),
                         share_imputations_vif_ge_threshold=float((vs >= P["vif_threshold"]).mean())))
    return pd.DataFrame(rows)

def plot_ari(boot_df, path):
    modes = [m for m in ("fixed", "reselect") if (boot_df["mode"] == m).any()]
    colors = {"fixed": C_BLUE, "reselect": C_ORANGE}
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), sharey=True)
    for ax, (col, title) in zip(axes, [("ari_inbag", "Patients in the resample"), ("ari_oob", "Held-out (out-of-bag) patients")]):
        for mi, m in enumerate(modes):
            x = boot_df[boot_df["mode"] == m][col].dropna()
            if not len(x):
                continue
            lo, hi = np.percentile(x, [2.5, 97.5])
            ax.plot([lo, hi], [mi, mi], color=colors[m], lw=2)
            ax.plot(x.mean(), mi, "o", color=colors[m], ms=8)
        ax.set_yticks(range(len(modes)))
        ax.set_yticklabels(["features fixed" if m == "fixed" else "features re-selected" for m in modes])
        ax.set_xlim(0, 1)
        ax.set_xlabel("ARI vs reference clusters (dot = mean, line = 2.5-97.5%)")
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_nulls(perm_df, stat, ref_sil, summary, null_types, path):
    allv = [stat, ref_sil] + list(perm_df["silhouette"].dropna())
    bins = np.linspace(np.nanmin(allv) - 0.02, np.nanmax(allv) + 0.02, 31)
    fig, axes = plt.subplots(len(null_types), 1, figsize=(6.5, 1.9 * len(null_types) + 0.6), squeeze=False, sharex=True)
    for r, kind in enumerate(null_types):
        ax = axes[r][0]
        s = perm_df[perm_df["null"] == kind]["silhouette"].dropna()
        ax.hist(s, bins=bins, color=C_GRAY)
        ax.axvline(stat, color=C_BLUE, lw=2)
        ax.axvline(ref_sil, color=C_ORANGE, lw=1.5, ls="--")
        ax.set_title(f"{kind}: real median {stat:.3f} (dashed = consensus reference {ref_sil:.3f}) | null "
                     f"{summary[f'{kind}_null_mean']:.3f} +/- {summary[f'{kind}_null_sd']:.3f} | p = {summary[f'{kind}_p']:.3f}",
                     loc="left", fontsize=8.5)
        ax.set_yticks([])
    axes[-1][0].set_xlabel("Silhouette")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

# =============================================================================
# MI MACHINERY: copula transform, kNN-MI matrix, permutation null, family-wise threshold, k tuning
# =============================================================================
_MI_NULL = {}

def uniformize(X):
    """Rank-transform every column to (0, 1)."""
    return np.column_stack([rankdata(X[:, j]) for j in range(X.shape[1])]) / (X.shape[0] + 1.0)

def build_mi_matrix(U, k, seed=RANDOM_STATE):
    """Every column against every column (kNN / Kraskov), symmetrised by averaging."""
    p = U.shape[1]
    M = np.zeros((p, p))
    for i in range(p):
        M[i, :] = mutual_info_regression(U, U[:, i], n_neighbors=int(k), random_state=seed)
    M = (M + M.T) / 2.0
    np.fill_diagonal(M, 0.0)
    return M

def _nbin(n, width=4):
    return int(max(width, round(n / width) * width))

def _null_block(n, k, q, seed):
    rng = np.random.default_rng(seed)
    x = np.arange(1, n + 1) / (n + 1.0)
    U = np.column_stack([rng.permutation(x) for _ in range(q)])
    return build_mi_matrix(U, k)[np.triu_indices(q, 1)]

def mi_null(n, k, n_pairs, n_jobs=1):
    """Permutation null of the pairwise MI: independent columns (permuted ranks), same estimator, same
    symmetrisation. Built from blocks of 40 independent columns (780 pairs each). Cached per (n bin, k)."""
    key = (_nbin(n), int(k), int(n_pairs))
    if key not in _MI_NULL:
        q = 40
        nb = max(1, int(np.ceil(n_pairs / (q * (q - 1) // 2))))
        seeds = [int(s) for s in np.random.SeedSequence([RANDOM_STATE, key[0], key[1]]).generate_state(nb)]
        blocks = Parallel(n_jobs=n_jobs)(delayed(_null_block)(key[0], key[1], q, s) for s in seeds)
        _MI_NULL[key] = np.sort(np.concatenate(blocks))
    return _MI_NULL[key]

def mi_tau(n, p, k, alpha, n_pairs, min_exceed=20, n_jobs=1):
    """Family-wise threshold for the largest of m = p(p-1)/2 pairwise MIs under independence (Sidak):
    single-pair null quantile at (1 - alpha)^(1/m). Empirical when the null has >= min_exceed draws beyond that
    quantile, otherwise an exponential tail fitted to the top draws. Returns (tau, null mean, null sd, method)."""
    null = mi_null(n, k, n_pairs, n_jobs)
    m = max(p * (p - 1) // 2, 1)
    level = (1.0 - alpha) ** (1.0 / m)
    tail, N = 1.0 - level, len(null)
    if N * tail >= min_exceed:
        tau, how = float(np.quantile(null, level, method="higher")), "empirical"
    else:
        u = float(np.quantile(null, 1.0 - min_exceed / N))
        exc = null[null > u] - u
        beta = float(exc.mean()) if len(exc) else 1e-6
        tau, how = float(u + beta * np.log((min_exceed / N) / tail)), "exp-tail"
    return tau, float(null.mean()), float(null.std()), how

def tune_mi_k(X, k_grid, alpha, n_pairs, n_jobs=1):
    """Pick the kNN count that detects the most dependent pairs under family-wise permutation control."""
    n, p = X.shape
    if p < 2:
        return None, pd.DataFrame()
    U, iu, rows = uniformize(X), np.triu_indices(p, 1), []
    for k in k_grid:
        if k >= n - 2:
            continue
        v = build_mi_matrix(U, k)[iu]
        tau, mu, sd, how = mi_tau(n, p, k, alpha, n_pairs, n_jobs=n_jobs)
        z = (v - mu) / sd
        sig = v > tau
        rows.append(dict(k=int(k), n=n, p=p, n_pairs=len(v), tau=tau, null_mean=mu, null_sd=sd, tail=how,
                         n_sig=int(sig.sum()), mean_z_sig=float(z[sig].mean()) if sig.any() else 0.0,
                         max_z=float(z.max()), observed_max_mi=float(v.max())))
    df = pd.DataFrame(rows)
    best = df.sort_values(["n_sig", "mean_z_sig", "max_z", "k"], ascending=False).iloc[0]
    df["selected"] = df["k"] == best["k"]
    return int(best["k"]), df

def boot_sizes(n, n_boot, seed):
    out = []
    for b in range(n_boot):
        rng = np.random.default_rng([seed, 1, b])
        out.append(len(np.unique(rng.integers(0, n, n))))
    return out

def warm_mi_nulls(n_list, k_list, n_pairs, n_jobs):
    """Build every null needed later in the main process, so the parallel workers only read the cache."""
    for nb in sorted({_nbin(x) for x in n_list}):
        for k in sorted(set(int(x) for x in k_list)):
            if k < nb - 2:
                mi_null(nb, k, n_pairs, n_jobs)
    return dict(_MI_NULL)

def gap_cut(h, factor, min_gap):
    """First big gap between consecutive merge heights h (ascending, in units of max(MI)).
    Big = >= max(min_gap, factor * median gap) (the median only with >= 3 gaps). If the first big gap lies between
    merges i and i + 1 (0-based), the first i merges are kept and the cut is placed just above merge i - 1; merge i,
    the one immediately below the gap, is not kept. So a big gap right after the first merge gives no merges.
    No big gap (or a single merge) -> no merges."""
    if len(h) < 2:
        return dict(found=False, cut=float(h[0]) - 1e-9, gap=0.0, n_merges=0, threshold=np.nan)
    gaps = np.diff(h)
    ref = float(np.median(gaps)) if len(gaps) >= 3 else 0.0
    thr = max(float(min_gap), float(factor) * ref)
    big = np.flatnonzero(gaps >= thr)
    if len(big) == 0:
        return dict(found=False, cut=float(h[0]) - 1e-9, gap=0.0, n_merges=0, threshold=thr)
    i = int(big[0])
    n_keep = max(i, 0)                      # merges kept instead of i + 1
    cut = float(h[n_keep - 1] + 1e-9) if n_keep > 0 else float(h[0]) - 1e-9
    return dict(found=True, cut=cut, gap=float(gaps[i]), n_merges=n_keep, threshold=thr)

# =============================================================================
# FEATURE SELECTION (staged VIF and/or MI clustering)
# =============================================================================
def pick_new(X_new, new_names, stage, P, ref_X=None, keep_tree=False):
    """MI-cluster the features of ONE stage; one representative per cluster."""
    n, p = X_new.shape
    if p == 1:
        det = [dict(cluster=1, members=list(new_names), representative=new_names[0], score=[1.0])]
        return [new_names[0]], det, dict(tau=np.nan, k=np.nan, n_clusters=1, cut_distance=np.nan), None
    k = min(int(P["mi_k_by_stage"].get(stage, P["mi_k_default"])), n - 3)
    M = build_mi_matrix(uniformize(X_new), k)
    mi_max = float(M.max())
    dist = (mi_max - M) if mi_max > 0 else (1.0 - M)
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method=P["linkage"])
    how, null_mu, null_sd, gap, tau_perm = "", np.nan, np.nan, None, np.nan
    if P["cut_mode"] == "permutation":
        tau, null_mu, null_sd, how = mi_tau(n, p, k, P["mi_alpha"], P["mi_null_pairs"])
        tau_perm = tau
        cut_h = mi_max - tau
        cl = np.arange(1, p + 1) if cut_h <= 0 else fcluster(Z, cut_h, criterion="distance")
    elif P["cut_mode"] == "gap":
        scale = mi_max if mi_max > 0 else 1.0
        floor_blocked = False
        if P["gap_floor"] == "permutation":
            tau_perm, null_mu, null_sd, how = mi_tau(n, p, k, P["mi_alpha"], P["mi_null_pairs"])
            floor_blocked = mi_max <= tau_perm
        if floor_blocked:
            gap = dict(found=False, cut=0.0, gap=0.0, n_merges=0, threshold=np.nan, floor_blocked=True)
            cut_h = 0.0
        else:
            gap = gap_cut(Z[:, 2] / scale, P["gap_factor"], P["gap_min"])
            gap["floor_blocked"] = False
            cut_h = gap["cut"] * scale
        tau = mi_max - cut_h
        cl = np.arange(1, p + 1) if (cut_h <= 0 or not gap["found"]) else fcluster(Z, cut_h, criterion="distance")
    else:
        kk = min(P["n_feat_clusters"], p)
        cl = fcluster(Z, kk, criterion="maxclust")
        n_keep = p - kk
        if kk >= p:
            cut_h = 0.0
        else:
            lo = Z[n_keep - 1, 2]
            cut_h = (lo + Z[n_keep, 2]) / 2.0 if n_keep < len(Z) else lo + 1e-8
        tau = mi_max - cut_h
    info, chosen_idx, tied = {}, {}, []
    for cid in np.unique(cl):
        idx = np.where(cl == cid)[0]
        if P["representative"] == "medoid" and len(idx) > 1:
            sc = M[np.ix_(idx, idx)].sum(1) / (len(idx) - 1)
        else:
            sc = cluster_r2(X_new[:, idx])
        winners = np.flatnonzero(sc >= sc.max() - 1e-9)
        info[cid] = dict(idx=idx, score=sc, winners=winners)
        if len(winners) == 1:
            chosen_idx[cid] = idx[winners[0]]
        else:
            tied.append(cid)
    fixed = [ref_X] if ref_X is not None and ref_X.shape[1] else []
    if chosen_idx:
        fixed.append(X_new[:, list(chosen_idx.values())])
    for cid in tied:
        F = np.hstack(fixed) if fixed else None
        cand = info[cid]["idx"][info[cid]["winners"]]
        scores = np.zeros(len(cand)) if F is None else np.array([np.max(np.abs(X_new[:, j] @ F / n)) for j in cand])
        best = cand[int(np.argmin(np.round(scores, 9)))]
        chosen_idx[cid] = best
        fixed.append(X_new[:, [best]])
    chosen, details = [], []
    for cid in sorted(info):
        d = info[cid]
        chosen.append(new_names[chosen_idx[cid]])
        details.append(dict(cluster=int(cid), members=[new_names[i] for i in d["idx"]],
                            representative=new_names[chosen_idx[cid]], score=[round(float(v), 4) for v in d["score"]]))
    ncl = int(len(np.unique(cl)))
    rec = dict(tau=float(tau), k=k, n_clusters=ncl, cut_distance=float(cut_h))
    tree = dict(Z=Z, names=list(new_names), chosen=list(chosen), tau=float(tau), cut_h=float(cut_h), mi_max=mi_max,
                n=n, p=p, k=k, M=M, how=how, null_mean=null_mu, null_sd=null_sd, gap=gap, tau_perm=tau_perm,
                n_clusters=ncl) if keep_tree else None
    return chosen, details, rec, tree

def run_selection(Xs_stage, stage_cols, P, keep_trees=False):
    """Staged selection. Xs_stage[s] = standardised matrix with the columns of stage_cols[s].
    info['fate'][feature] = dict(stage, fate in {vif_dropped, merged, selected}, representative, cluster)."""
    mode = P["selection_mode"]
    prior, fate, clusters, stages, trees = [], {}, [], [], {}
    seen = set()
    for s, cols in enumerate(stage_cols):
        Xs = Xs_stage[s]
        new_cols = [c for c in cols if c not in seen]
        seen.update(cols)
        st = dict(stage=s + 1, n_new=len(new_cols), n_vif_dropped=0, vif_dropped="", n_after_vif=0,
                  n_clusters=0, n_selected=0, mi_knn=np.nan, tau=np.nan)
        if not new_cols:
            stages.append(st)
            continue
        ix = [cols.index(c) for c in new_cols]
        if mode in ("both", "vif"):
            keep, dr = prune_vif(Xs[:, ix], new_cols, P["vif_threshold"])
        else:
            keep, dr = list(range(len(new_cols))), []
        for f in dr:
            fate[f] = dict(stage=s + 1, fate="vif_dropped", representative="", cluster=0)
        surv = [new_cols[i] for i in keep]
        st.update(n_vif_dropped=len(dr), vif_dropped=", ".join(dr), n_after_vif=len(surv))
        if mode == "vif":
            for f in surv:
                fate[f] = dict(stage=s + 1, fate="selected", representative=f, cluster=0)
            prior += surv
            st.update(n_selected=len(surv))
            stages.append(st)
            continue
        if surv:
            Xn = Xs[:, [ix[i] for i in keep]]
            ref_names = [f for f in prior if f in cols]
            ref_X = Xs[:, [cols.index(f) for f in ref_names]] if ref_names else None
            new, det, rec, tree = pick_new(Xn, surv, s + 1, P, ref_X=ref_X, keep_tree=keep_trees)
            for d in det:
                for m in d["members"]:
                    fate[m] = dict(stage=s + 1, fate="selected" if m == d["representative"] else "merged",
                                   representative=d["representative"], cluster=d["cluster"])
                clusters.append(dict(stage=s + 1, mi_knn=rec["k"], tau=rec["tau"], **d))
            prior += new
            st.update(n_clusters=rec["n_clusters"], n_selected=len(new), mi_knn=rec["k"], tau=rec["tau"])
            if tree is not None:
                trees[s + 1] = tree
        stages.append(st)
    return prior, dict(fate=fate, clusters=clusters, stages=stages, trees=trees)

# =============================================================================
# PATIENT CLUSTERING (seeded Leiden)
# =============================================================================
def cluster_rows(Z, k_graph, resolution, seed):
    import igraph as ig
    import leidenalg as la
    n = len(Z)
    if n < 4:
        return np.zeros(n, dtype=int)
    kq = min(k_graph, n)
    dist, ind = NearestNeighbors(n_neighbors=kq).fit(Z).kneighbors(Z)
    edges, weights = [], []
    for i in range(n):
        cnt = 0
        for d, j in zip(dist[i], ind[i]):
            if j == i:
                continue
            edges.append((i, int(j)))
            weights.append(1.0 / (1.0 + d))
            cnt += 1
            if cnt == kq - 1:
                break
    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = weights
    part = la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight",
                             resolution_parameter=resolution, seed=seed)
    opt = la.Optimiser()
    opt.set_rng_seed(seed)
    opt.optimise_partition(part, n_iterations=-1)
    return np.array(part.membership)

def fit_from_imputed(Xi, ctx, seed, selected=None, keep_trees=False):
    """Standardise the imputed matrix, select features unless `selected` is given, PCA + Leiden."""
    P, midx = ctx["P"], ctx["midx"]
    if ctx.get("mi_null"):
        _MI_NULL.update(ctx["mi_null"])
    sc = StandardScaler().fit(Xi)
    Xs = sc.transform(Xi)
    info = {}
    if selected is None:
        selected, info = run_selection([Xs[:, ix] for ix in ctx["stage_idx"]], ctx["stage_cols"], P,
                                       keep_trees=keep_trees)
    last = set(ctx["stage_cols"][-1])
    sel = [f for f in selected if f in last]
    out = dict(ok=False, selected=sel, info=info)
    if len(sel) < 2:
        return out
    sel_idx = [midx[f] for f in sel]
    Xsel = Xs[:, sel_idx]
    n_comp = min(P["n_components"], Xsel.shape[1], Xsel.shape[0] - 1)
    pca = PCA(n_components=n_comp, random_state=seed).fit(Xsel)
    Z = pca.transform(Xsel)
    labels = cluster_rows(Z, P["k_graph"], P["resolution"], seed)
    n_cl = len(np.unique(labels))
    sil = silhouette_score(Z, labels) if 2 <= n_cl < len(Z) else np.nan
    out.update(ok=True, scaler=sc, sel_idx=sel_idx, pca=pca, Z=Z, labels=labels, n_clusters=n_cl, silhouette=sil)
    return out

# =============================================================================
# SUMMARIES
# =============================================================================
def fate_matrix(ens, names, stage_cols, cset, medoid_run, miss_cols):
    first = {}
    for s, cols in enumerate(stage_cols):
        for c in cols:
            first.setdefault(c, s + 1)
    n = len(ens)
    med_fate = ens[medoid_run]["info"]["fate"]
    rows = []
    for f in names:
        fs = [m["info"]["fate"].get(f, {}) for m in ens]
        cnt = {k: sum(1 for x in fs if x.get("fate") == k) / n for k in ("selected", "merged", "vif_dropped")}
        modal = max(cnt, key=cnt.get)
        reps = [x.get("representative") for x in fs if x.get("fate") == "merged"]
        top_rep = max(set(reps), key=reps.count) if reps else ""
        mf = med_fate.get(f, {})
        if f in cset:
            status = f"selected (consensus), stage {first[f]}"
        elif modal == "vif_dropped":
            status = f"VIF-dropped at stage {first[f]}"
        elif modal == "merged":
            status = f"merged into cluster of {top_rep}, stage {first[f]}"
        else:
            status = f"selected in <{CONSENSUS_FREQ:.0%} of imputations, stage {first[f]}"
        rows.append(dict(feature=f, introduced_at_stage=first[f], has_missing=f in miss_cols, status=status,
                         freq_selected=cnt["selected"], freq_merged=cnt["merged"], freq_vif_dropped=cnt["vif_dropped"],
                         most_frequent_representative_if_merged=top_rep, in_consensus=f in cset,
                         medoid_run_fate=mf.get("fate", ""), medoid_run_representative=mf.get("representative", "")))
    return pd.DataFrame(rows).sort_values(["introduced_at_stage", "freq_selected", "feature"],
                                          ascending=[True, False, True]).reset_index(drop=True)

def stage_summary(ens):
    rows = []
    for st in range(len(ens[0]["info"]["stages"])):
        d = pd.DataFrame([m["info"]["stages"][st] for m in ens])
        rows.append(dict(stage=st + 1, n_new_features=int(d["n_new"].iloc[0]),
                         vif_dropped_mean=d["n_vif_dropped"].mean(), vif_dropped_min=d["n_vif_dropped"].min(),
                         vif_dropped_max=d["n_vif_dropped"].max(), after_vif_mean=d["n_after_vif"].mean(),
                         mi_knn=d["mi_knn"].iloc[0], n_clusters_mean=d["n_clusters"].mean(),
                         n_clusters_min=d["n_clusters"].min(), n_clusters_max=d["n_clusters"].max(),
                         n_selected_mean=d["n_selected"].mean(), n_selected_min=d["n_selected"].min(),
                         n_selected_max=d["n_selected"].max(), tau_mean=d["tau"].mean(), tau_min=d["tau"].min(),
                         tau_max=d["tau"].max()))
    return pd.DataFrame(rows)

# =============================================================================
# PLOTS
# =============================================================================
def plot_dendrogram(tree, stage, stage_name, path, after_vif, cut_mode):
    names = tree["names"]
    fig, ax = plt.subplots(figsize=(11, max(4, 0.34 * len(names) + 1.5)))
    dendrogram(tree["Z"], labels=names, orientation="right", color_threshold=tree["cut_h"],
               above_threshold_color="#555555", leaf_font_size=9, ax=ax)
    lab = {"permutation": f"permutation cut: MI >= {tree['tau']:.3f}",
           "gap": f"first-big-gap cut (MI >= {tree['tau']:.3f})",
           "k": f"fixed-k cut (MI >= {tree['tau']:.3f})"}[cut_mode]
    ax.axvline(tree["cut_h"], color=C_RED, lw=1.8, label=lab)
    for t in ax.get_yticklabels():
        if t.get_text() in set(tree["chosen"]):
            t.set_color(C_RED)
            t.set_fontweight("bold")
    ax.set_xlabel("MI distance: max(MI) - MI")
    ax.set_title(f"kNN-MI variable clustering, stage {stage} ({stage_name}), n={tree['n']}, p={tree['p']}"
                 f"{' after VIF' if after_vif else ' (no VIF)'}, k={tree['k']}\n"
                 f"red labels = selected representatives", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)

def plot_merge_heights(tree, stage, stage_name, path):
    """Merge heights (fraction of max MI) in order; the cut is dashed."""
    scale = tree["mi_max"] if tree["mi_max"] > 0 else 1.0
    h = tree["Z"][:, 2] / scale
    g = tree["gap"]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(np.arange(1, len(h) + 1), h, "o-", color=C_BLUE, ms=4)
    why = ("blocked: strongest pair not above permutation tau" if g.get("floor_blocked")
           else ("first big gap" if g["found"] else "no big gap"))
    ax.axhline(tree["cut_h"] / scale, color=C_RED, lw=1.6, ls="--",
               label=f"cut {tree['cut_h'] / scale:.3f} ({why})")
    ax.set_xlabel("Merge number (ascending height)")
    ax.set_ylabel("Merge height / max(MI)")
    ax.set_title(f"Merge heights, stage {stage} ({stage_name}); big gap >= "
                 f"{g['threshold'] if np.isfinite(g['threshold']) else float('nan'):.3f}", fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_mi_null(tree, path, csv_path, n_pairs):
    null = mi_null(tree["n"], tree["k"], n_pairs)
    iu = np.triu_indices(tree["p"], 1)
    obs = tree["M"][iu]
    pd.DataFrame(dict(null_pair_mi=null)).to_csv(csv_path, index=False)
    tau = tree["tau_perm"]
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    ax.hist(null, bins=60, color=C_GRAY)
    ax.axvline(tau, color=C_RED, lw=2, label=f"family-wise threshold tau = {tau:.3f}")
    ax.plot(obs, np.zeros_like(obs), "|", color=C_BLUE, ms=18, mew=1.2, label="observed pairs")
    ax.set_xlabel(f"Pairwise kNN-MI of independent columns (k={tree['k']}, n~{_nbin(tree['n'])})")
    ax.set_yticks([])
    ax.set_title("Permutation null of the pairwise MI", fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_k_tuning(df, stage, stage_name, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].plot(df["k"], df["n_sig"], "o-", color=C_BLUE)
    axes[0].set_ylabel("Pairs above the family-wise threshold")
    axes[1].plot(df["k"], df["mean_z_sig"], "o-", color=C_ORANGE)
    axes[1].set_ylabel("Mean z of significant pairs")
    sel = df[df["selected"]]
    for ax in axes:
        ax.axvline(float(sel["k"].iloc[0]), color=C_RED, ls="--", lw=1.3)
        ax.set_xlabel("kNN count k")
        ax.grid(alpha=0.3)
    fig.suptitle(f"kNN-MI tuning by permutation, stage {stage} ({stage_name}); selected k = {int(sel['k'].iloc[0])}",
                 fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_frequency(fm, thr, path):
    d = fm[fm["freq_selected"] > 0].sort_values("freq_selected")
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(d) + 1.5))
    ax.barh(d["feature"], d["freq_selected"], color=[C_BLUE if f >= thr else C_GRAY for f in d["freq_selected"]])
    ax.axvline(thr, color=C_INK, ls="--", lw=1, label=f"consensus threshold {thr:.0%}")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Share of imputed datasets in which the feature is selected")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def tune_all_stages(ctx, Xbar, args, n_jobs):
    """Tune the kNN count of every stage on the pilot posterior mean (VIF survivors only in 'both' mode)."""
    P = ctx["P"]
    Xs = StandardScaler().fit_transform(Xbar)
    seen, kmap, tabs = set(), {}, []
    for s, cols in enumerate(ctx["stage_cols"]):
        new = [c for c in cols if c not in seen]
        seen.update(cols)
        if not new:
            continue
        X = Xs[:, [ctx["midx"][c] for c in new]]
        if P["selection_mode"] == "both":
            keep, _ = prune_vif(X, new, P["vif_threshold"])
            X = X[:, keep]
        k, df = tune_mi_k(X, P["mi_k_grid"], P["mi_alpha"], P["mi_null_pairs"], n_jobs=n_jobs)
        if k is None:
            kmap[s + 1] = P["mi_k_default"]
            print(f"  stage {s + 1}: fewer than 2 features, k = {P['mi_k_default']} (default)")
            continue
        df.insert(0, "stage", s + 1)
        kmap[s + 1] = k
        tabs.append(df)
        r = df[df["selected"]].iloc[0]
        print(f"  stage {s + 1}: p={int(r['p'])}, selected k={k} ({int(r['n_sig'])} of {int(r['n_pairs'])} pairs above "
              f"tau={r['tau']:.3f}; mean z {r['mean_z_sig']:.1f})")
    return kmap, (pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame())

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--outdir", default=None, help="default: OUTPUT_DIR (+ _vif / _mi for the single-method modes)")
    ap.add_argument("--sheets", nargs="+", default=None)
    ap.add_argument("--k-values", nargs="+", type=int, default=None, help="IterativeImputer n_nearest_features values")
    ap.add_argument("--n-seeds", type=int, default=None)
    ap.add_argument("--consensus-freq", type=float, default=CONSENSUS_FREQ)
    ap.add_argument("--consensus-rule", choices=["frequency", "medoid"], default=CONSENSUS_RULE)
    ap.add_argument("--selection-mode", choices=["both", "vif", "mi"], default="both",
                    help="both: VIF then MI clustering per stage | vif: VIF only | mi: MI clustering only (no VIF)")
    ap.add_argument("--cut-mode", choices=["permutation", "k", "gap"], default=CUT_MODE,
                    help="permutation: MI >= family-wise tau | k: fixed number of clusters | gap: first big jump")
    ap.add_argument("--n-feat-clusters", type=int, default=N_FEAT_CLUSTERS, help="--cut-mode k: clusters per stage")
    ap.add_argument("--gap-factor", type=float, default=GAP_FACTOR, help="--cut-mode gap: big gap = this x the median gap")
    ap.add_argument("--gap-min", type=float, default=GAP_MIN, help="--cut-mode gap: minimum gap (fraction of max MI)")
    ap.add_argument("--gap-floor", choices=["permutation", "none"], default=GAP_FLOOR,
                    help="--cut-mode gap: permutation = no merges if the strongest pair does not exceed tau")
    ap.add_argument("--linkage", choices=["average", "complete"], default=LINKAGE)
    ap.add_argument("--representative", choices=["pc1_r2", "medoid"], default=REPRESENTATIVE)
    ap.add_argument("--mi-alpha", type=float, default=MI_ALPHA)
    ap.add_argument("--mi-knn", type=int, default=MI_K_FIXED, help="force the kNN count for every stage (no tuning)")
    ap.add_argument("--mi-k-grid", nargs="+", type=int, default=None)
    ap.add_argument("--mi-null-pairs", type=int, default=None)
    ap.add_argument("--pilot-n", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--n-perm", type=int, default=None)
    ap.add_argument("--null-types", nargs="+", choices=list(NULL_CODE), default=NULL_TYPES)
    ap.add_argument("--no-reselect", action="store_true")
    return ap.parse_args()

def main():
    args = parse_args()
    mode = args.selection_mode
    use_vif, use_mi = mode in ("both", "vif"), mode in ("both", "mi")
    sheets = args.sheets or SHEETS
    sheet_names = SHEET_NAMES if len(sheets) == len(SHEET_NAMES) else [f"stage{i + 1}" for i in range(len(sheets))]
    q = args.quick
    k_values = args.k_values or ([4, 6] if q else K_VALUES)
    n_seeds = args.n_seeds if args.n_seeds is not None else (3 if q else N_SEEDS)
    n_boot = args.n_boot if args.n_boot is not None else (6 if q else N_BOOT)
    n_perm = args.n_perm if args.n_perm is not None else (6 if q else N_PERM)
    P = dict(k_graph=K_GRAPH, resolution=RESOLUTION, n_components=N_COMPONENTS, vif_threshold=VIF_THRESHOLD,
             oob_knn=OOB_KNN, boot_reselect=BOOT_RESELECT and not args.no_reselect, null_types=list(args.null_types),
             k_values=list(k_values), n_seeds=n_seeds, n_boot=n_boot, n_perm=n_perm, seed=RANDOM_STATE,
             consensus_freq=args.consensus_freq, consensus_rule=args.consensus_rule, selection_mode=mode,
             cut_mode=args.cut_mode, n_feat_clusters=args.n_feat_clusters, gap_factor=args.gap_factor,
             gap_min=args.gap_min, gap_floor=args.gap_floor, linkage=args.linkage,
             representative=args.representative, mi_alpha=args.mi_alpha,
             mi_k_grid=args.mi_k_grid or ([3, 5] if q else MI_K_GRID), mi_k_default=MI_K_DEFAULT,
             mi_null_pairs=args.mi_null_pairs or (1500 if q else MI_NULL_PAIRS),
             pilot_n=args.pilot_n or (3 if q else PILOT_N), mi_k_by_stage={})
    if args.outdir is None:
        args.outdir = OUTPUT_DIR if mode == "both" else OUTPUT_DIR + "_" + mode
    os.makedirs(args.outdir, exist_ok=True)

    title = {"both": "STAGED VIF + kNN-MI VARIABLE CLUSTERING", "vif": "STAGED VIF ONLY",
             "mi": "STAGED kNN-MI VARIABLE CLUSTERING ONLY (no VIF)"}[mode]
    print("=" * 78 + f"\n{title} VALIDATION" + (f" [cut: {args.cut_mode}]" if use_mi else "") + "\n" + "=" * 78)
    Xraw, names, stage_cols, stage_idx, ids = load_raw(sheets, sheet_names)
    n, p = Xraw.shape
    miss_cols = [names[j] for j in np.where(np.isnan(Xraw).any(0))[0]]
    print(f"Aligned cohort: {n} patients x {p} features")
    for c in miss_cols:
        print(f"  incomplete feature: {c} ({100 * np.isnan(Xraw[:, names.index(c)]).mean():.0f}% missing)")
    ctx = dict(Xraw=Xraw, names=names, midx={c: i for i, c in enumerate(names)}, stage_cols=stage_cols,
               stage_idx=stage_idx, P=P, mi_null={})

    # ---- 0. kNN count of the MI graph: tuned by permutation (or forced) ----
    tuning_df = pd.DataFrame()
    if use_mi:
        if args.mi_knn is not None:
            P["mi_k_by_stage"] = {s + 1: int(args.mi_knn) for s in range(len(stage_cols))}
            print(f"\nkNN count forced to {args.mi_knn} for every stage (no tuning)")
        else:
            print(f"\nTUNING THE kNN COUNT BY PERMUTATION (grid {P['mi_k_grid']}, {P['pilot_n']} pilot imputations, "
                  f"{P['mi_null_pairs']} null pairs per (n, k))")
            kk = k_values[len(k_values) // 2]
            Xp = np.mean([impute_rows(Xraw, kk, imputer_seed(kk, 1000 + s))[0] for s in range(P["pilot_n"])], axis=0)
            P["mi_k_by_stage"], tuning_df = tune_all_stages(ctx, Xp, args, args.jobs)
        needs_null = args.cut_mode == "permutation" or (args.cut_mode == "gap" and args.gap_floor == "permutation")
        if needs_null:
            n_list = [n] + (boot_sizes(n, n_boot, RANDOM_STATE) if (n_boot > 0 and P["boot_reselect"]) else [])
            ctx["mi_null"] = warm_mi_nulls(n_list, P["mi_k_by_stage"].values(), P["mi_null_pairs"], args.jobs)
        print(f"  kNN count per stage: {P['mi_k_by_stage']}")

    # ---- 1. imputation ensemble ----
    items = [(k, s) for k in k_values for s in range(n_seeds)]
    print(f"\nIMPUTATION ENSEMBLE: {len(items)} imputed datasets (k in {k_values} x {n_seeds} seeds)")
    ens = [m for m in pmap(ensemble_job, items, ctx, args.jobs, "ensemble") if m["ok"]]
    if not ens:
        raise SystemExit("No imputed dataset produced at least 2 selected features.")
    n_ok = len(ens)
    S = np.array([[f in set(m["selected"]) for f in names] for m in ens])
    ks = np.array([m["k"] for m in ens])
    freq = S.mean(0)
    J = jaccard_matrix(S)
    mean_j = (J.sum(1) - 1.0) / max(n_ok - 1, 1)
    medoid_run = int(np.argmax(mean_j))
    medoid = [f for f, b in zip(names, S[medoid_run]) if b]
    freq_set = [f for f, v in zip(names, freq) if v >= args.consensus_freq]
    consensus = freq_set if args.consensus_rule == "frequency" else medoid
    if len(consensus) < 2:
        raise SystemExit("Consensus feature set has fewer than 2 features; lower --consensus-freq.")
    cset = set(consensus)
    j_to_cons = np.array([len(set(m["selected"]) & cset) / len(set(m["selected"]) | cset) for m in ens])
    n_distinct = len({tuple(sorted(m["selected"])) for m in ens})
    print(f"  distinct selected sets: {n_distinct} | mean pairwise Jaccard {J[np.triu_indices(n_ok, 1)].mean():.3f}")
    print(f"  consensus ({args.consensus_rule}, {len(consensus)} features): {consensus}")

    # ---- 2. reference clustering on the posterior mean ----
    Xbar = np.mean([m["Xi"] for m in ens], axis=0)
    ctx["Xbar"] = Xbar
    ref = fit_from_imputed(Xbar, ctx, RANDOM_STATE, selected=consensus)
    if not ref["ok"]:
        raise SystemExit("Reference clustering failed.")
    ctx["consensus"], ctx["ref_labels"], ctx["ens"] = consensus, ref["labels"], ens
    sizes = "/".join(str(s) for s in sorted(np.bincount(ref["labels"]), reverse=True))
    print(f"Reference: silhouette {ref['silhouette']:.4f} | {ref['n_clusters']} clusters ({sizes})")
    rec = pd.DataFrame(pmap(recluster_job, range(n_ok), ctx, args.jobs, "recluster with consensus"))
    runs_df = pd.DataFrame(dict(run=range(n_ok), k=ks, seed=[m["seed"] for m in ens],
                                n_selected=[len(m["selected"]) for m in ens], jaccard_to_consensus=j_to_cons,
                                mean_jaccard_to_other_runs=mean_j, own_silhouette=[m["silhouette"] for m in ens],
                                own_n_clusters=[m["n_clusters"] for m in ens])).merge(rec, on="run")
    stat = float(np.nanmedian(runs_df["own_silhouette"]))
    print(f"  per-imputation pipeline silhouette: median {stat:.4f}")
    ctx.pop("ens")
    sens = []
    for sd in range(SEED_SENSITIVITY_N):
        lab = cluster_rows(ref["Z"], K_GRAPH, RESOLUTION, sd)
        kk_ = len(np.unique(lab))
        sens.append((kk_, silhouette_score(ref["Z"], lab) if 2 <= kk_ < len(ref["Z"]) else np.nan,
                     adjusted_rand_score(ref["labels"], lab)))
    sens_df = pd.DataFrame(sens, columns=["n_clusters", "silhouette", "ari_vs_reference"])

    # ---- 3. dendrograms, null, merge-height and tuning plots (posterior-mean data) ----
    cut_rows = []
    if use_mi:
        print("\nDendrograms, permutation nulls and tuning plots (posterior-mean imputation)")
        Xbs = StandardScaler().fit_transform(Xbar)
        _, info_bar = run_selection([Xbs[:, ix] for ix in stage_idx], stage_cols, P, keep_trees=True)
        for s, tree in info_bar["trees"].items():
            nm = sheet_names[s - 1]
            plot_dendrogram(tree, s, nm, os.path.join(args.outdir, f"dendrogram_stage{s}.png"),
                            after_vif=(mode == "both"), cut_mode=args.cut_mode)
            iu = np.triu_indices(tree["p"], 1)
            row = dict(stage=s, stage_name=nm, n_patients=tree["n"], p_clustered=tree["p"], mi_knn=tree["k"],
                       cut_mode=args.cut_mode, linkage=args.linkage, cut_mi=tree["tau"], cut_distance=tree["cut_h"],
                       observed_max_mi=tree["mi_max"], n_pairs_at_or_above_cut=int((tree["M"][iu] >= tree["tau"]).sum()))
            if np.isfinite(tree["tau_perm"]):
                row.update(tau_perm=tree["tau_perm"], tau_method=tree["how"], null_pair_mean=tree["null_mean"],
                           null_pair_sd=tree["null_sd"])
                plot_mi_null(tree, os.path.join(args.outdir, f"mi_null_stage{s}.png"),
                             os.path.join(args.outdir, f"mi_null_stage{s}.csv"), P["mi_null_pairs"])
            if tree.get("gap") is not None:
                g = tree["gap"]
                row.update(gap_found=g["found"], floor_blocked=g.get("floor_blocked", False), gap_size=g["gap"],
                           gap_threshold=g["threshold"], n_merges_before_cut=g["n_merges"])
                plot_merge_heights(tree, s, nm, os.path.join(args.outdir, f"merge_heights_stage{s}.png"))
            row.update(n_clusters=tree["n_clusters"], n_selected=len(tree["chosen"]))
            cut_rows.append(row)
            print(f"  stage {s}: p={tree['p']}, k={tree['k']}, cut MI>={tree['tau']:.3f}, "
                  f"observed max MI {tree['mi_max']:.3f}, clusters {tree['n_clusters']}"
                  + ((", blocked by permutation floor" if tree["gap"].get("floor_blocked") else
                      (", gap found" if tree["gap"]["found"] else ", NO big gap")) if tree.get("gap") is not None else ""))
        for s, df in (tuning_df.groupby("stage") if len(tuning_df) else []):
            plot_k_tuning(df, s, sheet_names[s - 1], os.path.join(args.outdir, f"mi_knn_tuning_stage{s}.png"))
    cut_df = pd.DataFrame(cut_rows)

    # ---- 4. bootstrap and permutation nulls ----
    ctx["null_models"] = build_null_models(Xraw)
    boot_df, perm_df = pd.DataFrame(), pd.DataFrame()
    if n_boot > 0:
        print(f"\nRESAMPLING ARI ({n_boot} resamples)")
        boot_df = pd.DataFrame([r for ch in pmap(boot_job, range(n_boot), ctx, args.jobs, "resampling") for r in ch])
        boot_df.to_csv(os.path.join(args.outdir, "boot_raw.csv"), index=False)
    if n_perm > 0:
        print(f"PERMUTATION NULLS ({n_perm} draws per type: {', '.join(P['null_types'])})")
        perm_df = pd.DataFrame([r for ch in pmap(perm_job, range(n_perm), ctx, args.jobs, "permutations") for r in ch])
        perm_df.to_csv(os.path.join(args.outdir, "perm_raw.csv"), index=False)

    # ---- 5. summary ----
    summ = dict(n_patients=n, n_features=p, incomplete_features=", ".join(miss_cols) or "-", selection_mode=mode,
                k_values=str(k_values), seeds_per_k=n_seeds, n_imputed_datasets=n_ok,
                consensus_rule=args.consensus_rule, consensus_freq=args.consensus_freq,
                n_consensus_features=len(consensus), consensus_features=", ".join(consensus),
                medoid_features=", ".join(medoid), n_distinct_selected_sets=n_distinct,
                mean_pairwise_jaccard=float(J[np.triu_indices(n_ok, 1)].mean()),
                mean_jaccard_to_consensus=float(j_to_cons.mean()), min_jaccard_to_consensus=float(j_to_cons.min()),
                ref_silhouette=float(ref["silhouette"]), ref_n_clusters=ref["n_clusters"], ref_cluster_sizes=sizes,
                pipeline_silhouette_median=stat,
                consensus_ari_between_imputations_vs_ref_median=float(runs_df["cons_ari_vs_ref"].median()))
    if use_vif:
        summ["vif_threshold"] = VIF_THRESHOLD
    if use_mi:
        summ.update(cut_mode=args.cut_mode, linkage=args.linkage, representative=args.representative,
                    mi_knn_by_stage=str(P["mi_k_by_stage"]),
                    mi_knn_source="forced" if args.mi_knn is not None else "tuned by permutation",
                    mi_alpha=args.mi_alpha, mi_null_pairs=P["mi_null_pairs"])
        if args.cut_mode == "k":
            summ["n_feat_clusters"] = args.n_feat_clusters
        if args.cut_mode == "gap":
            summ.update(gap_factor=args.gap_factor, gap_min=args.gap_min, gap_floor=args.gap_floor)
    for c in miss_cols:
        j = names.index(c)
        summ[f"{c}_selection_freq"] = float(freq[j])
        summ[f"{c}_in_consensus"] = c in cset
    for bmode in ("fixed", "reselect"):
        sub = boot_df[boot_df["mode"] == bmode] if len(boot_df) else boot_df
        if not len(sub):
            continue
        for col in ("ari_inbag", "ari_oob"):
            x = sub[col].dropna()
            summ.update({f"{bmode}_{col}_mean": x.mean(), f"{bmode}_{col}_sd": x.std(),
                         f"{bmode}_{col}_p2.5": x.quantile(0.025), f"{bmode}_{col}_p97.5": x.quantile(0.975)})
        if bmode == "reselect":
            summ["reselect_jaccard_mean"] = sub["jaccard"].mean()
    for kind in P["null_types"]:
        sub = perm_df[perm_df["null"] == kind] if len(perm_df) else perm_df
        if not len(sub):
            continue
        s_ = sub["silhouette"].dropna().to_numpy()
        summ[f"{kind}_n_valid"] = len(s_)
        summ[f"{kind}_null_mean"] = s_.mean() if len(s_) else np.nan
        summ[f"{kind}_null_sd"] = s_.std() if len(s_) else np.nan
        summ[f"{kind}_z"] = (stat - s_.mean()) / s_.std() if len(s_) > 1 and s_.std() > 0 else np.nan
        summ[f"{kind}_p"] = (1 + np.sum(s_ >= stat)) / (1 + len(s_))
        summ[f"{kind}_p_vs_ref"] = (1 + np.sum(s_ >= ref["silhouette"])) / (1 + len(s_))
    summary_df = pd.DataFrame(dict(metric=list(summ), value=[str(v) if isinstance(v, (list, tuple)) else v for v in summ.values()]))

    fm = fate_matrix(ens, names, stage_cols, cset, medoid_run, miss_cols)
    fm["in_medoid_set"] = fm["feature"].isin(medoid)
    for k in sorted(set(ks.tolist())):
        fm[f"freq_selected_k{k}"] = fm["feature"].map(dict(zip(names, S[ks == k].mean(0))))
    stg = stage_summary(ens)
    if mode == "vif":
        fm = fm.drop(columns=["freq_merged", "most_frequent_representative_if_merged", "medoid_run_representative"])
        stg = stg[[c for c in stg.columns if not c.startswith(("n_clusters", "tau", "mi_knn"))]]
    elif mode == "mi":
        fm = fm.drop(columns=["freq_vif_dropped"])
        stg = stg[[c for c in stg.columns if not c.startswith(("vif_dropped", "after_vif"))]]

    def cluster_rows_of(run_id, m):
        return [dict(run=run_id, k=m["k"], seed=m["seed"], stage=c["stage"], cluster=c["cluster"], mi_knn=c["mi_knn"],
                     cut_mi=c["tau"], n_members=len(c["members"]), members=", ".join(c["members"]),
                     representative=c["representative"], representative_in_consensus=c["representative"] in cset,
                     score_type="mean MI to other members" if args.representative == "medoid" else "R2 with cluster PC1",
                     score=", ".join(str(x) for x in c["score"]))
                for c in m["info"]["clusters"]]
    clusters_df = pd.DataFrame(cluster_rows_of(medoid_run, ens[medoid_run]))
    clusters_all = pd.DataFrame([r for i, m in enumerate(ens) for r in cluster_rows_of(i, m)])
    vif_rows = [dict(run=i, k=m["k"], seed=m["seed"], stage=st["stage"], n_new=st["n_new"], dropped=st["vif_dropped"])
                for i, m in enumerate(ens) for st in m["info"]["stages"]]
    inc_check = incomplete_feature_check(ctx, ens) if (miss_cols and use_vif) else pd.DataFrame()
    cfg_drop = set()
    if mode == "vif":
        cfg_drop |= {"cut_mode", "n_feat_clusters", "gap_factor", "gap_min", "gap_floor", "linkage", "representative",
                     "mi_alpha", "mi_k_grid", "mi_k_default", "mi_null_pairs", "pilot_n", "mi_k_by_stage"}
    if mode == "mi":
        cfg_drop |= {"vif_threshold"}
    if args.cut_mode != "k":
        cfg_drop |= {"n_feat_clusters"}
    if args.cut_mode != "gap":
        cfg_drop |= {"gap_factor", "gap_min", "gap_floor"}
    cfg = pd.DataFrame(sorted({**{k: v for k, v in P.items() if k not in cfg_drop}, "sheets": "; ".join(sheets)}.items()),
                       columns=["parameter", "value"]).astype(str)

    with pd.ExcelWriter(os.path.join(args.outdir, "vifstep_validation.xlsx"), engine="openpyxl") as xw:
        summary_df.to_excel(xw, sheet_name="summary", index=False)
        fm.to_excel(xw, sheet_name="feature_fate", index=False)
        stg.to_excel(xw, sheet_name="stage_summary", index=False)
        if use_mi:
            if len(tuning_df):
                tuning_df.to_excel(xw, sheet_name="mi_knn_tuning", index=False)
            cut_df.to_excel(xw, sheet_name="cut_threshold", index=False)
            clusters_df.to_excel(xw, sheet_name="clusters", index=False)
            clusters_all.to_excel(xw, sheet_name="clusters_all_runs", index=False)
        if use_vif:
            pd.DataFrame(vif_rows).to_excel(xw, sheet_name="vif_drops_by_run", index=False)
        jaccard_by_k(J, ks).to_excel(xw, sheet_name="jaccard_by_k")
        runs_df.to_excel(xw, sheet_name="imputation_runs", index=False)
        if len(inc_check):
            inc_check.to_excel(xw, sheet_name="incomplete_feature_check", index=False)
        sens_df.to_excel(xw, sheet_name="leiden_seed_check", index=False)
        if len(boot_df):
            boot_df.to_excel(xw, sheet_name="boot_raw", index=False)
        if len(perm_df):
            perm_df.to_excel(xw, sheet_name="perm_raw", index=False)
        cfg.to_excel(xw, sheet_name="config", index=False)
    plot_frequency(fm, args.consensus_freq, os.path.join(args.outdir, "feature_selection_frequency.png"))
    if len(boot_df):
        plot_ari(boot_df, os.path.join(args.outdir, "ari.png"))
    if len(perm_df):
        plot_nulls(perm_df, stat, float(ref["silhouette"]), summ, P["null_types"],
                   os.path.join(args.outdir, "null_distributions.png"))

    pd.set_option("display.width", 200)
    print("\n" + "=" * 78 + "\nRESULTS\n" + "=" * 78)
    print(f"Consensus feature set ({len(consensus)}): {consensus}")
    print(f"Reference silhouette {ref['silhouette']:.3f}, {ref['n_clusters']} clusters ({sizes}); pipeline median {stat:.3f}")
    print("\nStage summary\n" + stg.round(3).to_string(index=False))
    if len(cut_df):
        print("\nMI cut per stage\n" + cut_df.round(3).to_string(index=False))
    for kind in P["null_types"]:
        if f"{kind}_p" in summ:
            print(f"  {kind:<9} null {summ[f'{kind}_null_mean']:.3f} +/- {summ[f'{kind}_null_sd']:.3f} | "
                  f"z {summ[f'{kind}_z']:.2f} | p {summ[f'{kind}_p']:.3f}")
    print(f"\nSaved to: {args.outdir}")

if __name__ == "__main__":
    main()
