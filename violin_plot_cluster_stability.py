"""
Figure 1: bootstrap cluster reproducibility (ARI) and separation
(silhouette) across the three clustering stages.

Successive stages (spec -> spec+info, spec+info -> spec+info+temp) are
compared with the Wilcoxon signed-rank test on the paired bootstrap
replicates (the same 500 resamples at every stage), and the P values of
each metric are adjusted with Benjamini-Hochberg FDR.

Input:  RESULTS_DIR/harrell_bootstrap/<stage>/bootstrap_iterations.xlsx
Output: RESULTS_DIR/figures/cluster_stability/
            ari_stability_comparison.xlsx  (Wilcoxon tests, medians, 95% CIs)
            figure1_stability_violins.png
"""

import pandas as pd
import numpy as np
from scipy.stats import wilcoxon, shapiro
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import seaborn as sns
import os
from matplotlib.ticker import MaxNLocator

import config

# =============================================================================
# CONFIGURATION
# =============================================================================

BOOT_DIR = os.path.join(config.RESULTS_DIR, "harrell_bootstrap")
STAGES = {
    "Spec":           os.path.join(BOOT_DIR, "spec", "bootstrap_iterations.xlsx"),
    "Spec+Info":      os.path.join(BOOT_DIR, "spec+info", "bootstrap_iterations.xlsx"),
    "Spec+Info+Temp": os.path.join(BOOT_DIR, "spec+info+temp", "bootstrap_iterations.xlsx"),
}

OUTPUT_DIR = config.stage_dir("figures", "cluster_stability")
stage_list = list(STAGES.keys())
# Successive-stage comparisons only, as reported in the manuscript.
pairs      = list(zip(stage_list[:-1], stage_list[1:]))

CI_LEVEL = 0.95
CI_LO, CI_HI = (1 - CI_LEVEL) / 2 * 100, (1 + CI_LEVEL) / 2 * 100  # 2.5, 97.5

def empirical_ci(arr, lo=CI_LO, hi=CI_HI):
    """Percentile-based CI directly from an existing bootstrap distribution."""
    return np.percentile(arr, lo), np.percentile(arr, hi)

def bootstrap_ci_of_stat(arr, stat_fn=np.median, n_boot=10000, lo=CI_LO, hi=CI_HI,
                          seed=42):
    """Second-layer (resample-of-resamples) CI for a statistic (e.g. median)
    computed on an already-bootstrapped sample. Useful when you want a CI
    on the *median* itself rather than on the raw distribution."""
    rng = np.random.default_rng(seed)
    n = len(arr)
    boot_stats = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(arr, size=n, replace=True)
        boot_stats[i] = stat_fn(sample)
    return np.percentile(boot_stats, lo), np.percentile(boot_stats, hi)

# =============================================================================
# LOAD
# =============================================================================

print("Loading bootstrap ARI and Bootstrap_Silhouette results...")
ari = {}
sil = {}
for stage, path in STAGES.items():
    df = pd.read_excel(path, engine="openpyxl")
    df = df.dropna(subset=["Iteration"]).sort_values("Iteration")   # bootstrap rows only
    ari[stage] = df["ARI_vs_Full"].values
    sil[stage] = df["Bootstrap_Silhouette"].values
    print(f"  {stage}: {len(df)} iterations  |  "
          f"median ARI = {np.median(df['ARI_vs_Full']):.4f}  |  "
          f"median Sil = {np.median(df['Bootstrap_Silhouette']):.4f}")

n_iters = [len(v) for v in ari.values()]
if len(set(n_iters)) > 1:
    print(f"\n⚠ Unequal iterations: {dict(zip(stage_list, n_iters))}")
    print("  Trimming to minimum for paired test")
    min_n = min(n_iters)
    ari   = {k: v[:min_n] for k, v in ari.items()}
    sil   = {k: v[:min_n] for k, v in sil.items()}

# =============================================================================
# SHAPIRO-WILK
# =============================================================================

shapiro_rows = []

for metric_name, metric_data in [("ARI", ari), ("Bootstrap_Silhouette", sil)]:
    print(f"\nShapiro-Wilk — {metric_name} distributions:")
    print(f"{'Stage':<35} {'W stat':>10} {'p value':>10} {'Normal':>8}")
    print("-" * 65)
    for stage in stage_list:
        stat, p = shapiro(metric_data[stage])
        normal  = "✓" if p > 0.05 else "✗"
        print(f"  {stage:<33} {stat:>10.4f} {p:>10.4f} {normal:>8}")
        shapiro_rows.append({
            "Stage": stage, "Metric": metric_name,
            "Type": f"{metric_name} distribution",
            "W_statistic": round(stat, 4),
            "p_value": round(p, 4),
            "normal": p > 0.05,
        })

    print(f"\nShapiro-Wilk — {metric_name} paired differences:")
    for s1, s2 in pairs:
        diff    = metric_data[s1] - metric_data[s2]
        stat, p = shapiro(diff)
        normal  = "✓" if p > 0.05 else "✗"
        label   = f"{s1} vs {s2}"
        print(f"  {label:<43} {stat:>10.4f} {p:>10.4f} {normal:>8}")
        shapiro_rows.append({
            "Stage": label, "Metric": metric_name,
            "Type": "Paired difference",
            "W_statistic": round(stat, 4),
            "p_value": round(p, 4),
            "normal": p > 0.05,
        })

shapiro_df = pd.DataFrame(shapiro_rows)

# =============================================================================
# WILCOXON SIGNED-RANK — SUCCESSIVE STAGES (with 95% CI on the paired delta)
# =============================================================================

wilcoxon_rows = []

for metric_name, metric_data in [("ARI", ari), ("Bootstrap_Silhouette", sil)]:
    print(f"\nWilcoxon signed-rank — {metric_name}")
    raw_pvals, w_stats, medians, pair_labels = [], [], [], []
    ci_los, ci_his = [], []

    for s1, s2 in pairs:
        diff        = metric_data[s1] - metric_data[s2]
        stat, p_raw = wilcoxon(diff, alternative="two-sided")
        raw_pvals.append(p_raw)
        w_stats.append(stat)
        medians.append(np.median(diff))
        pair_labels.append(f"{s1} vs {s2}")

        # 95% CI on the median difference (bootstrap-of-bootstrap)
        ci_lo, ci_hi = bootstrap_ci_of_stat(diff, stat_fn=np.median)
        ci_los.append(ci_lo)
        ci_his.append(ci_hi)

    _, pvals_fdr, _, _ = multipletests(raw_pvals, method="fdr_bh")

    for label, w, med, p_raw, p_fdr, ci_lo, ci_hi in zip(
            pair_labels, w_stats, medians, raw_pvals, pvals_fdr, ci_los, ci_his):
        log_fdr = -np.log10(p_fdr) if p_fdr > 0 else np.inf
        sig     = "✓" if p_fdr < 0.05 else "✗"
        wilcoxon_rows.append({
            "Metric":       metric_name,
            "Comparison":   label,
            "Median_delta": round(med, 4),
            "CI95_lower":   round(ci_lo, 4),
            "CI95_upper":   round(ci_hi, 4),
            "W_statistic":  round(w, 1),
            "p_raw":        p_raw,
            "p_fdr":        p_fdr,
            "-log10_p_fdr": round(log_fdr, 4),
            "significant":  p_fdr < 0.05,
        })
        print(f"  {label:<48} Δmedian={med:+.4f} "
              f"[{ci_lo:+.4f}, {ci_hi:+.4f}]  p_fdr={p_fdr:.4f} {sig}")

wilcoxon_df = pd.DataFrame(wilcoxon_rows)

# =============================================================================
# SUMMARY (now with 95% CI columns for each stage's raw distribution)
# =============================================================================

summary_rows = []
for stage in stage_list:
    for metric_name, metric_data in [("ARI", ari), ("Bootstrap_Silhouette", sil)]:
        arr = metric_data[stage]
        ci_lo, ci_hi = empirical_ci(arr)  # percentile CI of the raw bootstrap distribution
        med_ci_lo, med_ci_hi = bootstrap_ci_of_stat(arr, stat_fn=np.median)  # CI of the median

        summary_rows.append({
            "Stage":         stage,
            "Metric":        metric_name,
            "Median":        round(np.median(arr), 4),
            "Median_CI95_lo": round(med_ci_lo, 4),
            "Median_CI95_hi": round(med_ci_hi, 4),
            "Mean":          round(np.mean(arr), 4),
            "SD":            round(np.std(arr), 4),
            "Dist_CI95_lo":  round(ci_lo, 4),   # 2.5th percentile of raw values
            "Dist_CI95_hi":  round(ci_hi, 4),   # 97.5th percentile of raw values
            "IQR_25":        round(np.percentile(arr, 25), 4),
            "IQR_75":        round(np.percentile(arr, 75), 4),
        })
summary_df = pd.DataFrame(summary_rows)

print("\nSummary with 95% CIs:")
print(summary_df.to_string(index=False))

# =============================================================================
# SAVE EXCEL
# =============================================================================

excel_path = os.path.join(OUTPUT_DIR, "ari_stability_comparison.xlsx")
with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    wilcoxon_df.to_excel(writer, sheet_name="Wilcoxon_Tests", index=False)
    summary_df.to_excel(writer,  sheet_name="Summary",        index=False)
    shapiro_df.to_excel(writer,  sheet_name="Shapiro_Wilk",   index=False)

print(f"\n✓ Saved: ari_stability_comparison.xlsx")

# =============================================================================
# FIGURE — violin plots with significance brackets + 95% CI error bars
# =============================================================================

def sig_stars(p):
    if p < 0.001:  return "***"
    elif p < 0.01: return "**"
    elif p < 0.05: return "*"
    else:          return "ns"

SHORT_LABELS = {
    "Spec":                 "Spec",
    "Spec+Info": "Spec+Info",
    "Spec+Info+Temp": "Spec+Info\n+Temp",
}

COLORS = ["#AED6F1", "#5DADE2", "#2E86C1"]

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for ax, metric_name, metric_data in zip(axes, ["ARI", "Bootstrap_Silhouette"], [ari, sil]):

    data = [metric_data[s] for s in stage_list]

    plot_df = pd.DataFrame({
        "value": np.concatenate(data),
        "stage": np.repeat(stage_list, [len(metric_data[s]) for s in stage_list])
    })

    sns.violinplot(data=plot_df, x="stage", y="value", order=stage_list,
                   palette=COLORS, inner="box", ax=ax)
    ax.tick_params(axis="y", labelsize=15)
    ax.set_xticks(range(len(stage_list)))
    ax.set_xticklabels([SHORT_LABELS[s] for s in stage_list], fontsize=10)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_title(f"Clustering Stability — {metric_name}",
                 fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    sig_rows = wilcoxon_df[
        (wilcoxon_df["Metric"] == metric_name) &
        (wilcoxon_df["significant"])
    ]

    all_vals   = np.concatenate(data)
    y_max      = all_vals.max()
    y_range    = all_vals.max() - all_vals.min()
    bracket_h  = y_range * 0.03
    bracket_gap = y_range * 0.15

    bracket_count = 0
    for _, row in sig_rows.iterrows():
        parts_label = row["Comparison"].split(" vs ")
        s1, s2 = parts_label[0], parts_label[1]
        if s1 not in stage_list or s2 not in stage_list:
            continue
        if abs(stage_list.index(s1) - stage_list.index(s2)) != 1:
            continue

        x1 = stage_list.index(s1)
        x2 = stage_list.index(s2)
        y  = y_max + bracket_gap + bracket_count * (bracket_h + bracket_gap)

        ax.plot([x1, x1, x2, x2],
                [y, y + bracket_h, y + bracket_h, y],
                lw=1.2, color="black", zorder=5)
        ax.text((x1 + x2) / 2, y + bracket_h * 1.3,
                sig_stars(row["p_fdr"]),
                ha="center", va="bottom", fontsize=10, zorder=5)
        bracket_count += 1

    if bracket_count:
        new_top = (y_max + bracket_gap
                   + bracket_count * (bracket_h + bracket_gap)
                   + bracket_gap)
        ax.set_ylim(ax.get_ylim()[0], new_top)

plt.tight_layout()
fig_path = os.path.join(OUTPUT_DIR, "figure1_stability_violins.png")

plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"✓ Saved: {fig_path}")
