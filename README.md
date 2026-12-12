# Temporal irreversibility and EEG brain states after cardiac arrest

Analysis code for:

> Borromeo S, Sanz Perl Y, Mahbub MN, Sharma Y, Manasova D, Deco G, Sitt JD, Small S, Solodkin A, Sharma K.
> **Temporal Irreversibility Improves EEG-Based Characterization of Brain States after Cardiac Arrest.**
> *Clinical Neurophysiology* (submitted). DOI: to be added.

The code covers the analysis from day-level EEG features to the figures:

- temporal irreversibility (a study-specific adaptation of INSIDEOUT, Deco et al. 2022), in MATLAB;
- the NICE EEG markers;
- redundancy reduction of the features (VIF + mutual-information variable clustering);
- staged patient clustering (PCA, KNN graph, Leiden), its bootstrap robustness, and the post hoc interpretation.

**No patient data are included.** All scripts read their inputs from a data folder you provide. The data are available from the corresponding author on reasonable request (see the manuscript's Data availability statement).

## Contents

| Step | Script | Produces (manuscript) |
|---|---|---|
| 1 | `matlab/insideout_irreversibility.m` (+ `matlab/makecont.m`) | Day-level irreversibility, delta/theta/alpha/full band (Methods S2, Table S1) |
| 2 | `eeg_marker_extraction.py` | Day-level NICE markers: PSD, permutation entropy, Kolmogorov complexity, wSMI (Table S1) |
| 3 | *day-level → participant-level averaging (not yet included, see below)* | Participant-level features |
| 4 | `vif_mi_feature_selection.py` | Redundancy reduction: 19 retained features (Table S1); bootstrap Jaccard 0.86 and permutation P = 0.01 (Results) |
| 5 | `clustering_grid_search.py` | Hyperparameters and final Leiden clusters per stage (Methods) |
| 6 | `harrell_bootstrap_stability.py` | 500-resample bootstrap ARI and silhouette per stage |
| 7 | `violin_plot_cluster_stability.py` | **Figure 1**, Wilcoxon signed-rank tests with BH-FDR |
| 8 | `cluster_heatmaps.py` | **Figure 2A**, **Figure S1**, Kruskal–Wallis / Mann–Whitney tests |
| 9 | `clinical_variable_proportions.py` | **Figure 2B–G** (proportions with 95% Wilson CIs) |
| 10 | `cluster_transition_sankey.py` | **Figure 3** (cluster transitions across stages) |
| 11 | `cluster_tree_analysis.py` | PCA loadings and patient PC scores per stage (64.1% variance, final stage) |
| 12 | `varimax_rotation.py` | Varimax-rotated components RC1–RC4 |
| 13 | `rotated_component_loading_plots.py` | **Figure 4A** |
| 14 | `cluster_shap_analysis.py` | Random-forest surrogate (OOB weighted one-vs-rest AUC 0.98) and **Figure 4B** |

`config.py` holds the shared paths, the three stage names and the input format.

## Setup

Python 3.X (TODO: version used) with the package versions in `requirements.txt`. MATLAB RXXXX (TODO: version used) with the Signal Processing and the Statistics and Machine Learning toolboxes.

The Python environment used `mne==1.2.0` for feature extraction. Preprocessing used MNE-Python 1.7.0 (Methods S1), which is not part of this repository.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install git+https://github.com/nice-tools/nice.git@e54fe9eda1318e3612b9a9e87a8e5d85c4b9f589
```

Point the scripts at your data and an output folder:

```bash
export EEG_DATA_DIR=/path/to/data            # input spreadsheets
export EEG_RESULTS_DIR=/path/to/results      # all outputs are written here
export EEG_FEATURE_WORKBOOK=/path/to/data/stage_features.xlsx
export EEG_CLINICAL_FILE=/path/to/data/features_clinical.xlsx
export EEG_INPUT_DIR=/path/to/epochs         # step 2 only
```

## Inputs

| Input | Used by | Format |
|---|---|---|
| Preprocessed day-level EEG | step 1 | Folder per patient-day `ID<patient>_D<day>/` with EEGLAB `.set` files (variable `data`: channels × samples × epochs; 21 scalp channels in rows 1–21; 200 Hz) |
| Epoched day-level EEG | step 2 | MNE `*-epo.fif`, one per patient-day, already low-pass filtered at 30 Hz (Methods S1) |
| Feature-selection inputs | step 4 | Three spreadsheets in `EEG_DATA_DIR`, one per stage, each holding every candidate feature up to that stage: `freq_based_metrics_rda.xlsx`, `jaco+freq_rda.xlsx`, `jaco+freq+irr_rda.xlsx` (26 candidate features in total, no missing values). Columns: `IDs`, `Outcome`, `WLST`, `Discharge_CPC`, features |
| Stage feature workbook | steps 5–14 | `EEG_FEATURE_WORKBOOK`, sheets `spec`, `spec+info`, `spec+info+temp` with the 8, 16 and 19 retained features. Columns: `IDs`, features, `Favorable` (1 = CPC 1–2 at discharge), `WLST`, `Discharge_CPC` |
| Clinical variables | step 9 | `EEG_CLINICAL_FILE`, first sheet: `IDs` + 0/1 indicator columns |

## Running

```bash
# 1. irreversibility (MATLAB)
matlab -batch "addpath('matlab'); insideout_irreversibility('/path/to/day_eeg', '$EEG_RESULTS_DIR/irreversibility')"

# 2. NICE markers
python eeg_marker_extraction.py

# 4. feature selection: the defaults are the manuscript run
python vif_mi_feature_selection.py

# 5-14. clustering, robustness, figures (in this order)
python clustering_grid_search.py
python harrell_bootstrap_stability.py
python violin_plot_cluster_stability.py
python cluster_heatmaps.py
python clinical_variable_proportions.py
python cluster_transition_sankey.py
python cluster_tree_analysis.py
python varimax_rotation.py
python rotated_component_loading_plots.py
python cluster_shap_analysis.py
```

Steps 5–14 read only the stage feature workbook, the clinical file and the outputs of earlier steps. Each script lists its inputs and outputs in its docstring.

## Notes for reproducing the reported values

- **Stages.** Clustering is run in three stages: `spec` (spectral), `spec+info` (+ complexity and connectivity) and `spec+info+temp` (+ irreversibility). Hyperparameters are tuned separately at each stage by grid search, maximising mean bootstrap ARI. The selected values were:
  - `spec`: k = 10, 5 PCs, resolution 0.8.
  - `spec+info`: k = 10, 4 PCs, resolution 0.7.
  - `spec+info+temp`: **k = 11, 4 PCs, resolution 0.8**.
- **KNN graph k.** In every script, k counts the patient itself. `NearestNeighbors(n_neighbors=k)` returns each point as its own first neighbour, and that self-match is skipped. With k = 11, each patient is therefore linked to its 10 nearest other patients. Edge weights are 1 / (1 + Euclidean distance) in PCA space.
- **Cluster labels.** Leiden labels are renumbered C0, C1, … in descending order of favourable-outcome rate. Ties are broken by higher mean z-scored raw delta power. Renumbering never changes membership (`config.ordered_cluster_labels`). Final cluster sizes are C0–C4 = 20/13/16/13/11.
- **Feature selection run.** The run behind Table S1 and the Jaccard/permutation results used 26 candidate features (spectral, complexity/connectivity and irreversibility). All 26 are complete for every patient, so no values are imputed. The imputation code in `vif_mi_feature_selection.py` (and the imputers in the clustering scripts) is kept for inputs with missing values but does nothing on the study's data. The reported statistics are `reselect_jaccard_mean` (0.856) and `shuffle_p` (0.013) in `feature_selection/vifstep_validation.xlsx`. The script's internal reference clustering (k = 10) serves only these validation statistics.
- **Bootstrap comparisons.** All stages use the same 500 resamples (seed 42). Figure 1 compares successive stages with the Wilcoxon signed-rank test, with BH-FDR applied per metric.
- **Not reported.** `harrell_bootstrap_stability.py` also computes null-dataset references, and `cluster_tree_analysis.py` also fits a PC-space random forest. Neither result is reported in the manuscript.
- **Irreversibility.** Reversing time turns the lagged pair (i at t, j at t + τ) into (j at t, i at t + τ). The time-reversed MI matrix is therefore the transpose of the forward one, and the measure is the mean squared asymmetry of lagged MI between component pairs (diagonal terms are 0).
- Random seeds are fixed (42) wherever there is randomness.
- Outputs contain patient IDs. Keep `EEG_RESULTS_DIR` out of version control; `.gitignore` excludes data and result files.

## Disclaimer

This repository was written with the aid of generative Artificial Intelligence. All coding decisions were made, approved, and edited by the research team. 

## License

MIT, see `LICENSE`. The NICE toolbox and INSIDEOUT are the work of their respective authors; please cite them (Engemann et al. 2018; Sitt et al. 2014; Deco et al. 2022) when using this code.


