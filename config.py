"""
Shared paths and settings for every Python script in this repository.

Set these environment variables (or edit the defaults below):

    EEG_DATA_DIR          folder holding the input spreadsheets (not distributed)
    EEG_RESULTS_DIR       folder where every script writes its outputs
    EEG_FEATURE_WORKBOOK  stage-feature workbook (one sheet per clustering stage)
    EEG_CLINICAL_FILE     per-patient clinical/EEG-report variables (Figure 2B-G)

Inputs and outputs are kept apart so that a rerun never overwrites the
original results.
"""

import os

DATA_DIR = os.environ.get("EEG_DATA_DIR", "data")
RESULTS_DIR = os.environ.get("EEG_RESULTS_DIR", "results")

# Participant-level features of the 19 retained EEG features, one sheet per
# clustering stage (spec, spec+info, spec+info+temp). Columns: IDs, the
# features, and the metadata columns listed in META_COLS.
FEATURE_WORKBOOK = os.environ.get("EEG_FEATURE_WORKBOOK",
                                  os.path.join(DATA_DIR, "stage_features.xlsx"))

# Clinical variables per patient, used only post hoc (Figure 2B-G).
CLINICAL_FILE = os.environ.get("EEG_CLINICAL_FILE",
                               os.path.join(DATA_DIR, "features_clinical.xlsx"))

# The three sequential clustering stages of the manuscript.
STAGES = ["spec", "spec+info", "spec+info+temp"]
STAGE_LABELS = {
    "spec": "Spectral",
    "spec+info": "+ Information structure",
    "spec+info+temp": "+ Temporal asymmetry",
}

# Non-feature columns of the stage workbook. They are never used as
# clustering features. "Favorable" (1 = CPC 1-2 at discharge) is used only
# post hoc, to order cluster labels and to describe the clusters.
META_COLS = ["IDs", "Outcome", "Favorable", "WLST", "Discharge_CPC", "cluster"]

# Final model reported in the manuscript (spec+info+temp stage). These are
# selected by clustering_grid_search.py and read back from its
# best_solution_summary.xlsx by the downstream scripts; they are listed here
# for reference only.
#   k for the KNN graph = 11. As in every script here, k counts the patient
#   itself (sklearn NearestNeighbors(n_neighbors=k) returns the point as its
#   own first neighbour), so each patient is linked to its 10 nearest
#   other patients.
FINAL_K_GRAPH = 11
FINAL_RESOLUTION = 0.8
FINAL_N_PCS = 4
N_BOOTSTRAP = 500
RANDOM_STATE = 42


def stage_dir(kind, stage=None):
    """Output folder RESULTS_DIR/<kind>[/<stage>], created on demand."""
    path = os.path.join(RESULTS_DIR, kind) if stage is None else os.path.join(RESULTS_DIR, kind, stage)
    os.makedirs(path, exist_ok=True)
    return path


def feature_columns(df):
    """Clustering features of a stage sheet: every column except META_COLS."""
    return [c for c in df.columns if c not in META_COLS]


def load_stage(stage):
    """Read one stage sheet of FEATURE_WORKBOOK, dropping rows without an ID."""
    import pandas as pd
    df = pd.read_excel(FEATURE_WORKBOOK, sheet_name=stage, engine="openpyxl")
    return df.dropna(subset=["IDs"]).reset_index(drop=True)


def load_hyperparameters(stage):
    """Grid-search winner for a stage, from clustering_grid_search.py output."""
    import pandas as pd
    path = os.path.join(RESULTS_DIR, "grid_search", stage, "best_solution_summary.xlsx")
    df = pd.read_excel(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    d = dict(zip(df["metric"].astype(str).str.strip().str.lower(), df["value"]))
    missing = [k for k in ("n_components", "resolution", "k_graph", "k_impute") if k not in d]
    assert not missing, f"[{stage}] missing hyperparameters {missing} in {path}"
    return {
        "n_pcs": int(round(float(d["n_components"]))),
        "resolution": float(d["resolution"]),
        "k_graph": int(round(float(d["k_graph"]))),
        "k_impute": int(round(float(d["k_impute"]))),
    }


def ordered_cluster_labels(stage):
    """Final Leiden labels of a stage, renumbered so that cluster 0 has the
    highest favorable-outcome rate (ties: higher mean z-scored raw delta
    power first). Relabeling does not change membership.
    Returns a DataFrame with columns IDs, cluster, leiden_cluster."""
    import pandas as pd
    assign = pd.read_excel(os.path.join(RESULTS_DIR, "grid_search", stage, "final_cluster_assignments.xlsx"))
    base = load_stage(stage)[["IDs", "Favorable", "raw_delta_power"]]
    df = assign[["IDs", "Cluster"]].merge(base, on="IDs", how="left", validate="one_to_one")
    assert df[["Favorable", "raw_delta_power"]].notna().all().all(), "patients missing Favorable/raw_delta_power"
    df["delta_z"] = (df["raw_delta_power"] - df["raw_delta_power"].mean()) / df["raw_delta_power"].std()
    order = (df.groupby("Cluster").agg(fav=("Favorable", "mean"), dz=("delta_z", "mean"))
               .sort_values(["fav", "dz"], ascending=[False, False]).index)
    mapping = {old: new for new, old in enumerate(order)}
    return pd.DataFrame({"IDs": df["IDs"], "cluster": df["Cluster"].map(mapping), "leiden_cluster": df["Cluster"]})
