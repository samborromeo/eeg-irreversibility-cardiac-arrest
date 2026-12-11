"""
Day-level quantitative EEG markers (Methods, "EEG features"; Table S1),
computed with the NICE toolbox (nice.markers):

    spectral       raw and normalized PSD (Welch, 1-45 Hz estimator; normalized
                   PSD is relative to 1-45 Hz) in delta 1-4, theta 4-8, alpha 8-13 Hz
    complexity     Kolmogorov complexity; permutation entropy with tau = 8 (theta)
                   and tau = 4 (alpha)
    connectivity   weighted symbolic mutual information (wSMI), kernel 3, tau = 8
                   (theta) and 4 (alpha); NICE applies its default current-source-
                   density transform before wSMI (bypass_csd=False)

Each measure is summarised by
    level      ("<name>")      mean over epochs and channels (and channel pairs)
    variance   ("<name>_var")  variance across epochs of the per-epoch value
                               averaged over channels (temporal variability)

Input:  EEG_INPUT_DIR, one MNE Epochs file ("*-epo.fif") per patient-day: the
        preprocessed, chronologically concatenated day-level EEG, already
        low-pass filtered at 30 Hz during preprocessing (Methods S1).
Output: RESULTS_DIR/eeg_markers/day_level_markers.xlsx, one row per file
        (the "file" column identifies the patient-day). Day-level values are
        then averaged with equal weight across days per patient.

Note: uses the private nice API `_reduce_to`; pin nice to the commit used.
"""

import pandas as pd
from pathlib import Path
import numpy as np
import mne
import os
import nice
from nice.markers import (KolmogorovComplexity, PowerSpectralDensityEstimator,
                          PowerSpectralDensity, SymbolicMutualInformation, PermutationEntropy, PowerSpectralDensitySummary)

import config

INPUT_DIR = os.environ.get("EEG_INPUT_DIR", os.path.join(config.DATA_DIR, "epochs"))
OUTPUT_FILE = os.path.join(config.stage_dir("eeg_markers"), "day_level_markers.xlsx")

mne.viz.set_browser_backend('matplotlib')

column_names = ['file', 'komplexity', 'theta_pe', 'alpha_pe', 'theta_wSMI',
                'alpha_wSMI', 'delta', 'delta_n', 'theta',
                'theta_n', 'alpha', 'alpha_n', 'komplexity_var', 'theta_pe_var', 'alpha_pe_var', 'theta_wSMI_var',
                'alpha_wSMI_var', 'delta_var', 'delta_n_var', 'theta_var',
                'theta_n_var', 'alpha_var', 'alpha_n_var']

def all_markers(epochs, tmin=None, tmax=None):
    psds_params = dict(n_fft=4096, n_overlap=100, n_jobs=-1, nperseg=128)

    base_psd = PowerSpectralDensityEstimator(
        psd_method='welch', tmin=None, tmax=None, fmin=1., fmax=45.,
        psd_params=psds_params, comment='default')

    reduction_func = [

            {'axis': 'epochs', 'function': np.mean},

            {'axis': 'channels', 'function': np.mean},

            {'axis': 'frequency', 'function': np.sum}]

    delta = PowerSpectralDensity(estimator=base_psd, fmin=1., fmax=4, normalize=False, comment='delta')
    delta.fit(epochs)
    datadelta = delta._reduce_to(reduction_func, target='channels', picks=None)
    datadelta_var = delta._reduce_to(reduction_func, target='epochs', picks=None)
    var_delta = np.var(datadelta_var)

    delta_n = PowerSpectralDensity(estimator=base_psd, fmin=1., fmax=4.,normalize=True, comment='deltan')
    delta_n.fit(epochs)
    datadelta_n = delta_n._reduce_to(reduction_func, target='channels', picks=None)
    datadelta_n_var = delta_n._reduce_to(reduction_func, target='epochs', picks=None)
    var_delta_n = np.var(datadelta_n_var)

    alpha_n = PowerSpectralDensity(estimator=base_psd, fmin=8., fmax=13.,normalize=True, comment='alphan')
    alpha_n.fit(epochs)
    dataalpha_n = alpha_n._reduce_to(reduction_func, target='channels', picks=None)
    dataalpha_n_var = alpha_n._reduce_to(reduction_func, target='epochs', picks=None)
    var_alpha_n = np.var(dataalpha_n_var)

    alpha = PowerSpectralDensity(estimator=base_psd, fmin=8., fmax=13.,normalize=False, comment='alpha')
    alpha.fit(epochs)
    dataalpha = alpha._reduce_to(reduction_func, target='channels', picks=None)
    dataalpha_var = alpha._reduce_to(reduction_func, target='epochs', picks=None)
    var_alpha = np.var(dataalpha_var)

    theta_n = PowerSpectralDensity(estimator=base_psd, fmin=4., fmax=8., normalize=True, comment='thetan')
    theta_n.fit(epochs)
    datatheta_n = theta_n._reduce_to(reduction_func, target='channels', picks=None)
    datatheta_n_var = theta_n._reduce_to(reduction_func, target='epochs', picks=None)
    var_theta_n = np.var(datatheta_n_var)

    theta = PowerSpectralDensity(estimator=base_psd, fmin=4., fmax=8,normalize=False, comment='theta')
    theta.fit(epochs)
    datatheta = theta._reduce_to(reduction_func, target='channels', picks=None)
    datatheta_var = theta._reduce_to(reduction_func, target='epochs', picks=None)
    var_theta = np.var(datatheta_var)

    komplexity = KolmogorovComplexity(tmin=None, tmax=None, backend='python')
    komplexity.fit(epochs)

    reduction_func_info = [

        {'axis': 'epochs', 'function': np.mean},

        {'axis': 'channels', 'function': np.mean}]

    datakomplexity = komplexity._reduce_to(reduction_func_info, target='channels', picks=None)
    datakomplexity_var = komplexity._reduce_to(reduction_func_info, target='epochs', picks=None)
    var_komplexity = np.var(datakomplexity_var)

    theta_pe = PermutationEntropy(tmin=None, tmax=None, tau = 8)
    theta_pe.fit(epochs)
    data_theta_pe = theta_pe._reduce_to(reduction_func_info, target='channels', picks=None)
    data_theta_pe_var = theta_pe._reduce_to(reduction_func_info, target='epochs', picks=None)
    var_theta_pe = np.var(data_theta_pe_var)

    alpha_pe = PermutationEntropy(tmin=None, tmax=None, tau = 4)
    alpha_pe.fit(epochs)
    data_alpha_pe = alpha_pe._reduce_to(reduction_func_info, target='channels', picks=None)
    data_alpha_pe_var = alpha_pe._reduce_to(reduction_func_info, target='epochs', picks=None)
    var_alpha_pe = np.var(data_alpha_pe_var)

    reduction_func_mutual = [

        {'axis': 'epochs', 'function': np.mean},

        {'axis': 'channels', 'function': np.mean},

        {'axis': 'channels_y','function':np.mean}]

    theta_wSMI = SymbolicMutualInformation(tmin=None, tmax=None, kernel=3, tau=8,
                                        backend="python",
                    method_params={'nthreads': 'auto', 'bypass_csd': False}, method='weighted', comment='default')
    theta_wSMI.fit(epochs)
    data_theta_wSMI = theta_wSMI._reduce_to(reduction_func_mutual, target='channels', picks=None)
    data_theta_wSMI_var = theta_wSMI._reduce_to(reduction_func_mutual, target='epochs', picks=None)
    var_theta_wsMI = np.var(data_theta_wSMI_var)

    alpha_wSMI = SymbolicMutualInformation(tmin=None, tmax=None, kernel=3, tau=4,
                                     backend="python",
                  method_params={'nthreads': 'auto', 'bypass_csd': False}, method='weighted', comment='default')
    alpha_wSMI.fit(epochs)
    data_alpha_wSMI = alpha_wSMI._reduce_to(reduction_func_mutual, target='channels', picks=None)
    data_alpha_wSMI_var = alpha_wSMI._reduce_to(reduction_func_mutual, target='epochs', picks=None)
    var_alpha_wSMI = np.var(data_alpha_wSMI_var)

    df1 = pd.DataFrame([[None, np.mean(datakomplexity), np.mean(data_theta_pe),
                        np.mean(data_alpha_pe), np.mean(data_theta_wSMI),
                        np.mean(data_alpha_wSMI), np.mean(datadelta),
                        np.mean(datadelta_n), np.mean(datatheta),
                        np.mean(datatheta_n), np.mean(dataalpha),
                        np.mean(dataalpha_n), var_komplexity,
                        var_theta_pe, var_alpha_pe, var_theta_wsMI,
                        var_alpha_wSMI, var_delta, var_delta_n, var_theta,
                        var_theta_n, var_alpha, var_alpha_n]], columns = column_names)

    return df1

def append_to_excel(file_path, data):
    try:
        df = pd.read_excel(file_path)
    except FileNotFoundError:
        df = pd.DataFrame(columns=column_names)
    df = pd.concat([df, data], ignore_index=True)
    df.to_excel(file_path, index=False)

folder_path = INPUT_DIR  # folder of epoched recordings (*-epo.fif)

for fname in sorted(os.listdir(folder_path)):
    fpath = os.path.join(folder_path, fname)
    if os.path.isfile(fpath) and fname.endswith(".fif"):
        epochs = mne.read_epochs(Path(fpath))
        results = all_markers(epochs, tmin=None, tmax=None)
        results["file"] = fname
        append_to_excel(OUTPUT_FILE, results)
