function results = insideout_irreversibility(input_dir, output_dir)
%INSIDEOUT_IRREVERSIBILITY  Day-level temporal irreversibility of scalp EEG.
%
%   results = insideout_irreversibility(input_dir, output_dir)
%
%   Study-specific adaptation of the INSIDEOUT framework of Deco et al.
%   (2022) to 21-channel scalp EEG (Supplementary Methods S2).
%
%   For each patient-day and frequency band:
%     1. the day's preprocessed EEG is band-pass filtered (2nd-order
%        Butterworth, applied forward and backward with filtfilt, i.e.
%        zero phase) and each channel is mean-removed and linearly detrended;
%     2. PCA is performed on the 21 channels and the first NPC = 4 component
%        time series are kept;
%     3. for every ordered pair of components (i, j), the lagged correlation
%        between component i at time t and component j at time t + tau is
%        computed for the forward and for the time-reversed series
%        (tau = 18 samples = 90 ms at 200 Hz), and converted to mutual
%        information with the Gaussian approximation MI = -1/2 ln(1 - r^2);
%     4. irreversibility = mean over all i, j of the squared difference
%        between the forward and the time-reversed 4 x 4 MI matrices.
%
%   Note on step 4: reversing time maps the lagged pair (i at t, j at t+tau)
%   to (j at t, i at t+tau), so the time-reversed matrix equals the transpose
%   of the forward one. The measure is therefore the mean squared asymmetry
%   of the lagged MI between component pairs; diagonal terms are zero.
%
%   Bands (Supplementary Table S1): delta 1-4, theta 4-8, alpha 8-13 and
%   full band 1-13 Hz.
%
%   INPUT
%     input_dir   folder with one subfolder per patient-day, named
%                 ID<patient>_D<day> (e.g. ID12_D2). Each subfolder holds the
%                 day's preprocessed recording segment(s) as EEGLAB-format
%                 .set files whose variable "data" is channels x samples x
%                 epochs, with the 21 scalp EEG channels in rows 1-21.
%                 Segments are read in file-name order and their epochs are
%                 concatenated in time (makecont.m) before filtering, so the
%                 lagged correlations span epoch and segment boundaries.
%     output_dir  folder for the results (created if needed).
%
%   OUTPUT
%     results     table with one row per patient-day and band:
%                 PatientID, Day, Band, Irreversibility, VarExplained
%                 (VarExplained = % variance of the 21 channels captured by
%                 the first NPC components). Also saved as
%                 output_dir/irreversibility_day_level.csv and .mat.
%                 Day-level values are then averaged with equal weight across
%                 days for each patient.
%
%   Requires: Signal Processing Toolbox (butter, filtfilt, detrend),
%             Statistics and Machine Learning Toolbox (pca, corr).
%
%   Reference: Deco G, Sanz Perl Y, Bocaccio H, Tagliazucchi E,
%   Kringelbach ML. The INSIDEOUT framework provides precise signatures of
%   the balance of intrinsic and extrinsic dynamics in brain states.
%   Commun Biol 2022;5:572.

% ---------------------------- parameters --------------------------------
N    = 21;     % scalp EEG channels (rows 1..N of the data)
NPC  = 4;      % principal components retained
TAU  = 18;     % lag in samples (90 ms at 200 Hz)
FS   = 200;    % sampling rate (Hz)
BANDS = struct('name', {'delta', 'theta', 'alpha', 'full_band'}, ...
               'range', {[1 4], [4 8], [8 13], [1 13]});
% ------------------------------------------------------------------------

if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

day_dirs = dir(fullfile(input_dir, 'ID*_D*'));
day_dirs = day_dirs([day_dirs.isdir]);
[~, order] = sort({day_dirs.name});
day_dirs = day_dirs(order);

rows = {};
for d = 1:numel(day_dirs)
    name = day_dirs(d).name;
    tok = regexp(name, '^ID(\d+)_D(\d+)$', 'tokens', 'once');
    if isempty(tok)
        fprintf('Skipping %s (name is not ID<patient>_D<day>)\n', name);
        continue
    end
    fprintf('Processing %s (%d of %d)\n', name, d, numel(day_dirs));

    % ---- load and concatenate the day's segments ----
    files = dir(fullfile(input_dir, name, '*.set'));
    files = files(~startsWith({files.name}, '.'));
    if isempty(files)
        fprintf('  no .set files, skipped\n');
        continue
    end
    [~, order] = sort({files.name});
    files = files(order);
    DATA = [];
    for f = 1:numel(files)
        S = load(fullfile(files(f).folder, files(f).name), '-mat', 'data');
        DATA = [DATA, makecont(S.data)]; %#ok<AGROW>
    end
    raw = double(DATA(1:N, :));

    for b = 1:numel(BANDS)
        [bf, af] = butter(2, BANDS(b).range / (FS / 2));

        % ---- band-pass, mean-remove, detrend ----
        tss = zeros(size(raw));
        for ch = 1:N
            x = filtfilt(bf, af, raw(ch, :));
            tss(ch, :) = detrend(x - mean(x, 'omitnan'));
        end
        Tm = size(tss, 2);

        % ---- PCA over channels ----
        X = tss';
        X = X - mean(X, 1);
        [~, pcats, latent] = pca(X);
        var_explained = sum(latent(1:NPC)) / sum(latent) * 100;
        ts = pcats(:, 1:NPC)';                 % NPC x T

        % ---- forward and time-reversed lagged MI ----
        FCtf = corr(ts(:, 1:Tm-TAU)',      ts(:, 1+TAU:Tm)');
        FCtr = corr(ts(:, Tm:-1:TAU+1)',   ts(:, Tm-TAU:-1:1)');
        Itauf = -0.5 * log(1 - FCtf .* FCtf);
        Itaur = -0.5 * log(1 - FCtr .* FCtr);

        irrev = mean((Itauf(:) - Itaur(:)).^2, 'omitnan');

        rows(end+1, :) = {string(tok{1}), string(tok{2}), string(BANDS(b).name), ...
                          irrev, var_explained}; %#ok<AGROW>
        fprintf('  %-9s irreversibility %.6f (%d PCs: %.1f%% variance)\n', ...
                BANDS(b).name, irrev, NPC, var_explained);
    end
end

results = cell2table(rows, 'VariableNames', ...
    {'PatientID', 'Day', 'Band', 'Irreversibility', 'VarExplained'});
writetable(results, fullfile(output_dir, 'irreversibility_day_level.csv'));
save(fullfile(output_dir, 'irreversibility_day_level.mat'), 'results');
fprintf('Saved %d rows to %s\n', height(results), output_dir);
end
