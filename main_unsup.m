clear; clc; close all

% ---- Paths ----
data_dir = 'Davina_study1';
% Find all subject data files
files = dir(fullfile(data_dir, 'dataSubject*.mat'));

METHOD = "msm"; % choose between "ls", "hmm", "msm"
OVERWRITE = true;  % set true to force recompute even if results exist
USE_TIMEOUTS = true;
FOLD_TIMEOUT_SEC = 240;      % per-subject time budget (requires Parallel Toolbox)

target_fs = 8;
l_eeg = 4;
offset_eeg = 3;
ar_order = 0;

% ---- LS/HMM-specific windowing (ignored by MSM) ----
WINDOW_SEC = 30;   % window length in seconds (edit as desired)
window_samples  = round(WINDOW_SEC * target_fs);  % samples per window

% ---- Data shifting such that the boundary of detecting window does not match with true labels ----
shift_samples = round(0.5 * target_fs * WINDOW_SEC + 10 * 60 * target_fs); % e.g., shift by window/2

% Make results folder under *current* folder
if shift_samples > 0
    out_dir = fullfile(pwd, sprintf('%s_bw_shifted_res', METHOD));
else
    out_dir = fullfile(pwd, sprintf('%s_bw_res', METHOD));
end
if METHOD ~= "msm"
    out_dir = fullfile(out_dir, sprintf('%ds', WINDOW_SEC));
else
    out_dir = fullfile(out_dir, sprintf('%ds_order%d', WINDOW_SEC, ar_order));
end
if ~exist(out_dir, 'dir'), mkdir(out_dir); end


for f = 1:numel(files)
    filename = files(f).name;
    filepath = fullfile(data_dir, filename);
    % Build expected results filename for this subject
    subjTag  = regexprep(filename, '^data', 'results');   % dataSubject7.mat -> resultsSubject7.mat
    savepath = fullfile(out_dir, subjTag);
    % Skip if already analyzed and not overwriting
    if exist(savepath, 'file') && ~OVERWRITE
        fprintf('Skipping %s — results already exist: %s\n', filename, savepath);
        continue
    elseif exist(savepath, 'file') && OVERWRITE
        fprintf('Overwriting existing results for %s -> %s\n', filename, savepath);
    end
    fprintf('\n=== Processing %s (%d of %d) ===\n', filename, f, numel(files));
    
    try
        % Load subject data
        S = load(filepath);
        % --- Preprocess & hankelize & normalize ---
        [audio, eeg, ~, binary_modul, ~] = preprocessing( ...
            S.audioTrials, S.eegTrials, S.modulations, S.fs, ...
            'target_fs', target_fs, 'show_plots', false, ...
            'trials_to_exclude', [], 'shift_samples', shift_samples);

        audio_hankel = hankelize(audio, 1, 0);
        d_audio = size(audio_hankel, 2);
        eeg_hankel = hankelize(eeg, l_eeg, offset_eeg);
        d_eeg = size(eeg_hankel, 2);

        audio_norm = zscore_per_window(audio_hankel, 30*target_fs);
        eeg_norm = zscore_per_window(eeg_hankel, 30*target_fs);
        
        results = struct( ...
            'EstMdl',     [], ...
            'ss',         [], ...
            'mod',        [], ...
            'logL',       NaN, ...
            'tCPU',       NaN, ...
            'beta1_init', []);

        subject_failed = false;
        fail_reason    = '';


        % --- Pre-clustering ---
        if METHOD == "msm"
            win_cluster_samples = 30 * target_fs; % for pre-clustering in msm, use 30s windows
        else
            win_cluster_samples = window_samples; % for ls and hmm, use same as testing
        end
        [beta1_init, gm_refined, beta_alldata, gm] = pre_clustering(audio_norm, eeg_norm, win_cluster_samples, 'plot', false, 'TopPercent', 25);

        switch lower(METHOD)
            case "msm"
                beta2_init = zeros(d_audio, d_eeg);
                transMat   = [0.9999 0.0001; 0.0001 0.9999];
                % ---- MSM with optional timeout guard ----
                if USE_TIMEOUTS
                    p = gcp('nocreate');
                    % If a thread pool is active, delete it
                    if ~isempty(p) && isa(p, 'parallel.ThreadPool')
                        delete(p);
                        p = [];
                    end
                    % Start a process-based local pool
                    if isempty(p)
                        parpool('local');
                        p = gcp;
                    end
                    fM = parfeval(p, @msm_backward, 4, ...
                                    audio_norm, eeg_norm, beta1_init, beta2_init, transMat, ar_order);
                    wait(fM, 'finished', FOLD_TIMEOUT_SEC);
                    if ~strcmp(fM.State, 'finished')
                        cancel(fM);
                        subject_failed = true;
                        fail_reason = sprintf('timeout after %ds in fold %d', FOLD_TIMEOUT_SEC, k);
                        warning('Subject %s: %s — skipping subject.', filename, fail_reason);
                        % If OVERWRITE is true, the result file of previous runs may still exist; delete it
                        if OVERWRITE && isfile(savepath)
                            delete(savepath);
                        end
                        break
                    end
                    [EstMdl, ss, logL, tCPU] = fetchOutputs(fM);
                else
                    % No programmatic timeout (no Parallel Toolbox)
                    [EstMdl, ss, logL, tCPU] = msm_backward( ...
                        audio_norm, eeg_norm, beta1_init, beta2_init, transMat, ar_order);
                end

            case "ls"
                % ---- LS baseline: windowed correlation via ls_backward ----
                % Enforce (by assumption) that T is multiple of window_samples.
                Ttest = size(audio_norm, 1);
                if mod(Ttest, window_samples) ~= 0
                    error('For LS: test length (%d) must be a multiple of window_samples (%d).', ...
                            Ttest, window_samples);
                end
                tic;
                ss       = ls_backward(audio_norm, eeg_norm, beta1_init, window_samples); 
                EstMdl   = [];          % not applicable
                logL     = NaN;         % not applicable
                tCPU     = toc;

            case "hmm"
                % ---- HMM: forward-backward algorithm via hmm_backward ----
                tic;
                pi0 = [0.5; 0.5];
                p_switch = WINDOW_SEC / 150; % e.g., 30s -> 0.2
                A  = [1-p_switch, p_switch; p_switch, 1-p_switch];
                ss = hmm_postprocessing(audio_norm, eeg_norm, beta_alldata, window_samples, pi0, A, 'gm', gm);
                % ss = hmm_postprocessing(audio_norm, eeg_norm, beta1_init, window_samples, pi0, A, 'gm', gm_refined);
                tCPU = toc;
                EstMdl   = [];          % not applicable
                logL     = NaN;         % not applicable
                tCPU     = toc;

            otherwise
                error('Unknown METHOD: %s (expected ''msm'', ''ls'', ''hmm'')', METHOD);
        end


        results.EstMdl     = EstMdl;
        results.ss         = ss;
        results.mod        = binary_modul;
        results.logL       = logL;
        results.tCPU       = tCPU;
        results.beta1_init = beta1_init;

        % If anything went wrong for this subject, skip saving
        if subject_failed
            fprintf('Not saving %s due to: %s\n', filename, fail_reason);
            clear results folds info audio_* eeg_* modulation_* beta* train_* test_*;
            continue
        end
        % --- Save per subject ---
        save(savepath, 'results');
        fprintf('Saved: %s\n', savepath);

        clear results folds info audio_* eeg_* modulation_* beta* train_* test_*;
    catch ME
        warning('Error processing %s: %s', filename, ME.message);
    end
end

fprintf('\nAll done. Results saved under: %s\n', out_dir);


%% Helper functions
function data_norm = zscore_per_window(data, window_samples)
    % Z-score data per window (along time dimension)
    T = size(data, 1);
    if mod(T, window_samples) ~= 0
        error('Data length (%d) must be a multiple of window_samples (%d).', T, window_samples);
    end
    nWindows = T / window_samples;
    data_norm = zeros(size(data));
    for w = 1:nWindows
        idx_start = (w-1)*window_samples + 1;
        idx_end   = w*window_samples;
        window_data = data(idx_start:idx_end, :);
        data_norm(idx_start:idx_end, :) = zscore(window_data, 0, 'all');
    end
end