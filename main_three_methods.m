clear; clc; close all

% ---- Paths ----
data_dir = 'C:\Users\yyao\Documents\Experiments\data\Davina_study1';
% Find all subject data files
files = dir(fullfile(data_dir, 'dataSubject*.mat'));

METHOD = "msm"; % choose between "ls", "hmm", "msm"
OVERWRITE = false;  % set true to force recompute even if results exist
USE_TIMEOUTS = true;
FOLD_TIMEOUT_SEC = 180;      % per-subject time budget (requires Parallel Toolbox)

target_fs = 8;
l_audio = 1;
offset_audio = 0;
l_eeg = 4;
offset_eeg = 3;

% ---- LS-specific windowing (ignored by MSM) ----
WINDOW_SEC = 30;   % window length in seconds (edit as desired)
window_samples  = round(WINDOW_SEC * target_fs);  % samples per window

% Make results folder under *current* folder
out_dir = fullfile(pwd, sprintf('%s_bw_res', METHOD));
if METHOD ~= "msm"
    out_dir = fullfile(out_dir, sprintf('%ds', WINDOW_SEC));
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
        % --- Split data into training and testing sets ---
        % Data for training the decoder (trials 1,4,6)
        [audio_train, eeg_train, ~, binary_modul_train, ~] = preprocessing( ...
            S.audioTrials, S.eegTrials, S.modulations, S.fs, ...
            'target_fs', target_fs, 'show_plots', false, ...
            'trials_to_exclude', [2,3,5,7,8]);
        % Data for testing (Part 1, trials 2,3,5)
        [audio_test, eeg_test, ~, binary_modul_test, ~] = preprocessing( ...
            S.audioTrials, S.eegTrials, S.modulations, S.fs, ...
            'target_fs', target_fs, 'show_plots', false, ...
            'trials_to_exclude', [1,4,6,7,8]);
        % Data for fitting the HMM emission probabilities. Only used if METHOD=="hmm"
        [audio_mix, eeg_mix, ~, binary_modul_mix, ~] = preprocessing( ...
            S.audioTrials, S.eegTrials, S.modulations, S.fs, ...
            'target_fs', target_fs, 'show_plots', false, ...
            'trials_to_exclude', [1,2,3,4,5,6]);
        % Take the first 5 min and last 5 min
        audio_trainB_att = audio_mix(1:5*60*target_fs, :);
        eeg_trainB_att   = eeg_mix(1:5*60*target_fs, :);
        audio_trainB_inatt = audio_mix(end-5*60*target_fs+1:end, :);
        eeg_trainB_inatt   = eeg_mix(end-5*60*target_fs+1:end, :);
        % Add the 10 min in the middle to test data
        audio_test = [audio_test; audio_mix(5*60*target_fs+1:end-5*60*target_fs, :)];
        eeg_test   = [eeg_test;   eeg_mix(  5*60*target_fs+1:end-5*60*target_fs, :)];
        binary_modul_test = [binary_modul_test; binary_modul_mix(5*60*target_fs+1:end-5*60*target_fs)];

        % --- Preprocess & hankelize ---
        audio_train = hankelize(audio_train, l_audio, offset_audio);
        d_audio = size(audio_train, 2);
        eeg_train   = hankelize(eeg_train, l_eeg, offset_eeg);
        d_eeg = size(eeg_train, 2);
        audio_train = zscore_per_window(audio_train, 30*target_fs);
        eeg_train   = zscore_per_window(eeg_train,   30*target_fs);

        audio_test = hankelize(audio_test, l_audio, offset_audio);
        audio_test = zscore_per_window(audio_test, 30*target_fs);
        eeg_test   = hankelize(eeg_test, l_eeg, offset_eeg);
        eeg_test   = zscore_per_window(eeg_test,   30*target_fs);

        audio_trainB_att = hankelize(audio_trainB_att, l_audio, offset_audio);
        audio_trainB_att = zscore_per_window(audio_trainB_att, 30*target_fs);
        eeg_trainB_att   = hankelize(eeg_trainB_att, l_eeg, offset_eeg);
        eeg_trainB_att   = zscore_per_window(eeg_trainB_att,   30*target_fs);

        audio_trainB_inatt = hankelize(audio_trainB_inatt, l_audio, offset_audio);
        audio_trainB_inatt = zscore_per_window(audio_trainB_inatt, 30*target_fs);
        eeg_trainB_inatt   = hankelize(eeg_trainB_inatt, l_eeg, offset_eeg);
        eeg_trainB_inatt   = zscore_per_window(eeg_trainB_inatt,   30*target_fs);


        results = struct( ...
            'EstMdl',     [], ...
            'ss',         [], ...
            'mod',        [], ...
            'logL',       NaN, ...
            'tCPU',       NaN, ...
            'beta1_init', []);

        subject_failed = false;
        fail_reason    = '';


        % --- Train initial decoder using backward model ---
        joint_cov_ae = cov([audio_train eeg_train]);
        cov_ae = joint_cov_ae(1:d_audio, d_audio+1:d_audio+d_eeg);
        cov_ee = lwcov(eeg_train);
        beta1_init = cov_ae/(cov_ee);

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
                                    audio_test, eeg_test, beta1_init, beta2_init, transMat);
                    wait(fM, 'finished', FOLD_TIMEOUT_SEC);
                    if ~strcmp(fM.State, 'finished')
                        cancel(fM);
                        subject_failed = true;
                        fail_reason = sprintf('timeout after %ds in fold %d', FOLD_TIMEOUT_SEC, k);
                        warning('Subject %s: %s — skipping subject.', filename, fail_reason);
                        break
                    end
                    [EstMdl, ss, logL, tCPU] = fetchOutputs(fM);
                else
                    % No programmatic timeout (no Parallel Toolbox)
                    [EstMdl, ss, logL, tCPU] = msm_backward( ...
                        audio_test, eeg_test, beta1_init, beta2_init, transMat);
                end

            case "ls"
                % ---- LS baseline: windowed correlation via ls_backward ----
                % Enforce (by assumption) that T is multiple of window_samples.
                Ttest = size(audio_test, 1);
                if mod(Ttest, window_samples) ~= 0
                    error('For LS: test length (%d) must be a multiple of window_samples (%d).', ...
                            Ttest, window_samples);
                end
                tic;
                ss       = ls_backward(audio_test, eeg_test, beta1_init, window_samples); 
                EstMdl   = [];          % not applicable
                logL     = NaN;         % not applicable
                tCPU     = toc;

            case "hmm"
                % ---- HMM: forward-backward algorithm via hmm_backward ----
                tic;
                pi0 = [0.5; 0.5];
                p_switch = 0.2;
                A  = [1-p_switch, p_switch; p_switch, 1-p_switch];
                ss = hmm_postprocessing(audio_test, eeg_test, beta1_init, window_samples, pi0, A, ...
                                        audio_trainB_att, eeg_trainB_att, audio_trainB_inatt, eeg_trainB_inatt);
                tCPU = toc;
                EstMdl   = [];          % not applicable
                logL     = NaN;         % not applicable
                tCPU     = toc;

            otherwise
                error('Unknown METHOD: %s (expected ''msm'', ''ls'', ''hmm'')', METHOD);
        end


        results.EstMdl     = EstMdl;
        results.ss         = ss;
        results.mod        = binary_modul_test;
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