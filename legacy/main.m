clear; clc; close all

% ---- Paths ----
data_dir = 'C:\Users\yyao\Documents\Experiments\data\Davina_study1';
% Find all subject data files
files = dir(fullfile(data_dir, 'dataSubject*.mat'));

METHOD = "ls";
MODE = "supcv";
SWHITEN = false;
OVERWRITE = false;  % set true to force recompute even if results exist
USE_TIMEOUTS = true;
FOLD_TIMEOUT_SEC = 180;      % per-fold time budget (requires Parallel Toolbox)

target_fs = 8;
l_audio = 1;
offset_audio = 0;
l_eeg = 4;
offset_eeg = 3;

% ---- LS-specific windowing (ignored by MSM) ----
WINDOW_SEC = 30;                              % window length in seconds (edit as desired)
window_samples  = round(WINDOW_SEC * target_fs);  % samples per window

% Make results folder under *current* folder
if SWHITEN
    out_dir = fullfile(pwd, sprintf('%s_bw_res_%s_swhiten', METHOD, MODE));
else
    out_dir = fullfile(pwd, sprintf('%s_bw_res_%s', METHOD, MODE));
end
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
        % --- Preprocess & hankelize ---
        [audio_concat, eeg_concat, modulation_concat, binary_modul, ~] = preprocessing( ...
            S.audioTrials, S.eegTrials, S.modulations, S.fs, ...
            'target_fs', target_fs, 'show_plots', false);
        audio_hankel = hankelize(audio_concat, l_audio, offset_audio);
        d_audio = size(audio_hankel, 2);
        eeg_hankel   = hankelize(eeg_concat, l_eeg, offset_eeg);
        d_eeg = size(eeg_hankel, 2);
        audio_hankel = zscore_per_window(audio_hankel, 30*target_fs);
        eeg_hankel   = zscore_per_window(eeg_hankel,   30*target_fs);

        % --- Split into folds ---
        [folds, info] = train_test_split(audio_hankel, eeg_hankel, ...
                                         binary_modul, target_fs, ...
                                         'BlockMinutes', 5);
        nFolds = numel(folds);
        results(nFolds) = struct( ...
            'EstMdl',     [], ...
            'ss',         [], ...
            'mod',        [], ...
            'logL',       NaN, ...
            'tCPU',       NaN, ...
            'beta1_init', []);

        subject_failed = false;
        fail_reason    = '';
        
        % --- Run each fold ---
        for k = 1:nFolds
            % train_audio = zscore(folds(k).train.audio, 0, 'all');
            % train_eeg   = zscore(folds(k).train.eeg,   0, 'all');
            train_audio = folds(k).train.audio;
            train_eeg   = folds(k).train.eeg;
            train_mod   = folds(k).train.modulation;

            % test_audio = zscore(folds(k).test.audio, 0, 'all');
            % test_eeg   = zscore(folds(k).test.eeg,   0, 'all');
            test_audio = folds(k).test.audio;
            test_eeg   = folds(k).test.eeg;
            test_mod   = folds(k).test.modulation;

            if SWHITEN
                train_eeg = whiten_PCA(train_eeg);
                test_eeg = whiten_PCA(test_eeg);
            end
            
            if MODE == "supcv"
                train_audio_att = train_audio(train_mod,:);
                train_eeg_att = train_eeg(train_mod,:);
                joint_cov_ae = cov([train_audio_att train_eeg_att]);
                cov_ae = joint_cov_ae(1:d_audio, d_audio+1:d_audio+d_eeg);
                cov_ee = lwcov(train_eeg_att);
                beta1_init = cov_ae/(cov_ee);
            else
                joint_cov_ae = cov([train_audio train_eeg]);
                cov_ae = joint_cov_ae(1:d_audio, d_audio+1:d_audio+d_eeg);
                cov_ee = lwcov(train_eeg);
                beta1_init = cov_ae/(cov_ee);
            end

            beta2_init = zeros(d_audio, d_eeg);
            transMat   = [0.9999 0.0001; 0.0001 0.9999];

            switch lower(METHOD)
                case "msm"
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
                                      test_audio, test_eeg, beta1_init, beta2_init, transMat);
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
                            test_audio, test_eeg, beta1_init, beta2_init, transMat);
                    end

                case "ls"
                    % ---- LS baseline: windowed correlation via ls_backward ----
                    % Enforce (by assumption) that T is multiple of window_samples.
                    Ttest = size(test_audio, 1);
                    if mod(Ttest, window_samples) ~= 0
                        error('For LS: test length (%d) must be a multiple of window_samples (%d).', ...
                              Ttest, window_samples);
                    end

                    tic;
                    ss       = ls_backward(test_audio, test_eeg, beta1_init, window_samples); 
                    EstMdl   = [];          % not applicable
                    logL     = NaN;         % not applicable
                    tCPU     = toc;

                otherwise
                    error('Unknown METHOD: %s (expected ''msm'' or ''ls'')', METHOD);
            end


            results(k).EstMdl     = EstMdl;
            results(k).ss         = ss;
            results(k).mod        = test_mod;
            results(k).logL       = logL;
            results(k).tCPU       = tCPU;
            results(k).beta1_init = beta1_init;
        end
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