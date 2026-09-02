clear; clc; close all

% ---- Paths ----
data_dir = 'Neetha';
% Find all subject data files
files = dir(fullfile(data_dir, 'dataSubject*.mat'));

METHOD = "msm"; % choose between "ls", "hmm", "msm"
OVERWRITE = false;  % set true to force recompute even if results exist
USE_TIMEOUTS = false;
FOLD_TIMEOUT_SEC = 480;      % per-subject time budget (requires Parallel Toolbox)

target_fs = 10;
l_eeg = 5;
offset_eeg = 4;
ar_order = 0;

% ---- LS/HMM-specific windowing (ignored by MSM) ----
WINDOW_SEC = 1;   % window length in seconds (edit as desired)
window_samples  = round(WINDOW_SEC * target_fs);  % samples per window

% Make results folder under *current* folder
out_dir = fullfile(pwd, sprintf('%s_selective_res', METHOD));
if METHOD ~= "msm"
    out_dir = fullfile(out_dir, sprintf('%ds', WINDOW_SEC));
else
    out_dir = fullfile(out_dir, sprintf('order%d', ar_order));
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

        % --- Preprocess entire data first ---
        [audio, eeg, ~, binary_modul, ~] = preprocessing( ...
            S.audioTrials, S.eegTrials, num2cell(S.attSpeaker), S.fs, ...
            'target_fs', target_fs, 'show_plots', false, ...
            'trials_to_exclude', []);

        % --- Split data into training and testing sets ---
        [folds, ~] = train_test_split(audio, eeg, binary_modul, target_fs, 'BlockMinutes', 6);
        nb_folds = numel(folds);
        for k = 1:nb_folds
            fprintf('--- Fold %d of %d ---\n', k, nb_folds);
            audio_train = folds(k).train.audio;
            eeg_train   = folds(k).train.eeg;
            binary_modul_train = folds(k).train.modulation;
            audio_test  = folds(k).test.audio;
            eeg_test    = folds(k).test.eeg;
            binary_modul_test  = folds(k).test.modulation;

            % Separate training data into attended vs unattended for decoder training
            % The id (1 or 2) of the attended speaker is stored in binary_modul_train
            T_train = size(audio_train,1);
            idx = sub2ind(size(audio_train), (1:T_train)', binary_modul_train);

            audio_att = audio_train(idx);
            idx = sub2ind(size(audio_train), (1:T_train)', 3 - binary_modul_train);
            audio_unatt = audio_train(idx);

            audio_att = hankelize(audio_att, 1, 0);
            audio_unatt = hankelize(audio_unatt, 1, 0);
            eeg_train  = hankelize(eeg_train, l_eeg, offset_eeg);
            audio_att = zscore_per_window(audio_att, 60*target_fs);
            audio_unatt = zscore_per_window(audio_unatt, 60*target_fs);
            eeg_train   = zscore_per_window(eeg_train,   60*target_fs);

            audio_test = hankelize(audio_test, 1, 0);
            eeg_test  = hankelize(eeg_test, l_eeg, offset_eeg);
            audio_test = zscore_per_window(audio_test, 60*target_fs);
            eeg_test   = zscore_per_window(eeg_test,   60*target_fs);

            d_audio = size(audio_test, 2)/2;
            d_eeg = size(eeg_test, 2);

            results(k) = struct( ...
                'EstMdl',     [], ...
                'ss',         [], ...
                'mod',        [], ...
                'logL',       NaN, ...
                'tCPU',       NaN, ...
                'beta_att',   [], ...
                'beta_unatt', [], ...
                'numIter',    NaN);

            subject_failed = false;
            fail_reason    = '';


            % --- Train initial decoder using forward model ---
            joint_cov_ae = cov([audio_att eeg_train]);
            cov_ae = joint_cov_ae(1:d_audio, d_audio+1:d_audio+d_eeg);
            cov_ee = lwcov(eeg_train);
            beta_att = cov_ae/(cov_ee);

            joint_cov_ue = cov([audio_unatt eeg_train]);
            cov_ue = joint_cov_ue(1:d_audio, d_audio+1:d_audio+d_eeg);
            beta_unatt = cov_ue/(cov_ee);
            % beta_unatt = zeros(size(beta_att));

            switch lower(METHOD)
                case "msm"
                    transMat   = [0.9999 0.0001; 0.0901 0.9999];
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
                        % fM = parfeval(p, @msm_selective, 4, ...
                        %                 audio_test, eeg_test, beta_att, beta_unatt, transMat, ar_order);
                        fM = parfeval(p, @msm_backward, 5, ...
                                        audio_test(:,1)-audio_test(:,2), eeg_test, beta_att, -beta_att, transMat, ar_order);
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
                        [EstMdl, ss, logL, tCPU, numIter] = fetchOutputs(fM);
                    else
                        % No programmatic timeout (no Parallel Toolbox)
                        % [EstMdl, ss, logL, tCPU] = msm_selective( ...
                        %     audio_test, eeg_test, beta_att, beta_unatt, transMat, ar_order);
                        [EstMdl, ss, logL, tCPU, numIter] = msm_backward( ...
                            audio_test(:,1)-audio_test(:,2), eeg_test, beta_att, -beta_att, transMat, ar_order);
                    end

                case "ls"
                    % TODO: change to sAAD case
                    % ---- LS baseline: windowed correlation via ls_backward ----
                    % Enforce (by assumption) that T is multiple of window_samples.
                    Ttest = size(audio_test, 1);
                    if mod(Ttest, window_samples) ~= 0
                        error('For LS: test length (%d) must be a multiple of window_samples (%d).', ...
                                Ttest, window_samples);
                    end
                    tic;
                    ss1       = ls_backward(audio_test(:,1), eeg_test, beta_att, window_samples);
                    ss2       = ls_backward(audio_test(:,2), eeg_test, beta_att, window_samples);
                    ss        = [ss1 ss2];
                    EstMdl   = [];          % not applicable
                    logL     = NaN;         % not applicable
                    tCPU     = toc;
                    numIter  = NaN;         % not applicable

                case "hmm"
                    % TODO: change to sAAD case
                    % ---- HMM: forward-backward algorithm via hmm_backward ----
                    tic;
                    p_switch = WINDOW_SEC / 1000; 
                    A  = [1-p_switch, p_switch; p_switch, 1-p_switch];
                    ss = hmm_selective(audio_test, eeg_test, beta_att, window_samples, A, false, false);
                    tCPU = toc;
                    EstMdl   = [];          % not applicable
                    logL     = NaN;         % not applicable
                    tCPU     = toc;
                    numIter  = NaN;         % not applicable

                otherwise
                    error('Unknown METHOD: %s (expected ''msm'', ''ls'', ''hmm'')', METHOD);
            end


            results(k).EstMdl     = EstMdl;
            results(k).ss         = ss;
            results(k).mod        = binary_modul_test;
            results(k).logL       = logL;
            results(k).tCPU       = tCPU;
            results(k).beta_att   = beta_att;
            results(k).beta_unatt = beta_unatt;
            results(k).numIter    = numIter;

            % If anything went wrong for this subject, skip saving
            if subject_failed
                fprintf('Not saving %s due to: %s\n', filename, fail_reason);
                clear results folds info audio_* eeg_* modulation_* beta* train_* test_*;
                continue
            end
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

%% Summary: mean number of EM iterations across subjects/folds
if strcmpi(METHOD, "msm")
    res_files = dir(fullfile(out_dir, 'resultsSubject*.mat'));
    all_iters = [];
    per_subj_mean = nan(numel(res_files), 1);
    for r = 1:numel(res_files)
        S = load(fullfile(res_files(r).folder, res_files(r).name), 'results');
        iters = [S.results.numIter];
        per_subj_mean(r) = mean(iters, 'omitnan');
        all_iters = [all_iters, iters]; %#ok<AGROW>
    end
    fprintf('\n=== EM iteration summary (METHOD = %s) ===\n', METHOD);
    fprintf('Subjects: %d, folds total: %d\n', numel(res_files), numel(all_iters));
    fprintf('Mean iterations (all folds): %.2f\n', mean(all_iters, 'omitnan'));
    fprintf('Median: %d, min: %d, max: %d\n', ...
        median(all_iters, 'omitnan'), min(all_iters), max(all_iters));
    for r = 1:numel(res_files)
        fprintf('  %s: mean = %.2f\n', res_files(r).name, per_subj_mean(r));
    end
end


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