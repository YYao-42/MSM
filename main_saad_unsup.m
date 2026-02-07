clear; clc; close all

% ---- Paths ----
data_dir = 'Neetha';
% Find all subject data files
files = dir(fullfile(data_dir, 'dataSubject*.mat'));

METHOD = "ls"; % choose between "ls", "hmm", "msm"
OVERWRITE = false;  % set true to force recompute even if results exist
USE_TIMEOUTS = true;
FOLD_TIMEOUT_SEC = 480;      % per-subject time budget (requires Parallel Toolbox)

target_fs = 10;
l_eeg = 5;
offset_eeg = 4;
ar_order = 0;

% ---- Unsupervised decoder training parameters ----
UNSUP_N_ITER = 5;           % number of iterations for unsupervised decoder training
UNSUP_WINDOW_SEC = 30;      % window length for unsupervised label prediction (seconds)
unsup_window_samples = round(UNSUP_WINDOW_SEC * target_fs);

% ---- LS/HMM-specific windowing (ignored by MSM) ----
WINDOW_SEC = 1;   % window length in seconds (edit as desired)
window_samples  = round(WINDOW_SEC * target_fs);  % samples per window

% Make results folder under *current* folder
out_dir = fullfile(pwd, sprintf('%s_selective_unsup_res', METHOD));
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
        [folds, ~] = train_test_split(audio, eeg, binary_modul, target_fs, 'BlockMinutes', 6, 'TrainBlocksToKeep', 2);
        nb_folds = numel(folds);
        for k = 1:nb_folds
            fprintf('--- Fold %d of %d ---\n', k, nb_folds);
            audio_train = folds(k).train.audio;
            eeg_train   = folds(k).train.eeg;
            binary_modul_train = folds(k).train.modulation;
            audio_test  = folds(k).test.audio;
            eeg_test    = folds(k).test.eeg;
            binary_modul_test  = folds(k).test.modulation;

            % ---- Unsupervised decoder training ----
            % Hankelize training data for decoder training
            audio_train_hank = hankelize(audio_train, 1, 0);
            eeg_train_hank = hankelize(eeg_train, l_eeg, offset_eeg);
            audio_train_hank = zscore_per_window(audio_train_hank, 60*target_fs);
            eeg_train_hank = zscore_per_window(eeg_train_hank, 60*target_fs);

            fprintf('Training decoder in unsupervised way (%d iterations, %ds windows)...\n', ...
                UNSUP_N_ITER, UNSUP_WINDOW_SEC);
            beta_att = get_decoder_unsup(audio_train_hank, eeg_train_hank, UNSUP_N_ITER, unsup_window_samples);

            % ---- Prepare test data ----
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
                'beta_att',   []);

            subject_failed = false;
            fail_reason    = '';

            switch lower(METHOD)
                case "msm"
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
                        [EstMdl, ss, logL, tCPU] = fetchOutputs(fM);
                    else
                        % No programmatic timeout (no Parallel Toolbox)
                        [EstMdl, ss, logL, tCPU] = msm_backward( ...
                            audio_test(:,1)-audio_test(:,2), eeg_test, beta_att, -beta_att, transMat, ar_order);
                    end

                case "ls"
                    % ---- LS baseline: windowed correlation via ls_backward ----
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

                case "hmm"
                    % ---- HMM: forward-backward algorithm via hmm_selective ----
                    tic;
                    p_switch = WINDOW_SEC / 1000;
                    A  = [1-p_switch, p_switch; p_switch, 1-p_switch];
                    ss = hmm_selective(audio_test, eeg_test, beta_att, window_samples, A, false, false);
                    tCPU = toc;
                    EstMdl   = [];          % not applicable
                    logL     = NaN;         % not applicable

                otherwise
                    error('Unknown METHOD: %s (expected ''msm'', ''ls'', ''hmm'')', METHOD);
            end


            results(k).EstMdl     = EstMdl;
            results(k).ss         = ss;
            results(k).mod        = binary_modul_test;
            results(k).logL       = logL;
            results(k).tCPU       = tCPU;
            results(k).beta_att   = beta_att;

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
