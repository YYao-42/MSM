clear; clc; close all

% ---- Paths ----
data_dir = 'Neetha';
% Find all subject data files
files = dir(fullfile(data_dir, 'dataSubject*.mat'));
n_subjects = numel(files);

METHOD = "ls"; % choose between "ls", "hmm", "msm"
OVERWRITE = true;  % set true to force recompute even if results exist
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
out_dir = fullfile(pwd, sprintf('%s_selective_loso_res', METHOD));
if METHOD ~= "msm"
    out_dir = fullfile(out_dir, sprintf('%ds', WINDOW_SEC));
else
    out_dir = fullfile(out_dir, sprintf('order%d', ar_order));
end
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

% ---- Preprocess all subjects first ----
fprintf('Preprocessing all subjects...\n');
all_data = struct('audio', {}, 'eeg', {}, 'modulation', {}, 'filename', {});

for f = 1:n_subjects
    filename = files(f).name;
    filepath = fullfile(data_dir, filename);
    fprintf('  Loading %s (%d of %d)...\n', filename, f, n_subjects);

    S = load(filepath);
    [audio, eeg, ~, binary_modul, ~] = preprocessing( ...
        S.audioTrials, S.eegTrials, num2cell(S.attSpeaker), S.fs, ...
        'target_fs', target_fs, 'show_plots', false, ...
        'trials_to_exclude', []);

    all_data(f).audio = audio;
    all_data(f).eeg = eeg;
    all_data(f).modulation = binary_modul;
    all_data(f).filename = filename;
end
fprintf('Preprocessing complete.\n\n');

% ---- Leave-One-Subject-Out Cross-Validation ----
for test_subj = 1:n_subjects
    filename = all_data(test_subj).filename;
    subjTag  = regexprep(filename, '^data', 'results');
    savepath = fullfile(out_dir, subjTag);

    % Skip if already analyzed and not overwriting
    if exist(savepath, 'file') && ~OVERWRITE
        fprintf('Skipping %s — results already exist: %s\n', filename, savepath);
        continue
    elseif exist(savepath, 'file') && OVERWRITE
        fprintf('Overwriting existing results for %s -> %s\n', filename, savepath);
    end
    fprintf('\n=== Testing on %s (%d of %d) ===\n', filename, test_subj, n_subjects);

    try
        % ---- Gather training data from all OTHER subjects ----
        train_subjects = setdiff(1:n_subjects, test_subj);

        audio_att_all = [];
        audio_unatt_all = [];
        eeg_train_all = [];

        for train_subj = train_subjects
            audio_train = all_data(train_subj).audio;
            eeg_train = all_data(train_subj).eeg;
            binary_modul_train = all_data(train_subj).modulation;

            % Separate training data into attended vs unattended
            T_train = size(audio_train, 1);
            idx = sub2ind(size(audio_train), (1:T_train)', binary_modul_train);
            audio_att = audio_train(idx);
            idx = sub2ind(size(audio_train), (1:T_train)', 3 - binary_modul_train);
            audio_unatt = audio_train(idx);

            % Hankelize
            audio_att = hankelize(audio_att, 1, 0);
            audio_unatt = hankelize(audio_unatt, 1, 0);
            eeg_train = hankelize(eeg_train, l_eeg, offset_eeg);

            % Z-score per window
            audio_att = zscore_per_window(audio_att, 60*target_fs);
            audio_unatt = zscore_per_window(audio_unatt, 60*target_fs);
            eeg_train = zscore_per_window(eeg_train, 60*target_fs);

            % Accumulate
            audio_att_all = [audio_att_all; audio_att];
            audio_unatt_all = [audio_unatt_all; audio_unatt];
            eeg_train_all = [eeg_train_all; eeg_train];
        end

        d_audio = size(audio_att_all, 2);
        d_eeg = size(eeg_train_all, 2);

        % ---- Train cross-subject decoder ----
        fprintf('Training cross-subject decoder using %d subjects...\n', numel(train_subjects));
        joint_cov_ae = cov([audio_att_all eeg_train_all]);
        cov_ae = joint_cov_ae(1:d_audio, d_audio+1:d_audio+d_eeg);
        cov_ee = lwcov(eeg_train_all);
        beta_att = cov_ae / cov_ee;

        joint_cov_ue = cov([audio_unatt_all eeg_train_all]);
        cov_ue = joint_cov_ue(1:d_audio, d_audio+1:d_audio+d_eeg);
        beta_unatt = cov_ue / cov_ee;

        % ---- Prepare test data ----
        audio_test = all_data(test_subj).audio;
        eeg_test = all_data(test_subj).eeg;
        binary_modul_test = all_data(test_subj).modulation;

        audio_test = hankelize(audio_test, 1, 0);
        eeg_test = hankelize(eeg_test, l_eeg, offset_eeg);
        audio_test = zscore_per_window(audio_test, 60*target_fs);
        eeg_test = zscore_per_window(eeg_test, 60*target_fs);

        results = struct( ...
            'EstMdl',     [], ...
            'ss',         [], ...
            'mod',        binary_modul_test, ...
            'logL',       NaN, ...
            'tCPU',       NaN, ...
            'beta_att',   beta_att, ...
            'beta_unatt', beta_unatt, ...
            'train_subjects', train_subjects);

        subject_failed = false;
        fail_reason = '';

        switch lower(METHOD)
            case "msm"
                % MSM: use cross-subject decoder as initialization
                transMat = [0.9999 0.0001; 0.0001 0.9999];
                if USE_TIMEOUTS
                    p = gcp('nocreate');
                    if ~isempty(p) && isa(p, 'parallel.ThreadPool')
                        delete(p);
                        p = [];
                    end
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
                        fail_reason = sprintf('timeout after %ds', FOLD_TIMEOUT_SEC);
                        warning('Subject %s: %s — skipping.', filename, fail_reason);
                        if OVERWRITE && isfile(savepath)
                            delete(savepath);
                        end
                    else
                        [EstMdl, ss, logL, tCPU] = fetchOutputs(fM);
                    end
                else
                    [EstMdl, ss, logL, tCPU] = msm_backward( ...
                        audio_test(:,1)-audio_test(:,2), eeg_test, beta_att, -beta_att, transMat, ar_order);
                end

            case "ls"
                % LS: directly apply cross-subject decoder
                Ttest = size(audio_test, 1);
                if mod(Ttest, window_samples) ~= 0
                    error('For LS: test length (%d) must be a multiple of window_samples (%d).', ...
                        Ttest, window_samples);
                end
                tic;
                ss1 = ls_backward(audio_test(:,1), eeg_test, beta_att, window_samples);
                ss2 = ls_backward(audio_test(:,2), eeg_test, beta_att, window_samples);
                ss = [ss1 ss2];
                EstMdl = [];
                logL = NaN;
                tCPU = toc;

            case "hmm"
                % HMM: directly apply cross-subject decoder with HMM postprocessing
                tic;
                p_switch = WINDOW_SEC / 1000;
                A = [1-p_switch, p_switch; p_switch, 1-p_switch];
                ss = hmm_selective(audio_test, eeg_test, beta_att, window_samples, A, false, false);
                tCPU = toc;
                EstMdl = [];
                logL = NaN;

            otherwise
                error('Unknown METHOD: %s (expected ''msm'', ''ls'', ''hmm'')', METHOD);
        end

        if ~subject_failed
            results.EstMdl = EstMdl;
            results.ss = ss;
            results.logL = logL;
            results.tCPU = tCPU;

            % Save results
            save(savepath, 'results');
            fprintf('Saved: %s\n', savepath);
        else
            fprintf('Not saving %s due to: %s\n', filename, fail_reason);
        end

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
