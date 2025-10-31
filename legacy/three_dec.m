clear; clc; close all

run_mode = "analyze"; % "generate" or "analyze"
% ---- Paths ----
data_dir = 'C:\Users\yyao\Documents\Experiments\data\Davina_study1';
files = dir(fullfile(data_dir, 'dataSubject*.mat'));

MODE = "supcv";
WINDOW_SEC = 30;  % must match window length used in main.m

% Make results folder(s) under *current* folder
ls_out_dir  = fullfile(pwd, sprintf('%s_bw_res_%s', "ls",  MODE), sprintf('%ds', WINDOW_SEC));
msm_out_dir = fullfile(pwd, sprintf('%s_bw_res_%s', "msm", MODE));
ss_out_dir  = fullfile(pwd, sprintf('%s_bw_res_%s', "ss",  MODE), sprintf('%ds', WINDOW_SEC));

if ~exist(ss_out_dir, 'dir'),  mkdir(ss_out_dir);  end

% ---- Settings ----
target_fs    = 8;
l_audio      = 1;
offset_audio = 0;
l_eeg        = 4;
offset_eeg   = 3;
nFolds       = 3;
window_samples  = round(WINDOW_SEC * target_fs);  % samples per window


%% ---- Part 1: Generate per-subject results ----
if run_mode == "generate"
    for f = 1:numel(files)
        filename = files(f).name;
        filepath = fullfile(data_dir, filename);
        % Build expected results filename for this subject
        subjTag  = regexprep(filename, '^data', 'results');  
        ls_savepath = fullfile(ls_out_dir, subjTag);
        msm_savepath = fullfile(msm_out_dir, subjTag);
        ss_savepath  = fullfile(ss_out_dir,  subjTag);
        ls_res = load(ls_savepath);
        msm_res = load(msm_savepath);
    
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
    
        % --- Split into folds ---
        [folds, info] = train_test_split(audio_hankel, eeg_hankel, ...
                                         binary_modul, target_fs, ...
                                         'BlockMinutes', 5);
        % --- Take zscore audio and eeg ---
        audio_hankel = zscore(audio_hankel, 0, 'all');
        eeg_hankel   = zscore(eeg_hankel,   0, 'all');

        % Prepare results struct array
        results(1:nFolds) = struct('ss', [], 'ss_beta1', [], 'ss_beta0', [], 'ss_all', [], 'ss_all_beta1', [], 'ss_all_beta0', [], 'mod', [], 'mod_all', [], 'est_mod', []);
    
        for k = 1:nFolds
            test_audio = zscore(folds(k).test.audio, 0, 'all');
            test_eeg   = zscore(folds(k).test.eeg,   0, 'all');
            test_mod   = folds(k).test.modulation;
            est_mod = msm_res.results(k).ss(:,1);
            est_mod = refine_state(est_mod, window_samples);
            test_mod = refine_state(test_mod, window_samples);
            mod_all = refine_state(binary_modul, window_samples);

            ls_beta = ls_res.results(k).beta1_init;
            msms_beta1 = msm_res.results(k).EstMdl.Submodels(1, 1).Beta;
            msms_beta0 = msm_res.results(k).EstMdl.Submodels(2, 1).Beta;

            ss = ls_backward(test_audio, test_eeg, ls_beta, window_samples); 
            ss_beta1 = ls_backward(test_audio, test_eeg, msms_beta1, window_samples);
            ss_beta0 = ls_backward(test_audio, test_eeg, msms_beta0, window_samples);

            % --- Also compute ss_all (using all data, no just test data) ---
            ss_all = ls_backward(audio_hankel, eeg_hankel, ls_beta, window_samples);
            ss_all_beta1 = ls_backward(audio_hankel, eeg_hankel, msms_beta1, window_samples);
            ss_all_beta0 = ls_backward(audio_hankel, eeg_hankel, msms_beta0, window_samples);
    
            % Store (each is a vector)
            results(k).ss        = ss(:);
            results(k).ss_beta1  = ss_beta1(:);
            results(k).ss_beta0  = ss_beta0(:);
            results(k).ss_all        = ss_all(:);
            results(k).ss_all_beta1  = ss_all_beta1(:);
            results(k).ss_all_beta0  = ss_all_beta0(:);
            results(k).mod = test_mod(:);
            results(k).mod_all = mod_all(:);
            results(k).est_mod = est_mod(:);
        end
        % --- Save all three vectors together per fold for this subject ---
        % results is an array of structs with fields: ss, ss_beta1, ss_beta0 (each a vector)
        save(ss_savepath, 'results', 'info');
        fprintf('Saved ss results to: %s\n', ss_savepath);
    end
end

%% ---- Part 2: Load results and compute group averages ----
if run_mode == "analyze"
    ss_files = dir(fullfile(ss_out_dir, 'resultsSubject*.mat'));
    if isempty(ss_files)
        error('No per-subject ss results found in %s. Run with run_mode="generate" first.', ss_out_dir);
    end

    % --- First subject to get T (length after fold-concat) and preallocate
    L0 = load(fullfile(ss_out_dir, ss_files(1).name), 'results');
    R0 = L0.results;
    ss_cat0      = vertcat(R0.ss);
    T            = numel(ss_cat0);
    nSubj        = numel(ss_files);

    ss_mat       = zeros(T, nSubj);
    ss_b1_mat    = zeros(T, nSubj);
    ss_b0_mat    = zeros(T, nSubj);
    mod_mat      = zeros(T, nSubj);
    est_mod_mat  = zeros(T, nSubj);

    ss_all_cells    = cell(1, nFolds);
    ss_all_b1_cells = cell(1, nFolds);
    ss_all_b0_cells = cell(1, nFolds);
    mod_all_cells   = cell(1, nFolds);

    % --- Time axis (one point per window)
    t = (0:T-1).' * WINDOW_SEC / 60;

    % --- Fill matrices: each column = one subject
    for i = 1:nSubj
        L = load(fullfile(ss_out_dir, ss_files(i).name), 'results');
        R = L.results;

        subj_ss      = vertcat(R.ss);
        subj_ss_b1   = vertcat(R.ss_beta1);
        subj_ss_b0   = vertcat(R.ss_beta0);
        subj_mod     = vertcat(R.mod);
        subj_est_mod = vertcat(R.est_mod);

        ss_mat(:,i)      = subj_ss;
        ss_b1_mat(:,i)   = subj_ss_b1;
        ss_b0_mat(:,i)   = subj_ss_b0;
        mod_mat(:,i)     = subj_mod;
        est_mod_mat(:,i) = subj_est_mod;

        % --- Plot & save per-subject figure
        subj_tag   = erase(ss_files(i).name, '.mat');
        subj_save  = fullfile(ss_out_dir, sprintf('%s.png', subj_tag));
        plot_corr_mod(t, subj_ss, subj_ss_b1, subj_ss_b0, ...
            subj_mod, subj_est_mod, window_samples, target_fs, subj_save);
        close(gcf);

        % --- Plot ss_all variants per fold without concatenation
        subj_ss_all      = arrayfun(@(x) x.ss_all(:), R, 'UniformOutput', false);
        subj_ss_all_b1   = arrayfun(@(x) x.ss_all_beta1(:), R, 'UniformOutput', false);
        subj_ss_all_b0   = arrayfun(@(x) x.ss_all_beta0(:), R, 'UniformOutput', false);
        subj_mod_all     = arrayfun(@(x) x.mod_all(:), R, 'UniformOutput', false);
        subj_all_save    = fullfile(ss_out_dir, sprintf('%s_all.png', subj_tag));
        plot_ss_all_folds(subj_ss_all, subj_ss_all_b1, subj_ss_all_b0, subj_mod_all, ...
            window_samples, target_fs, subj_all_save);
        close(gcf);
        for kFold = 1:nFolds
            ss_all_cells{kFold}(:,    i) = subj_ss_all{kFold};
            ss_all_b1_cells{kFold}(:, i) = subj_ss_all_b1{kFold};
            ss_all_b0_cells{kFold}(:, i) = subj_ss_all_b0{kFold};
            mod_all_cells{kFold}(:,   i) = subj_mod_all{kFold};
        end
    end

    % --- Simple averages across subjects
    ss_avg       = mean(ss_mat,      2);
    ss_beta1_avg = mean(ss_b1_mat,   2);
    ss_beta0_avg = mean(ss_b0_mat,   2);
    mod_avg      = mean(mod_mat,     2);
    est_mod_avg  = mean(est_mod_mat, 2);

    % --- Fold-wise averages for ss_all variants
    ss_all_avg_cells    = cell(1, nFolds);
    ss_all_b1_avg_cells = cell(1, nFolds);
    ss_all_b0_avg_cells = cell(1, nFolds);
    mod_all_avg_cells   = cell(1, nFolds);

    for kFold = 1:nFolds
        ss_all_avg_cells{kFold}    = mean(ss_all_cells{kFold},    2, 'omitnan');
        ss_all_b1_avg_cells{kFold} = mean(ss_all_b1_cells{kFold}, 2, 'omitnan');
        ss_all_b0_avg_cells{kFold} = mean(ss_all_b0_cells{kFold}, 2, 'omitnan');
        mod_all_avg_cells{kFold}   = mean(mod_all_cells{kFold},   2, 'omitnan');
    end

    % --- Save & plot group average ---
    group_avg = struct('t', t, 'ss', ss_avg, 'ss_beta1', ss_beta1_avg, ...
                       'ss_beta0', ss_beta0_avg, 'mod', mod_avg, ...
                       'est_mod', est_mod_avg);
    group_avg.ss_all        = ss_all_avg_cells;
    group_avg.ss_all_beta1  = ss_all_b1_avg_cells;
    group_avg.ss_all_beta0  = ss_all_b0_avg_cells;
    group_avg.mod_all       = mod_all_avg_cells;
    save(fullfile(ss_out_dir, 'group_average.mat'), 'group_avg');

    save_path = fullfile(ss_out_dir, 'group_average.png');
    plot_corr_mod(t, ss_avg, ss_beta1_avg, ss_beta0_avg, ...
        mod_avg, est_mod_avg, window_samples, target_fs, save_path);

    if any(cellfun(@(c) ~isempty(c), ss_all_avg_cells))
        group_all_save = fullfile(ss_out_dir, 'group_average_all.png');
        plot_ss_all_folds(ss_all_avg_cells, ss_all_b1_avg_cells, ss_all_b0_avg_cells, ...
            mod_all_avg_cells, window_samples, target_fs, group_all_save);
        close(gcf);
    end
end


%% helpers
function plot_corr_mod(t, ss_avg, ss_beta1_avg, ss_beta0_avg, ...
    mod_avg, est_mod_avg, window_samples, target_fs, save_path)

    figure('Color','w');

    % Define colors (RGB)
    c_ss  = [0.0 0.45 0.74];
    c_b1  = [0.0 0.39 0.0];
    c_b0  = [0.85 0.33 0.1];
    c_mod = [0.0 0.0 0.0];
    c_est = [0.5 0.0 0.5];

    % ---- right axis: ss-related variables ----
    yyaxis right
    p1 = plot(t, ss_avg,       'Color', c_ss,  'LineWidth', 1.5, 'LineStyle', '-'); hold on
    p2 = plot(t, ss_beta1_avg, 'Color', c_b1,  'LineWidth', 1.5, 'LineStyle', '-');
    p3 = plot(t, ss_beta0_avg, 'Color', c_b0,  'LineWidth', 1.5, 'LineStyle', '-');
    ylabel('Correlation')
    set(gca, 'YColor', c_ss)

    % ---- left axis: modulations ----
    yyaxis left
    p4 = plot(t, mod_avg,     'Color', c_mod, 'LineWidth', 1.8, 'LineStyle', '--');
    p5 = plot(t, est_mod_avg, 'Color', c_est, 'LineWidth', 1.8, 'LineStyle', '--');
    ylabel('State (Probability)')
    set(gca, 'YColor', c_mod)

    % ---- Formatting ----
    grid on
    xlabel(sprintf('Time (min), window = %.1f s', window_samples/target_fs));
    legend([p1 p2 p3 p4 p5], ...
        {'corr_betaInit','corr_beta1','corr_beta0','state','est_state'}, ...
        'Location','southoutside','Orientation','horizontal');
    hold off
    % save the figure when a full path is provided
    if nargin >= 9 && ~isempty(save_path)
        saveas(gcf, save_path);
    end
end

function plot_ss_all_folds(ss_all_cells, ss_all_b1_cells, ss_all_b0_cells, mod_all, ...
    window_samples, target_fs, save_path)

    nFolds = numel(ss_all_cells);
    if nFolds == 0
        return;
    end

    figure('Color','w');

    c_ss = [0.0 0.45 0.74];
    c_b1 = [0.0 0.39 0.0];
    c_b0 = [0.85 0.33 0.1];
    shade_color = [0.85 0.85 0.85];

    window_sec = window_samples / target_fs;

    for k = 1:nFolds
        ax = subplot(nFolds, 1, k);
        hold(ax, 'on');

        fold_ss   = ss_all_cells{k};
        fold_b1   = ss_all_b1_cells{k};
        fold_b0   = ss_all_b0_cells{k};
        fold_mod  = mod_all{k}(:);
        fold_len  = numel(fold_ss);
        t_fold    = (0:fold_len-1).' * window_sec / 60;
        start_min = ((k - 1) / nFolds) * t_fold(end);
        end_min   = (k / nFolds) * t_fold(end);

        yyaxis(ax, 'left');
        p_ss = plot(ax, t_fold, fold_ss, 'Color', c_ss, 'LineWidth', 1.2);
        p_b1 = plot(ax, t_fold, fold_b1, 'Color', c_b1, 'LineWidth', 1.2);
        p_b0 = plot(ax, t_fold, fold_b0, 'Color', c_b0, 'LineWidth', 1.2);

        yl_left = ylim(ax);
        shade = patch(ax, [start_min start_min end_min end_min], ...
            [yl_left(1) yl_left(2) yl_left(2) yl_left(1)], shade_color, ...
            'FaceAlpha', 0.6, 'EdgeColor', 'none', 'HandleVisibility', 'off');
        uistack(shade, 'bottom');
        ylim(ax, yl_left);

        yyaxis(ax, 'right');
        p_mod = plot(ax, t_fold, fold_mod, 'Color', [0.0 0.0 0.0], ...
            'LineWidth', 1.5, 'LineStyle', '--');

        xlim(ax, [0, t_fold(end)]);
        grid(ax, 'on');
        yyaxis(ax, 'left');
        ylabel(ax, 'Correlation');
        yyaxis(ax, 'right');
        ylabel(ax, 'State');
        title(ax, sprintf('Fold %d', k));

        if k == 1
            legend(ax, [p_ss, p_b1, p_b0, p_mod], ...
                {'ss', 'ss\_beta1', 'ss\_beta0', 'state'}, ...
                'Location', 'northoutside', 'Orientation', 'horizontal');
        end
        if k == nFolds
            xlabel(ax, 'Time (min)');
        end
        hold(ax, 'off');
    end

    if nargin >= 7 && ~isempty(save_path)
        saveas(gcf, save_path);
    end
end

function [ss_refined] = refine_state(ss, seg_samples)
    ss_seg = buffer(ss, seg_samples);
    ss_refined = mean(ss_seg, 1) > 0.5;
    ss_refined = ss_refined.';
end

