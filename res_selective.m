clear; clc;

%% Mode Selection
% Choose one of: 'supervised', 'unsupervised', 'loso'
mode = 'supervised';

%% Compute metrics summary table for MSM, HMM, and LS results (Selective Attention)
% ---- Dataset parameters ----
fs_target = 10;    % Downsampled to 10 Hz (Neetha dataset)

% ---- Settings ----
seg_seconds = 1;  % Window length for HMM/LS
ar_order = 0;      % AR order for MSM

% ---- Derived parameters ----
seg_samples = fs_target * seg_seconds;

% ---- Mode-dependent configuration ----
switch mode
    case 'supervised'
        dir_suffix = '';
        comparison_suffix = '';
        mode_label = 'Sup-US';
        summary_prefix = 'selective';
    case 'unsupervised'
        dir_suffix = '_unsup';
        comparison_suffix = '_unsup';
        mode_label = 'Unsup-US';
        summary_prefix = 'selective_unsup';
    case 'loso'
        dir_suffix = '_loso';
        comparison_suffix = '_loso';
        mode_label = 'Sup-UI';
        summary_prefix = 'selective_loso';
    otherwise
        error('Invalid mode: %s. Choose ''supervised'', ''unsupervised'', or ''loso''.', mode);
end

% ---- Where your results live (under current folder) ----
res_dir_msm = fullfile(pwd, sprintf('msm_selective%s_res', dir_suffix), sprintf('order%d', ar_order));
res_dir_ls  = fullfile(pwd, sprintf('ls_selective%s_res', dir_suffix), sprintf('%ds', seg_seconds));
res_dir_hmm = fullfile(pwd, sprintf('hmm_selective%s_res', dir_suffix), sprintf('%ds', seg_seconds));

% Comparison output directory
comparison_dir = fullfile(pwd, sprintf('comparison_selective%s_results', comparison_suffix), sprintf('%ds_order%d', seg_seconds, ar_order));
fig_dir = fullfile(comparison_dir, 'figs');
if ~exist(comparison_dir, 'dir'), mkdir(comparison_dir); end
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

fprintf('Running in %s mode\n', upper(mode));
fprintf('Results directories:\n  MSM: %s\n  HMM: %s\n  LS:  %s\n', res_dir_msm, res_dir_hmm, res_dir_ls);

% Method configurations
method_configs = [ ...
    struct('name', 'msm', 'res_dir', res_dir_msm, 'metrics', {{'Acc','BA','Sens','Spec','AUC','Fisher', 'SwitchTime'}}, 'needsClass', true, 'needsWin', false); ...
    struct('name', 'hmm', 'res_dir', res_dir_hmm, 'metrics', {{'Acc','BA','Sens','Spec','AUC','Fisher', 'SwitchTime'}}, 'needsClass', true, 'needsWin', true); ...
    struct('name', 'ls',  'res_dir', res_dir_ls,  'metrics', {{'Acc','BA','Sens','Spec','AUC','Fisher', 'SwitchTime'}}, 'needsClass', true, 'needsWin', true) ...
];

method_maps = struct();
all_subjects = int32.empty(0,1);

for cfgIdx = 1:numel(method_configs)
    cfg = method_configs(cfgIdx);
    if ~exist(cfg.res_dir, 'dir')
        warning('Directory not found for %s results: %s', upper(cfg.name), cfg.res_dir);
        method_maps.(cfg.name) = containers.Map('KeyType','int32','ValueType','char');
        continue
    end

    files = dir(fullfile(cfg.res_dir, 'resultsSubject*.mat'));
    subjMap = containers.Map('KeyType','int32','ValueType','char');
    for fIdx = 1:numel(files)
        fname = files(fIdx).name;
        tok = regexp(fname, 'Subject(\d+)', 'tokens', 'once');
        sid = int32(str2double(tok{1}));
        subjMap(sid) = fullfile(cfg.res_dir, fname);
        all_subjects(end+1,1) = sid;
    end
    method_maps.(cfg.name) = subjMap;
end

if isempty(all_subjects)
    error('No resultsSubject*.mat files found in any configured results directory.');
end

SubjID = unique(all_subjects);
SubjID = sort(SubjID);
nSubj = numel(SubjID);

% Build result table
resultTable = table(SubjID, 'VariableNames', {'SubjID'});
for cfgIdx = 1:numel(method_configs)
    cfg = method_configs(cfgIdx);
    for mIdx = 1:numel(cfg.metrics)
        metricName = cfg.metrics{mIdx};
        colName = sprintf('%s_%s', upper(cfg.name), metricName);
        resultTable.(colName) = nan(nSubj, 1);
    end
end

% Compute metrics for each subject
for sIdx = 1:nSubj
    subjKey = SubjID(sIdx);
    fprintf('Computing metrics for Subject %d (%d/%d)...\n', subjKey, sIdx, nSubj);

    for cfgIdx = 1:numel(method_configs)
        cfg = method_configs(cfgIdx);
        metricStruct = default_metrics_struct(cfg.needsClass);
        subjMap = method_maps.(cfg.name);
        if isKey(subjMap, subjKey)
            filepath = subjMap(subjKey);
            metricStruct = compute_method_metrics(filepath, seg_samples, cfg.needsClass, cfg.needsWin, mode);
        end

        for mIdx = 1:numel(cfg.metrics)
            metricName = cfg.metrics{mIdx};
            colName = sprintf('%s_%s', upper(cfg.name), metricName);
            resultTable.(colName)(sIdx) = metricStruct.(metricName);
        end
    end
end

resultTable = sortrows(resultTable, 'SubjID');

% Save summary table
summary_basename = sprintf('%s_analysis_summary_%ds', summary_prefix, seg_seconds);
writetable(resultTable, fullfile(comparison_dir, [summary_basename '.csv']));
save(fullfile(comparison_dir, [summary_basename '.mat']), 'resultTable');
fprintf('Saved combined summary table: %s (and .mat) in %s\n', summary_basename, comparison_dir);

% Display summary statistics
fprintf('\n=== Summary Statistics (%s) ===\n', upper(mode));
disp(resultTable);
fprintf('\nMean metrics across subjects:\n');
for cfgIdx = 1:numel(method_configs)
    cfg = method_configs(cfgIdx);
    fprintf('%s: ', upper(cfg.name));
    for mIdx = 1:numel(cfg.metrics)
        metricName = cfg.metrics{mIdx};
        colName = sprintf('%s_%s', upper(cfg.name), metricName);
        vals = resultTable.(colName);
        fprintf('%s=%.3f (%.3f), ', metricName, mean(vals,'omitnan'), std(vals,'omitnan'));
    end
    fprintf('\n');
end

%% Plot metric comparisons across methods
metric_list = { ...
    struct('name', 'AUC',    'needsClass', false); ...
    struct('name', 'Fisher', 'needsClass', false); ...
    struct('name', 'Acc',    'needsClass', true); ...
    struct('name', 'BA',     'needsClass', true); ...
    struct('name', 'Sens',   'needsClass', true); ...
    struct('name', 'Spec',   'needsClass', true); ...
    struct('name', 'SwitchTime', 'needsClass', true) ...
};

methods = {'msm','hmm','ls'};
method_labels = {'MSM','HMM','LS'};
colors = lines(numel(methods));

for k = 1:numel(metric_list)
    metric = metric_list{k};
    mname = metric.name;
    % For SwitchTime, only show MSM and HMM
    if strcmp(mname, 'SwitchTime')
        plot_methods = {'msm','hmm'};
        plot_labels = {'MSM','HMM'};
        plot_colors = colors(1:2,:);
    else
        plot_methods = methods;
        plot_labels = method_labels;
        plot_colors = colors;
    end

    % Collect data per method
    data = cell(1,numel(plot_methods));
    for mi = 1:numel(plot_methods)
        colName = sprintf('%s_%s', upper(plot_methods{mi}), mname);
        if ismember(colName, resultTable.Properties.VariableNames)
            data{mi} = resultTable.(colName);
        else
            data{mi} = nan(nSubj,1);
        end
    end

    % Wilcoxon signed-rank test (MSM vs HMM)
    [pval,~,stats] = signrank(data{1}, data{2}, 'tail', 'right');
    fprintf('Wilcoxon signed-rank test for %s: %s > %s, p = %.4f\n', ...
        mname, upper(plot_methods{1}), upper(plot_methods{2}), pval);

    % Build data for boxplot
    yfinite = [];
    gfinite = [];
    for i=1:numel(data)
        vals = data{i};
        vals = vals(isfinite(vals));
        yfinite = [yfinite; vals]; %#ok<AGROW>
        gfinite = [gfinite; i*ones(numel(vals),1)]; %#ok<AGROW>
    end

    fig = figure('Name', mname, 'NumberTitle', 'off', ...
             'Units', 'pixels', 'Position', [100, 100, 400, 400]);

    boxplot(yfinite, gfinite, 'Labels', plot_labels);
    hold on;
    % Overlay individual subject values with jitter
    for i=1:numel(data)
        vals = data{i};
        vals = vals(isfinite(vals));
        if isempty(vals), continue; end
        x = i + 0.08*randn(numel(vals),1);
        if strcmp(plot_methods{i}, 'ls')
            % LS shown as hollow markers with lower opacity (reference only)
            scatter(x, vals, 36, 'MarkerEdgeColor', plot_colors(i,:), ...
                'MarkerEdgeAlpha', 0.5, 'LineWidth', 1.2);
        else
            scatter(x, vals, 36, 'MarkerFaceColor', plot_colors(i,:), ...
                'MarkerEdgeColor', 'k', 'MarkerFaceAlpha', 0.7);
        end
    end

    % Add significance marker for MSM vs HMM comparison
    sig = (pval > 0.95) || (pval < 0.05);
    if sig
        yl = ylim;
        ystar = yl(2) + 0.05 * (yl(2) - yl(1));  % place marker above data
        plot([1 2], [ystar ystar], '-k', 'LineWidth', 1.5);
        text(1.5, ystar + 0.02*(yl(2)-yl(1)), '*', 'FontSize', 18, ...
            'HorizontalAlignment', 'center', 'FontWeight', 'bold');
        ylim([yl(1), ystar + 0.08*(yl(2)-yl(1))]);
    end

    hold off;
    title(sprintf('%s, p = %.4f', mode_label, pval));
    ylabel(mname);
    set(gca, 'FontSize', 12);

    saveas(fig, fullfile(fig_dir, sprintf('metric_%s.png', lower(mname))));
    try
        savefig(fig, fullfile(fig_dir, sprintf('metric_%s.fig', lower(mname))));
    catch
    end
    close(fig);
end

%% Plot the estimated states for all subjects (HMM, MSM, LS with ground truth)

% Containers to collect series for averaging
msm_cells = {};
hmm_cells = {};
ls_cells  = {};
gt_cells  = {};

for sIdx = 1:nSubj
    subjKey = SubjID(sIdx);
    fprintf('Plotting estimated states for Subject %d...\n', subjKey);

    ss_msm = [];
    ss_hmm = [];
    ss_ls = [];
    gt_ss = [];

    % Load MSM results
    msmMap = method_maps.msm;
    isLS = false;
    if isKey(msmMap, subjKey)
        S_msm = load(msmMap(subjKey));
        [ss_msm, gt_ss, ~] = extract_series(S_msm.results, isLS, mode);
        msm_cells{end+1,1} = ss_msm;
        gt_cells{end+1,1}  = gt_ss;
    end

    % Load HMM results
    hmmMap = method_maps.hmm;
    isLS = false;
    if isKey(hmmMap, subjKey)
        S_hmm = load(hmmMap(subjKey));
        [ss_raw_hmm, gt_hmm, ~] = extract_series(S_hmm.results, isLS, mode);
        ss_hmm = expand_state(ss_raw_hmm, seg_samples);
        hmm_cells{end+1,1} = ss_hmm;
        if isempty(gt_ss)
            gt_ss = gt_hmm;
            gt_cells{end+1,1} = gt_ss;
        end
    end

    % Load LS results
    lsMap = method_maps.ls;
    isLS = true;
    if isKey(lsMap, subjKey)
        S_ls = load(lsMap(subjKey));
        [ss_raw_ls, gt_ls, ~] = extract_series(S_ls.results, isLS, mode);
        ss_ls = expand_state(ss_raw_ls(:,1)-ss_raw_ls(:,2), seg_samples);
        ls_cells{end+1,1} = ss_ls;
        if isempty(gt_ss)
            gt_ss = gt_ls;
            gt_cells{end+1,1} = gt_ss;
        end
    end

    % Determine common length for plotting
    lengths = [length(ss_msm), length(ss_hmm), length(ss_ls), length(gt_ss)];
    lengths = lengths(lengths > 0);
    if isempty(lengths), continue; end
    Tplot = min(lengths);

    taxis = (1:Tplot).'/fs_target;
    taxis = taxis / 60; % convert to minutes

    % Plot
    fig = figure('Name', sprintf('Subject %d States (%s)', subjKey, mode_label), 'NumberTitle', 'off', 'Position', [100 100 1000 500]);
    
    % --- Primary Y-Axis (Left): Probabilities ---
    yyaxis left
    hold on;
    if ~isempty(gt_ss)
        plot(taxis, 1.95-gt_ss(1:Tplot), 'k', 'LineWidth', 2);
    end
    if ~isempty(ss_msm)
        plot(taxis, ss_msm(1:Tplot), 'b', 'LineWidth', 1.5);
    end
    if ~isempty(ss_hmm)
        plot(taxis, ss_hmm(1:Tplot), 'r', 'LineWidth', 1.5);
    end
    ylabel('Probability (P(Speaker 1))');
    ylim([-0.05, 0.95]); % Adjusted to accommodate the 1.9-gt_ss offset
    
    % --- Secondary Y-Axis (Right): Correlation (LS) ---
    yyaxis right
    if ~isempty(ss_ls)
        % Note: I removed the +0.5 offset since it has its own axis now
        plot(taxis, ss_ls(1:Tplot), 'g--', 'LineWidth', 1.5);
    end
    ylabel('LS Correlation');
    ylim([-5, 5]); % Optional: set fixed range for correlation
    
    hold off;

    % Build legend (Legend works across both axes automatically)
    leg_entries = {};
    if ~isempty(gt_ss),  leg_entries{end+1} = 'Ground Truth'; end
    if ~isempty(ss_msm), leg_entries{end+1} = 'MSM'; end
    if ~isempty(ss_hmm), leg_entries{end+1} = 'HMM'; end
    if ~isempty(ss_ls),  leg_entries{end+1} = 'LS (Correlation)'; end
    legend(leg_entries, 'Location', 'best');

    title(sprintf('Estimated States for Subject %d (%s)', subjKey, mode_label));
    xlabel('Time (minutes)');
    set(gca, 'FontSize', 12);


    saveas(fig, fullfile(fig_dir, sprintf('subject_%d_states.png', subjKey)));
    try
        savefig(fig, fullfile(fig_dir, sprintf('subject_%d_states.fig', subjKey)));
    catch
    end
    close(fig);
end

%% Average estimated states across subjects
msm_mat = cells_to_padded_matrix(msm_cells);
hmm_mat = cells_to_padded_matrix(hmm_cells);
ls_mat  = cells_to_padded_matrix(ls_cells);
gt_mat  = cells_to_padded_matrix(gt_cells);

if ~isempty(msm_mat) || ~isempty(hmm_mat) || ~isempty(ls_mat) || ~isempty(gt_mat)
    Tmax = max([size(msm_mat,1), size(hmm_mat,1), size(ls_mat,1), size(gt_mat,1)]);

    % Pad to same length
    if isempty(msm_mat), msm_mat = nan(Tmax,0); else, msm_mat(end+1:Tmax, :) = NaN; end
    if isempty(hmm_mat), hmm_mat = nan(Tmax,0); else, hmm_mat(end+1:Tmax, :) = NaN; end
    if isempty(ls_mat),  ls_mat  = nan(Tmax,0); else, ls_mat(end+1:Tmax, :)  = NaN; end
    if isempty(gt_mat),  gt_mat  = nan(Tmax,0); else, gt_mat(end+1:Tmax, :)  = NaN; end

    mean_msm = mean(msm_mat, 2, 'omitnan');
    sem_msm  = std(msm_mat, 0, 2, 'omitnan') ./ sqrt(sum(isfinite(msm_mat),2));
    mean_hmm = mean(hmm_mat, 2, 'omitnan');
    sem_hmm  = std(hmm_mat, 0, 2, 'omitnan') ./ sqrt(sum(isfinite(hmm_mat),2));
    mean_ls  = mean(ls_mat, 2, 'omitnan');
    sem_ls   = std(ls_mat, 0, 2, 'omitnan') ./ sqrt(sum(isfinite(ls_mat),2));
    mean_gt  = mean(gt_mat, 2, 'omitnan');
    sem_gt   = std(gt_mat, 0, 2, 'omitnan') ./ sqrt(sum(isfinite(gt_mat),2));

    % Plot mean +/- SEM over time
    figA = figure('Name', sprintf('Average estimated states (%s)', mode_label), 'NumberTitle', 'off', 'Position', [100 100 1000 500]);
    hold on;
    taxis = (1:Tmax).'/fs_target;
    taxis = taxis / 60; % convert to minutes

    % Plot ground truth mean
    if any(isfinite(mean_gt))
        plot(taxis, 1.9-mean_gt, '-k', 'LineWidth', 2);
    end
    % Plot MSM mean with shaded SEM
    if any(isfinite(mean_msm))
        plot_mean_sem(taxis, mean_msm, sem_msm, [0 0.4470 0.7410]);
    end
    % Plot HMM mean with shaded SEM
    if any(isfinite(mean_hmm))
        plot_mean_sem(taxis, mean_hmm, sem_hmm, [0.8500 0.3250 0.0980]);
    end
    % Plot LS mean with shaded SEM
    if any(isfinite(mean_ls))
        plot_mean_sem(taxis, mean_ls, sem_ls, [0.4660 0.6740 0.1880]);
    end

    hold off;

    % Build legend
    legendEntries = {};
    if any(isfinite(mean_gt)), legendEntries{end+1} = 'Ground truth'; end
    if any(isfinite(sem_msm)), legendEntries{end+1} = 'MSM SEM'; end
    if any(isfinite(mean_msm)), legendEntries{end+1} = 'MSM Mean'; end
    if any(isfinite(sem_hmm)), legendEntries{end+1} = 'HMM SEM'; end
    if any(isfinite(mean_hmm)), legendEntries{end+1} = 'HMM Mean'; end
    if any(isfinite(sem_ls)), legendEntries{end+1} = 'LS SEM'; end
    if any(isfinite(mean_ls)), legendEntries{end+1} = 'LS Mean'; end
    legend(legendEntries, 'Location', 'best');

    title(sprintf('Average estimated states across subjects (%s, %ds windows)', mode_label, seg_seconds));
    xlabel('Time (minutes)');
    ylabel('P(Speaker 1) - Mean');
%     ylim([-0.1, 1.1]);
    set(gca,'FontSize',12);

    saveas(figA, fullfile(fig_dir, 'avg_states.png'));
    try
        savefig(figA, fullfile(fig_dir, 'avg_states.fig'));
    catch
    end
end

fprintf('\nAll done. Results saved in: %s\n', comparison_dir);

%% === Helper Functions ===

function metrics = default_metrics_struct(needsClassMetrics)
    if needsClassMetrics
        metrics = struct('Acc', NaN, 'BA', NaN, 'Sens', NaN, 'Spec', NaN, ...
                     'AUC', NaN, 'Fisher', NaN, 'SwitchTime', NaN);
    else
        metrics = struct('AUC', NaN, 'Fisher', NaN);
    end
end

function metrics = compute_method_metrics(filepath, seg_samples, needsClassMetrics, needsWin, mode)
    % Check if method is LS from filepath
    isLS = contains(filepath, 'ls_selective', 'IgnoreCase', true);

    metrics = default_metrics_struct(needsClassMetrics);
    S = load(filepath);

    [ss_raw, mod_vec, ~] = extract_series(S.results, isLS, mode);
    if isLS
        % For LS, ss_raw is correlation values, convert to probabilities via softmax
        ss_raw = exp(ss_raw) ./ (sum(exp(ss_raw), 2));
        ss_raw = ss_raw(:, 1);
    end

    % Convert modulation from {1,2} to {0,1} for metrics (1 -> 1, 2 -> 0)
    mod_binary = double(mod_vec(:) == 1);

    ss_raw = double(ss_raw(:));
    if needsWin
        ss_raw = expand_state(ss_raw, seg_samples);
    end

    % Assert the length is the same
    assert(length(ss_raw) == length(mod_binary), 'Length mismatch between ss_raw and mod_binary');

    metrics.AUC    = auc_from_scores_perfcurve(ss_raw, mod_binary);
    metrics.Fisher = fisher_ratio(ss_raw, mod_binary);

    ss_binary = ss_raw > 0.5;

    if needsClassMetrics
        [metrics.Acc, metrics.BA, metrics.Sens, metrics.Spec] = ...
            metrics_simple(ss_binary, mod_binary);
        metrics.SwitchTime = compute_switch_times(mod_binary, ss_binary, 10, needsWin, seg_samples); % fs=10Hz
    end
end

function [ss_vec, mod_vec, nb_windows] = extract_series(resultsStruct, isLS, mode)
% Extract series from results - handles both CV folds and LOSO formats
    if strcmp(mode, 'loso')
        % LOSO: resultsStruct is a single struct with fields: ss, mod, etc.
        ss_field = resultsStruct.ss;
        mod_vec = double(resultsStruct.mod(:));

        if size(ss_field, 2) >= 2 && ~isLS
            % For MSM/HMM: ss has two columns [speaker1, speaker2]
            % Use column 1 as P(speaker 1)
            ss_vec = double(ss_field(:, 1));
        else
            ss_vec = ss_field;
        end

        nb_windows = numel(ss_vec);
    else
        % Supervised/Unsupervised: Extract concatenated series from cross-validation folds
        ss_cells = {};
        mod_cells = {};
        nb_windows = 0;

        for k = 1:numel(resultsStruct)
            entry = resultsStruct(k);

            % Extract state scores
            ss_field = entry.ss;

            if size(ss_field, 2) >= 2 && ~isLS
                % For MSM/HMM: ss has two columns [speaker1, speaker2]
                % Convert to P(speaker1) by comparing or taking column 1
                ss_k = double(ss_field(:, 1));  % Use column 1 as P(speaker 1)
            else
                ss_k = ss_field;
            end

            % Extract modulation (ground truth)
            mod_k = double(entry.mod(:));

            ss_cells{end+1} = ss_k;
            mod_cells{end+1} = mod_k;
            nb_windows = nb_windows + numel(ss_k);
        end

        ss_vec = vertcat(ss_cells{:});
        mod_vec = vertcat(mod_cells{:});
    end
end

function state_refined = refine_state_selective(state, seg_samples)
% Convert sample-level ground truth to window-level
% For selective attention: state is {1,2}, convert to probability of speaker 1
    state = double(state(:));
    T = length(state);
    nWindows = ceil(T / seg_samples);
    state_refined = zeros(nWindows, 1);

    for w = 1:nWindows
        idx_start = (w-1)*seg_samples + 1;
        idx_end = min(w*seg_samples, T);
        window_state = state(idx_start:idx_end);
        % Probability of speaker 1 (state == 1)
        state_refined(w) = mean(window_state == 1);
    end
end

function state_expanded = expand_state(state, seg_samples)
    state_expanded = repelem(state(:), seg_samples);
end

function [acc, ba, sens, spec] = metrics_simple(ss, mod)
    ss = ss(:); mod = mod(:);
    tp = sum(ss==1 & mod==1);
    tn = sum(ss==0 & mod==0);
    fp = sum(ss==1 & mod==0);
    fn = sum(ss==0 & mod==1);

    acc  = (tp + tn) / (tp+tn+fp+fn);
    sens = tp / (tp+fn); if ~isfinite(sens), sens = NaN; end
    spec = tn / (tn+fp); if ~isfinite(spec), spec = NaN; end
    ba   = mean([sens, spec], 'omitnan');
end

function plot_mean_sem(x, m, s, col)
    m  = m(:); s = s(:); x = x(:);
    keep = isfinite(m) & isfinite(s);
    x = x(keep); m = m(keep); s = s(keep);
    if isempty(x), return; end
    fill([x; flipud(x)], [m-s; flipud(m+s)], col, ...
         'FaceAlpha', 0.15, 'EdgeColor', 'none'); hold on;
    plot(x, m, '-', 'LineWidth', 1.8, 'Color', col);
end

function a = auc_from_scores_perfcurve(scores, labels, posclass, higherIsPositive, weights)
% AUC via perfcurve (ROC AUC)
    if nargin < 3 || isempty(posclass),        posclass = 1; end
    if nargin < 4 || isempty(higherIsPositive), higherIsPositive = true; end
    if nargin < 5,                               weights = []; end

    scores = scores(:);
    labels = labels(:);

    keep = isfinite(scores) & isfinite(double(labels));
    if ~isempty(weights)
        weights = weights(:);
        keep = keep & isfinite(weights);
        weights = weights(keep);
    end
    scores = scores(keep);
    labels = labels(keep);

    if isempty(scores) || numel(unique(labels)) < 2
        a = NaN; return;
    end

    if ~higherIsPositive
        scores = -scores;
    end

    if isempty(weights)
        [~, ~, ~, a] = perfcurve(labels, scores, posclass);
    else
        [~, ~, ~, a] = perfcurve(labels, scores, posclass, 'Weights', weights);
    end
end

function J = fisher_ratio(scores, labels)
    scores = scores(:); labels = labels(:);
    keep = isfinite(scores) & isfinite(labels);
    scores = scores(keep); labels = labels(keep);
    if isempty(scores) || numel(unique(labels)) < 2
        J = NaN; return;
    end
    x1 = scores(labels==1);
    x0 = scores(labels==0);
    if isempty(x1) || isempty(x0)
        J = NaN; return;
    end
    m1 = mean(x1,'omitnan');  m0 = mean(x0,'omitnan');
    v1 = var(x1, 0, 'omitnan'); v0 = var(x0, 0, 'omitnan');
    denom = v1 + v0;
    if ~isfinite(denom) || denom==0
        J = NaN;
    else
        J = (m1 - m0)^2 / denom;
    end
end

function M = cells_to_padded_matrix(cells)
    if isempty(cells)
        M = [];
        return;
    end
    lens = cellfun(@numel, cells);
    L = max(lens);
    n = numel(cells);
    M = nan(L, n);
    for ii = 1:n
        v = cells{ii}(:);
        M(1:numel(v), ii) = v;
    end
end

function [edgeIdx, edgeType, risingIdx, fallingIdx] = detectLogicEdges(x)
% detectLogicEdges Detect rising and falling edges in a logical vector
%   Input:
%       x - logical vector (true/false)
%   Output:
%       edgeIdx     - indices where x changes value
%       risingEdges  - indices where x changes from false to true
%       fallingEdges - indices where x changes from true to false

    % Compute difference
    dx = diff(x);
    % Find all edges
    edgeIdx  = find(dx ~= 0) + 1;
    edgeType = dx(dx ~= 0);   % +1 rising, -1 falling
    risingIdx = edgeIdx(edgeType == 1);
    fallingIdx = edgeIdx(edgeType == -1);
end

function avg_switch_time = compute_switch_times(state_gt, state_dt, fs, needswin, seg_samples)
% compute_switch_times Compute switch times between ground truth and detected states
    % Detect edges
    [edge_gt, type_gt, rising_gt, falling_gt] = detectLogicEdges(state_gt);
    [edge_dt, type_dt, rising_dt, falling_dt] = detectLogicEdges(state_dt);

    % for each ground truth edge, find closest detected edge (same type)
    switchTimes = [];
    for i = 1:length(edge_gt)
        gt_edge = edge_gt(i);
        if i < length(edge_gt)
            max_switch_time = (edge_gt(i+1) - gt_edge)/fs;
        else
            max_switch_time = length(state_gt)/fs - gt_edge/fs;
        end
        gt_type = type_gt(i);
        if gt_type == 1
            % rising edge
            candidate_edges = rising_dt;
        else
            % falling edge
            candidate_edges = falling_dt;
        end
        if isempty(candidate_edges)
            continue;
        end
        % Find closest detected edge
        [~, idx] = min(abs(candidate_edges - gt_edge));
        dt_edge = candidate_edges(idx);
        switch_time = abs(dt_edge - gt_edge)/fs;
        if needswin
            switch_time = switch_time + seg_samples/fs;
        end
        % if switch_time < max_switch_time
        %     switchTimes(end+1) = switch_time; %#ok<AGROW>
        % end
        switchTimes(end+1) = min(switch_time, max_switch_time);
    end
    avg_switch_time = mean(switchTimes);
end
