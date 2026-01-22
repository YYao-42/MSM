clear; clc;

%% Compute metrics summary table for MSM, HMM, and LS results
% ---- Dataset parameters ----
fs_target = 8;     % Downsampled to 8 Hz
total_min = 75;
total_samples = total_min * 60 * fs_target;

% ---- Settings ----
seg_seconds = 30;
ar_order = 0;
SHIFT = true; % must match the shifting used in main_unsup.m
BALANCED = true; % whether reporting results on a balanced subset

% ---- Derived parameters ----
seg_samples = fs_target * seg_seconds;

% ---- Where your results live (under current folder) ----
if SHIFT
    res_dir_suffix = '_bw_shifted_res';
    res_dir_msm = fullfile(pwd, ['msm' res_dir_suffix], sprintf('%ds_order%d', seg_seconds, ar_order));
else
    res_dir_suffix = '_bw_res';
    res_dir_msm = fullfile(pwd, ['msm' res_dir_suffix], sprintf('%ds_order%d', 30, ar_order));
end
res_dir_ls  = fullfile(pwd, ['ls' res_dir_suffix], sprintf('%ds', seg_seconds));      % LS results directory
res_dir_hmm = fullfile(pwd, ['hmm' res_dir_suffix], sprintf('%ds', seg_seconds));    % HMM results directory

% Comparison output directory (single place for all methods)
if SHIFT
    comparison_dir = fullfile(pwd, 'comparison_shifted_results', sprintf('%ds_order%d', seg_seconds, ar_order));
else
    comparison_dir = fullfile(pwd, 'comparison_results', sprintf('%ds_order%d', seg_seconds, ar_order));
end
if BALANCED
    comparison_dir = fullfile(comparison_dir, 'balanced');
end
fig_dir = fullfile(comparison_dir, 'figs');   % where to save figures
if ~exist(comparison_dir, 'dir'), mkdir(comparison_dir); end
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

method_configs = [ ...
    struct('name', 'msm', 'res_dir', res_dir_msm, 'metrics', {{'Acc','BA','Sens','Spec','AUC','Fisher'}}, 'needsClass', true, 'needsWin', false); ...
    struct('name', 'hmm', 'res_dir', res_dir_hmm, 'metrics', {{'Acc','BA','Sens','Spec','AUC','Fisher'}}, 'needsClass', true, 'needsWin', true); ...
    struct('name', 'ls',  'res_dir', res_dir_ls,  'metrics', {{'AUC','Fisher'}}, 'needsClass', false, 'needsWin', true) ...
];

method_maps = struct();
% store numeric subject IDs (int32) for consistency with maps
all_subjects = int32.empty(0,1);

for cfgIdx = 1:numel(method_configs)
    cfg = method_configs(cfgIdx);
    if ~exist(cfg.res_dir, 'dir')
        warning('Directory not found for %s results: %s', upper(cfg.name), cfg.res_dir);
        % Create empty map
        method_maps.(cfg.name) = containers.Map('KeyType','int32','ValueType','char');
        continue
    end

    files = dir(fullfile(cfg.res_dir, 'resultsSubject*.mat'));
    subjMap = containers.Map('KeyType','int32','ValueType','char');
    for fIdx = 1:numel(files)
        fname = files(fIdx).name;
        % Try to extract the numeric Subject ID (e.g. "Subject12")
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

resultTable = table(SubjID, 'VariableNames', {'SubjID'});
for cfgIdx = 1:numel(method_configs)
    cfg = method_configs(cfgIdx);
    for mIdx = 1:numel(cfg.metrics)
        metricName = cfg.metrics{mIdx};
        colName = sprintf('%s_%s', upper(cfg.name), metricName);
        resultTable.(colName) = nan(nSubj, 1);
    end
end

for sIdx = 1:nSubj
    % Use numeric key (int32) to match subjMap key type
    subjKey = SubjID(sIdx);
    for cfgIdx = 1:numel(method_configs)
        cfg = method_configs(cfgIdx);
        metricStruct = default_metrics_struct(cfg.needsClass);
        subjMap = method_maps.(cfg.name);
        if isKey(subjMap, subjKey)
            filepath = subjMap(subjKey);
            metricStruct = compute_method_metrics(filepath, seg_samples, cfg.needsClass, cfg.needsWin, BALANCED);
        end

        for mIdx = 1:numel(cfg.metrics)
            metricName = cfg.metrics{mIdx};
            colName = sprintf('%s_%s', upper(cfg.name), metricName);
            resultTable.(colName)(sIdx) = metricStruct.(metricName);
        end
    end
end

resultTable = sortrows(resultTable, 'SubjID');

summary_basename = sprintf('combined_analysis_summary_%ds', seg_seconds);
% save summary to the unified comparison directory
writetable(resultTable, fullfile(comparison_dir, [summary_basename '.csv']));
save(fullfile(comparison_dir, [summary_basename '.mat']), 'resultTable');
fprintf('Saved combined summary table for LS/MSM/HMM: %s (and .mat) in %s\n', summary_basename, comparison_dir);

%% Plot metric comparisons across methods
metric_list = { ...
    struct('name', 'AUC',    'needsClass', false); ...
    struct('name', 'Fisher', 'needsClass', false); ...
    struct('name', 'Acc',    'needsClass', true); ...
    struct('name', 'BA',     'needsClass', true); ...
    struct('name', 'Sens',   'needsClass', true); ...
    struct('name', 'Spec',   'needsClass', true) ...
};

% --- Plotting: one figure per metric ---
methods = {'msm','hmm','ls'}; % plotting order
method_labels = {'MSM','HMM','LS'};
colors = lines(numel(methods));

for k = 1:numel(metric_list)
    metric = metric_list{k};
    mname = metric.name;

    % decide which methods to include: if metric needs class labels, only msm/hmm
    if metric.needsClass
        plot_methods = {'msm','hmm'};
        plot_labels = {'MSM','HMM'};
        plot_colors = colors(1:2,:);
    else
        plot_methods = methods;
        plot_labels = method_labels;
        plot_colors = colors;
    end

    % collect data per method
    data = cell(1,numel(plot_methods));
    for mi = 1:numel(plot_methods)
        colName = sprintf('%s_%s', upper(plot_methods{mi}), mname);
        if ismember(colName, resultTable.Properties.VariableNames)
            data{mi} = resultTable.(colName);
        else
            % column missing (e.g., F1 for LS), fill with NaNs
            data{mi} = nan(nSubj,1);
        end
    end
    % test if data{1} is significantly larger than data{2} using wilcoxon signed-rank test
    [pval,~,stats] = signrank(data{1}, data{2}, 'tail', 'right');
    fprintf('Wilcoxon signed-rank test for %s: %s > %s, p = %.4f, z = %.4f\n', ...
        mname, upper(plot_methods{1}), upper(plot_methods{2}), pval, stats.zval);
    
    % concatenate for boxplot with grouping
    y = vertcat(data{:});
    g = arrayfun(@(i) i*ones(sum(isfinite(data{i})),1), 1:numel(data), 'UniformOutput', false);
    % build grouping vector only for finite values
    yfinite = [];
    gfinite = [];
    for i=1:numel(data)
        vals = data{i};
        vals = vals(isfinite(vals));
        yfinite = [yfinite; vals]; %#ok<AGROW>
        gfinite = [gfinite; i*ones(numel(vals),1)]; %#ok<AGROW>
    end

    % fig = figure('Name', mname, 'NumberTitle', 'off');
    fig = figure('Name', mname, 'NumberTitle', 'off', ...
             'Units', 'pixels', ...
             'Position', [100, 100, 400, 400]); % [left, bottom, width, height]

    boxplot(yfinite, gfinite, 'Labels', plot_labels);
    hold on;
    % overlay individual subject values with jitter
    for i=1:numel(data)
        vals = data{i};
        vals = vals(isfinite(vals));
        if isempty(vals), continue; end
        x = i + 0.08*randn(numel(vals),1);
        scatter(x, vals, 36, 'MarkerFaceColor', plot_colors(i,:), 'MarkerEdgeColor', 'k', 'MarkerFaceAlpha', 0.7);
    end
    hold off;
    title(sprintf('%s across methods, p = %.4f (MSM > HMM)', mname, pval));
    ylabel(mname);
    set(gca, 'FontSize', 12);

    % save
    saveas(fig, fullfile(fig_dir, sprintf('metric_%s.png', lower(mname))));
    try
        savefig(fig, fullfile(fig_dir, sprintf('metric_%s.fig', lower(mname))));
    catch
        % ok if savefig not available
    end
    close(fig);
end

%% Plot the estimated states of HMM and MSM (together with ground truth) for all subjects

% Prepare containers to collect segmented series for averaging
msm_cells = {};
hmm_cells = {};
gt_cells  = {};

for sIdx = 1:nSubj
    subjKey = SubjID(sIdx);
    fprintf('Plotting estimated states for Subject %d...\n', subjKey);

    % Load ground truth and MSM results
    msmMap = method_maps.msm;
    if isKey(msmMap, subjKey)
        S_msm = load(msmMap(subjKey));
        [ss_raw_msm, gt_ss] = extract_series_from_results(S_msm.results);
        % collect for averaging
        msm_cells{end+1,1} = ss_raw_msm; %#ok<AGROW>
        gt_cells{end+1,1}  = gt_ss; %#ok<AGROW>
    end

    % Load HMM results
    hmmMap = method_maps.hmm;
    if isKey(hmmMap, subjKey)
        S_hmm = load(hmmMap(subjKey));
        [ss_raw_hmm, ~] = extract_series_from_results(S_hmm.results);
        ss_hmm = expand_state(ss_raw_hmm, seg_samples);
        hmm_cells{end+1,1} = ss_hmm; %#ok<AGROW>
    end

    % Plot
    fig = figure('Name', sprintf('Subject %d States', subjKey), 'NumberTitle', 'off', 'Position', [100 100 800 600]);
    hold on;
    taxis = (1:(length(gt_ss))).'/fs_target;
    taxis = taxis / 60; % convert to minutes
    plot(taxis, gt_ss, 'k', 'LineWidth', 1.5);
    plot(taxis, ss_raw_msm, 'b', 'LineWidth', 1.5);
    plot(taxis, ss_hmm, 'r', 'LineWidth', 1.5);
    if ~SHIFT
        % from 35.5-37 min, 38.5-40 min, and 42.5 44 min, color background to purple
        highlight_distracted = [35.5 37; 38.5 40; 42.5 44];
        for i = 1:size(highlight_distracted, 1)
            x = highlight_distracted(i, :);
            fill([x(1) x(2) x(2) x(1)], [0, 0, 1, 1], [0.5 0 0.5], 'FaceAlpha', 0.3, 'EdgeColor', 'none');
        end
        % from 15.5-17 min, 22.5-24 min, 60.5-62 min, and 65-75 min, color background to red
        highlight_dual = [15.5 17; 22.5 24; 60.5 62; 65 75];
        for i = 1:size(highlight_dual, 1)
            x = highlight_dual(i, :);
            fill([x(1) x(2) x(2) x(1)], [0, 0, 1, 1], [1 0 0], 'FaceAlpha', 0.3, 'EdgeColor', 'none');
        end
        % from 5.5-7 min, 13-14.5 min color background to green
        highlight_enhanced = [5.5 7; 13 14.5; 51.5 53];
        for i = 1:size(highlight_enhanced, 1)
            x = highlight_enhanced(i, :);
            fill([x(1) x(2) x(2) x(1)], [0, 0, 1, 1], [0 1 0], 'FaceAlpha', 0.3, 'EdgeColor', 'none');
        end
    end
    hold off;
    legend('Ground Truth', 'MSM', 'HMM');
    title(sprintf('Estimated States for Subject %d', subjKey));
    xlabel('Time');
    ylabel('State');
    set(gca, 'FontSize', 12);

    % Save
    saveas(fig, fullfile(fig_dir, sprintf('subject_%d_states.png', subjKey)));
    try
        savefig(fig, fullfile(fig_dir, sprintf('subject_%d_states.fig', subjKey)));
    catch
        % ok if savefig not available
    end
    % close figure to avoid too many open windows
    close(fig);
end

% --- Average estimated states across subjects ---
msm_mat = cells_to_padded_matrix(msm_cells);
hmm_mat = cells_to_padded_matrix(hmm_cells);
gt_mat  = cells_to_padded_matrix(gt_cells);

% Compute mean and SEM across subjects (omit NaNs)
if ~isempty(msm_mat) || ~isempty(hmm_mat) || ~isempty(gt_mat)
    Tmax = max([size(msm_mat,1), size(hmm_mat,1), size(gt_mat,1)]);
    % ensure same length by padding with NaN
    if isempty(msm_mat), msm_mat = nan(Tmax,0); else msm_mat(end+1:Tmax, :) = NaN; end
    if isempty(hmm_mat), hmm_mat = nan(Tmax,0); else hmm_mat(end+1:Tmax, :) = NaN; end
    if isempty(gt_mat),  gt_mat  = nan(Tmax,0);  else gt_mat(end+1:Tmax, :)  = NaN; end

    mean_msm = nanmean(msm_mat, 2);
    sem_msm  = nanstd(msm_mat, 0, 2) ./ sqrt(sum(isfinite(msm_mat),2));
    mean_hmm = nanmean(hmm_mat, 2);
    sem_hmm  = nanstd(hmm_mat, 0, 2) ./ sqrt(sum(isfinite(hmm_mat),2));
    mean_gt  = nanmean(gt_mat, 2);
    sem_gt   = nanstd(gt_mat, 0, 2) ./ sqrt(sum(isfinite(gt_mat),2));

    % Plot mean +/- SEM over time
    figA = figure('Name', 'Average estimated states', 'NumberTitle', 'off', 'Position', [100 100 900 500]);
    hold on;
    taxis = (1:Tmax).'/fs_target;
    taxis = taxis / 60; % convert to minutes
    % plot ground truth mean
    plot(taxis, mean_gt, '-k', 'LineWidth', 2);
    % plot MSM mean with shaded SEM if available
    if any(isfinite(mean_msm))
        plot_mean_sem(taxis, mean_msm, sem_msm, [0 0.4470 0.7410]);
    end
    % plot HMM mean with shaded SEM if available
    if any(isfinite(mean_hmm))
        plot_mean_sem(taxis, mean_hmm, sem_hmm, [0.8500 0.3250 0.0980]);
    end
    if ~SHIFT
        % from 35.5-37 min, 38.5-40 min, and 42.5 44 min, color background to purple
        highlight_distracted = [35.5 37; 38.5 40; 42.5 44];
        for i = 1:size(highlight_distracted, 1)
            x = highlight_distracted(i, :);
            fill([x(1) x(2) x(2) x(1)], [0, 0, 1, 1], [0.5 0 0.5], 'FaceAlpha', 0.3, 'EdgeColor', 'none');
        end
        % from 15.5-17 min, 22.5-24 min, 60.5-62 min, and 65-75 min, color background to red
        highlight_dual = [15.5 17; 22.5 24; 60.5 62; 65 75];
        for i = 1:size(highlight_dual, 1)
            x = highlight_dual(i, :);
            fill([x(1) x(2) x(2) x(1)], [0, 0, 1, 1], [1 0 0], 'FaceAlpha', 0.3, 'EdgeColor', 'none');
        end
        % from 5.5-7 min, 13-14.5 min color background to green
        highlight_enhanced = [5.5 7; 13 14.5; 51.5 53];
        for i = 1:size(highlight_enhanced, 1)
            x = highlight_enhanced(i, :);
            fill([x(1) x(2) x(2) x(1)], [0, 0, 1, 1], [0 1 0], 'FaceAlpha', 0.3, 'EdgeColor', 'none');
        end
    end
    hold off;
    legendEntries = {'Ground truth'};
    if any(isfinite(sem_msm)), legendEntries{end+1} = 'MSM SEM'; end
    if any(isfinite(mean_msm)), legendEntries{end+1} = 'MSM Mean'; end
    if any(isfinite(sem_hmm)), legendEntries{end+1} = 'HMM SEM'; end
    if any(isfinite(mean_hmm)), legendEntries{end+1} = 'HMM Mean'; end
    legend(legendEntries, 'Location', 'best');
    title(sprintf('Average estimated states across subjects (%ds segments)', seg_seconds));
    xlabel('Time (minutes)');
    ylabel('State (mean)');
    set(gca,'FontSize',12);

    % save
    saveas(figA, fullfile(fig_dir, sprintf('avg_states.png')));
    try
        savefig(figA, fullfile(fig_dir, sprintf('avg_states.fig')));
    catch
        % ignore
    end
    % close(figA);
end

%% --- helpers ---
function y = ifelse(cond, a, b), y = a; if ~cond, y = b; end, end

function metrics = default_metrics_struct(needsClassMetrics)
    if needsClassMetrics
        metrics = struct('Acc', NaN, 'BA', NaN, 'Sens', NaN, 'Spec', NaN, ...
                     'AUC', NaN, 'Fisher', NaN);
    else
        metrics = struct('AUC', NaN, 'Fisher', NaN);
    end
end

function metrics = compute_method_metrics(filepath, seg_samples, needsClassMetrics, needsWin, BALANCED)
    metrics = default_metrics_struct(needsClassMetrics);
    S = load(filepath);

    [ss_raw, mod_vec] = extract_series_from_results(S.results);
    mod_vec = double(mod_vec(:));
    if BALANCED
        [edgeIdx, ~] = detectLogicEdges(mod_vec);
        mask = balanced_subset_mask(edgeIdx, length(mod_vec), 45, 8);
    else
        mask = true(length(mod_vec), 1);
    end
    mod_vec = mod_vec(mask);  % apply mask if provided
    mod_vec = mod_vec > 0.5;      % sample-level ground truth
    ss_raw = double(ss_raw(:));   % raw score
    if needsWin
        ss_raw = expand_state(ss_raw, seg_samples); % sample-level scores
    end
    ss_raw = ss_raw(mask);  % apply mask if provided
    ss_binary = ss_raw > 0.5;    % sample-level binary prediction

    % ss_binary  = ss_raw > 0.5;    % binary prediction
    % mod_all_ref = refine_state(mod_vec, seg_samples); % window-level ground truth

    % if needsWin
    %     labels_for_metrics = mod_all_ref(:);
    % else
    %     labels_for_metrics = mod_vec;
    % end

    metrics.AUC    = auc_from_scores_perfcurve(ss_raw, mod_vec);
    metrics.Fisher = fisher_ratio(ss_raw, mod_vec);

    if needsClassMetrics
        [metrics.Acc, metrics.BA, metrics.Sens, metrics.Spec] = ...
            metrics_simple(ss_binary, mod_vec);
    end
end

function [ss_raw, mod_vec] = extract_series_from_results(resultsStruct)
% Works for both multi-fold or one-fold results
    ss_raw = [];
    mod_vec = [];

    if isstruct(resultsStruct)
        if numel(resultsStruct) > 1
            ss_cells = cell(numel(resultsStruct), 1);
            mod_cells = cell(numel(resultsStruct), 1);
            for idx = 1:numel(resultsStruct)
                [ss_tmp, mod_tmp] = extract_series_entry(resultsStruct(idx));
                if isempty(ss_tmp) || isempty(mod_tmp)
                    ss_raw = [];
                    mod_vec = [];
                    return;
                end
                ss_cells{idx} = ss_tmp;
                mod_cells{idx} = mod_tmp;
            end
            ss_raw = vertcat(ss_cells{:});
            mod_vec = vertcat(mod_cells{:});
        else
            [ss_raw, mod_vec] = extract_series_entry(resultsStruct);
        end
    else
        warning('Unsupported results format of type %s.', class(resultsStruct));
    end
end

function [ss_vec, mod_vec] = extract_series_entry(entry)
    ss_vec = [];
    mod_vec = [];

    ss_field = entry.ss;
    if size(ss_field, 2) >= 1
        ss_vec = double(ss_field(:, 1));
    else
        ss_vec = double(ss_field(:));
    end

    mod_field = entry.mod; 
    mod_vec = double(mod_field(:));
end

function state_refined = refine_state(state, seg_samples)
    ss_seg = buffer(state, seg_samples);
    state_refined = mean(ss_seg, 1) > 0.5;
    state_refined = state_refined.';
end

function state_expanded = expand_state(state, seg_samples)
    state_expanded = repelem(state, seg_samples);
end

function m = seg_mean(x, seg_samples)
    x = x(:);
    L = numel(x);
    nseg = ceil(L/seg_samples);
    pad = nseg*seg_samples - L;
    if pad > 0
        x = [x; nan(pad,1)];
    end
    X = reshape(x, seg_samples, nseg);
    m = mean(X, 1, 'omitnan').';
end

function [acc, ba, sens, spec] = metrics_simple(ss, mod)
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

% NEW: AUC via Mann–Whitney / rank statistic, ties -> 0.5 credit
function a = auc_from_scores(scores, labels)
    % scores: continuous vector (higher = class 1)
    % labels: binary vector in {0,1}
    scores = scores(:); labels = labels(:);
    keep = isfinite(scores) & isfinite(labels);
    scores = scores(keep); labels = labels(keep);
    if isempty(scores) || numel(unique(labels)) < 2
        a = NaN; return;
    end
    n1 = sum(labels==1);
    n0 = sum(labels==0);
    if n1==0 || n0==0
        a = NaN; return;
    end
    % Use tied ranks; AUC = (sum ranks of positives - n1*(n1+1)/2) / (n1*n0)
    r = tiedrank(scores);                  % base MATLAB, handles ties
    Rpos = sum(r(labels==1));
    a = (Rpos - n1*(n1+1)/2) / (n1*n0);
end

function a = auc_from_scores_perfcurve(scores, labels, posclass, higherIsPositive, weights)
% AUC via perfcurve (ROC AUC)
% scores  : continuous scores (vector)
% labels  : binary/categorical labels (vector) — can be 0/1, logical, or categorical
% posclass: value of the positive class (default: 1)
% higherIsPositive: true if higher scores => positive (default: true).
%                   if false, scores are negated before calling perfcurve.
% weights : optional observation weights (same length as scores)
%
% returns:
%   a : scalar AUC in [0,1] or NaN if undefined

    if nargin < 3 || isempty(posclass),        posclass = 1; end
    if nargin < 4 || isempty(higherIsPositive), higherIsPositive = true; end
    if nargin < 5,                               weights = []; end

    % Vectorize & clean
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

    % Need both classes present
    if isempty(scores) || numel(unique(labels)) < 2
        a = NaN; return;
    end

    % If higher scores mean negative, flip sign so perfcurve interprets correctly
    if ~higherIsPositive
        scores = -scores;
    end

    % perfcurve returns ROC (FPR,TPR) by default; 4th output is AUC
    if isempty(weights)
        [~, ~, ~, a] = perfcurve(labels, scores, posclass);
    else
        [~, ~, ~, a] = perfcurve(labels, scores, posclass, 'Weights', weights);
    end
end

% NEW: Fisher ratio on 1D scores: ((mu1-mu0)^2) / (var1+var0)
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
    v1 = var(x1, 0, 'omitnan'); v0 = var(x0, 0, 'omitnan'); % population var
    denom = v1 + v0;
    if ~isfinite(denom) || denom==0
        J = NaN; 
    else
        J = (m1 - m0)^2 / denom;
    end
end

% Build matrices padded with NaN to the same length for each method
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

function [edgeIdx, edgeType] = detectLogicEdges(x)
% detectLogicEdges Detect rising and falling edges in a logical vector
%   Input:
%       x - logical vector (true/false)
%   Output:
%       risingEdges  - indices where x changes from false to true
%       fallingEdges - indices where x changes from true to false

    % Compute difference
    dx = diff(x);
    % Find all edges
    edgeIdx  = find(dx ~= 0) + 1;
    edgeType = dx(dx ~= 0);   % +1 rising, -1 falling
end

% Creat a mask for balanced subset
function mask_balanced = balanced_subset_mask(switches_samples, total_length, sec_adjacent, fs_target)
    adjacent_samples = sec_adjacent * fs_target;
    mask_balanced = false(total_length, 1);
    for i = 1:length(switches_samples)
        sw = switches_samples(i);
        start_idx = max(1, sw - adjacent_samples);
        end_idx = min(total_length, sw + adjacent_samples -1);
        mask_balanced(start_idx:end_idx) = true;
    end
end