%% Analyze MSM results saved earlier
clear; clc;

% ---- Where your results live (under current folder) ----
res_dir = fullfile(pwd, 'msm_bw_res');
files   = dir(fullfile(res_dir, 'resultsSubject*.mat'));
if isempty(files)
    error('No resultsSubject*.mat files found in %s', res_dir);
end

% ---- Settings ----
fs_target   = 8;     % Hz, matches your pipeline
seg_seconds = 30;    % 30s majority vote for compact plots/metrics 
% seg_samples = 1;
seg_samples = fs_target * seg_seconds;

% Collectors
nSubj = numel(files);
SubjID = strings(nSubj,1);
Acc  = nan(nSubj,1); BA   = nan(nSubj,1);
Sens = nan(nSubj,1); Spec = nan(nSubj,1);

SS_plot  = cell(nSubj,1);
MOD_plot = cell(nSubj,1);

for i = 1:nSubj
    fname = files(i).name;
    fpath = fullfile(res_dir, fname);
    S = load(fpath);

    % Subject label from filename
    tok = regexp(fname, 'Subject(\d+)', 'tokens', 'once');
    SubjID(i) = string(ifelse(~isempty(tok), tok{1}, erase(fname, {'.mat','results'})));

    if ~isfield(S,'results') || isempty(S.results)
        warning('Skipping %s: no "results".', fname);  continue
    end
    R = S.results;

    % --- concatenate over folds: use first column of ss (already matched to mod)
    ss_cells  = arrayfun(@(r) double(r.ss(:,1) > 0.5), R, 'UniformOutput', false);
    mod_cells = arrayfun(@(r) double(r.mod(:)     > 0.5), R, 'UniformOutput', false);
    ss_all  = vertcat(ss_cells{:});
    mod_all = vertcat(mod_cells{:});

    [ss_all, mod_all] = refine_state(ss_all, mod_all, seg_samples);
    [Acc(i), BA(i), Sens(i), Spec(i)] = metrics_simple(ss_all, mod_all);

    % store for plotting
    SS_plot{i}  = ss_all;
    MOD_plot{i} = mod_all;
end

% ---- Summary table (per subject) ----
T = table(SubjID, Acc, BA, Sens, Spec);
T = sortrows(T, 'SubjID');

% Save CSV + MAT
writetable(T, fullfile(res_dir, 'msm_analysis_summary.csv'));
save(fullfile(res_dir, 'msm_analysis_summary.mat'), 'T');

% ---- Plot: one subplot per subject ----
valid = find(~cellfun(@isempty, SS_plot));
if ~isempty(valid)
    n = numel(valid);
    ncols = ceil(sqrt(n)); nrows = ceil(n/ncols);

    figure('Name','MSM: ss(:,1) vs mod per subject','Color','w');
    tl = tiledlayout(nrows, ncols, 'TileSpacing','compact','Padding','compact');

    for k = 1:n
        i = valid(k); nexttile;
        y_pred = SS_plot{i};
        y_true = MOD_plot{i};
        if seg_samples > 1
            t = (0:numel(y_pred)-1) * seg_seconds; % seconds, one point per segment
        else
            t = (0:numel(y_pred)-1) / fs_target;   % seconds, raw samples
        end

        stairs(t, y_true, '-', 'LineWidth', 1); hold on;
        stairs(t, y_pred, ':', 'LineWidth', 1);
        ylim([-0.2 1.2]); yticks([0 1]); yticklabels({'0','1'});
        title(sprintf('Subject %s', SubjID(i)));
        if k == 1, legend({'mod','ss(:,1)>0.5'}, 'Location','best'); end
        xlabel('Time (s)'); ylabel('State');
    end

    title(tl, sprintf('States (majority over %d samples)', seg_samples));
    figpath = fullfile(res_dir, 'msm_ss_vs_mod_all_subjects.png');
    exportgraphics(gcf, figpath, 'Resolution', 150);
    fprintf('Saved figure: %s\n', figpath);
end

%% --- helpers ---
function y = ifelse(cond, a, b), y = a; if ~cond, y = b; end, end

function [ss_refined, mod_refined] = refine_state(ss, mod, seg_samples)
    ss_seg = buffer(ss, seg_samples);
    mod_seg = buffer(mod, seg_samples);
    ss_refined = mean(ss_seg, 1) > 0.5;
    mod_refined = mean(mod_seg, 1) > 0.5;
    ss_refined = ss_refined.';
    mod_refined = mod_refined.';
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
