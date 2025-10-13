%% Analyze MSM (+ LS) results saved earlier
clear; clc;

% ---- Where your results live (under current folder) ----
res_dir_msm = fullfile(pwd, 'msm_bw_res');
res_dir_ls  = fullfile(pwd, 'ls_bw_res');      % LS results directory
fig_dir     = fullfile(res_dir_msm, 'figs');   % where to save figures
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

files = dir(fullfile(res_dir_msm, 'resultsSubject*.mat'));
if isempty(files)
    error('No resultsSubject*.mat files found in %s', res_dir_msm);
end

% ---- Settings ----
fs_target   = 8;     % Hz, matches your pipeline
seg_seconds = 5;    % majority vote for compact plots/metrics 
% seg_samples = 1;
seg_samples = fs_target * seg_seconds;
OVERLAY_LS = false;


% Collectors
nSubj  = numel(files);
SubjID = strings(nSubj,1);
Acc    = nan(nSubj,1);
BA     = nan(nSubj,1);
Sens   = nan(nSubj,1);
Spec   = nan(nSubj,1);

SS_plot   = cell(nSubj,1);   % MSM estimated states (post majority)
MOD_plot  = cell(nSubj,1);   % True states (post majority)
LS_plot   = cell(nSubj,1);   % LS correlation track (concatenated per subject)


for i = 1:nSubj
    fname = files(i).name;
    fpath_msm = fullfile(res_dir_msm, fname);

    % Subject label from filename
    tok = regexp(fname, 'Subject(\d+)', 'tokens', 'once');
    SubjID(i) = string(ifelse(~isempty(tok), tok{1}, erase(fname, {'.mat','results'})));

    % --- Load MSM results (required)
    S_msm = load(fpath_msm);
    if ~isfield(S_msm,'results') || isempty(S_msm.results)
        warning('Skipping %s: no "results" in MSM file.', fname);
        continue
    end
    Rm = S_msm.results;

    % MSM: concatenate over folds (use first column of ss, already aligned to mod)
    ss_cells  = arrayfun(@(r) double(r.ss(:,1) > 0.5), Rm, 'UniformOutput', false);
    mod_cells = arrayfun(@(r) double(r.mod(:) > 0.5),   Rm, 'UniformOutput', false);
    ss_all  = vertcat(ss_cells{:});
    mod_all = vertcat(mod_cells{:});

    % Majority vote refinement at your segment size
    [ss_all_ref, mod_all_ref] = refine_state(ss_all, mod_all, seg_samples);

    % Store MSM refined tracks for plotting/metrics
    [Acc(i), BA(i), Sens(i), Spec(i)] = metrics_simple(ss_all_ref, mod_all_ref);
    SS_plot{i}  = ss_all_ref;
    MOD_plot{i} = mod_all_ref;

    % --- Load LS results (optional; if present, we overlay correlations)
    fpath_ls = fullfile(res_dir_ls, fname);
    if exist(fpath_ls, 'file') & OVERLAY_LS
        S_ls = load(fpath_ls);
        if isfield(S_ls, 'results') && ~isempty(S_ls.results)
            Rl = S_ls.results;
            % Each fold's Rl(k).ss is expected to be the windowed correlation track
            % If it is [nb_segs x d_audio], average over dims.
            ls_cells = cell(numel(Rl),1);
            for k = 1:numel(Rl)
                cw = Rl(k).ss;
                if isempty(cw)
                    ls_cells{k} = [];
                    continue
                end
                if isvector(cw)
                    ls_cells{k} = cw(:);
                else
                    ls_cells{k} = mean(cw, 2, 'omitnan');  % average across audio dims
                end
            end
            corr_all = vertcat(ls_cells{:});

            % Store raw LS correlation track (no majority; plotted on its own time axis)
            LS_plot{i} = corr_all;
        else
            warning('No "results" in LS file for %s; skipping LS overlay.', fname);
            LS_plot{i} = [];
        end
    else
        % LS not available for this subject
        LS_plot{i} = [];
    end
end

% ---- Summary table (per subject) ----
T = table(SubjID, Acc, BA, Sens, Spec);
T = sortrows(T, 'SubjID');

% Save CSV + MAT under MSM dir (to match your original behavior) 
writetable(T, fullfile(res_dir_msm, sprintf('msm_analysis_summary_%.3f.csv', seg_samples/fs_target)));
save(fullfile(res_dir_msm , sprintf('msm_analysis_summary_%.3f.mat', seg_samples/fs_target)), 'T');


% Prepare long-form vectors for boxchart
metricsNames = ["Accuracy","Balanced Acc.","Sensitivity","Specificity"];
vals = [Acc; BA; Sens; Spec];
grp  = [repmat(metricsNames(1), numel(Acc), 1);
        repmat(metricsNames(2), numel(BA), 1);
        repmat(metricsNames(3), numel(Sens),1);
        repmat(metricsNames(4), numel(Spec),1)];

% Figure
f = figure('Name','MSM performance summary','Color','w', ...
           'Units','normalized','Position',[0.2 0.2 0.45 0.55]);

% Box plots
ax = axes('Parent', f); hold(ax,'on');
boxchart(categorical(grp), vals, 'BoxWidth', 0.5, 'JitterOutliers','on');

% Overlay per-subject points (jittered) for transparency
swarmchart(categorical(grp), vals, 22, 'filled', ...
           'MarkerFaceAlpha', 0.6, 'XJitter','density');


% Means (black diamonds) and text labels
cats = categories(categorical(grp));
% for k = 1:numel(cats)
%     vk = vals(grp == cats{k});
%     mk = mean(vk,'omitnan');
%     plot(k, mk, 'kd', 'MarkerFaceColor','k','MarkerSize',7); %#ok<PLOTNC>
%     text(k, mk, sprintf('  mean=%.3f', mk), 'VerticalAlignment','middle');
% end

% Aesthetics
ylim([0 1]); grid on;
ylabel('Score'); xlabel('Metric');
title(sprintf('MSM performance across %d subjects (segment=%ds, fs=%g Hz)', ...
      height(T), seg_seconds, fs_target));
% Optional: show medians in the console
disp('Median scores:');
disp(table(cats, [median(vals(grp==cats{1}),'omitnan'); ...
                  median(vals(grp==cats{2}),'omitnan'); ...
                  median(vals(grp==cats{3}),'omitnan'); ...
                  median(vals(grp==cats{4}),'omitnan')], ...
     'VariableNames', {'Metric','Median'}));

% Save
figpath = fullfile(fig_dir , sprintf('msm_summary_boxplots_%.3f.png', seg_samples/fs_target));
exportgraphics(f, figpath, 'Resolution', 150);
fprintf('Saved summary box plots: %s\n', figpath);


valid = find(~cellfun(@isempty, SS_plot));
if isempty(valid), return; end

% =========================
% One figure per subject
% =========================
for kk = 1:numel(valid)
    i = valid(kk);

    % ------------------------------
    % One figure per subject
    % ------------------------------
    f = figure('Name', sprintf('Subject %s: MSM vs True + LS', SubjID(i)), ...
               'Color','w', ...
               'Units','normalized', 'Position',[0.1 0.4 0.8 0.35]); % wide layout
    
    ax = axes('Parent', f);
    hold(ax, 'on');
    
    % MSM refined tracks
    y_pred = SS_plot{i};     % 0/1
    y_true = MOD_plot{i};    % 0/1
    t_seg  = (0:numel(y_pred)-1) * seg_seconds;
    
    yyaxis left
    y_true_off = y_true + 0.02;
    stairs(t_seg, y_true_off, '-',  'LineWidth', 1.6, 'Color', [0.85 0.33 0.10]); % true (offset, orange)
    stairs(t_seg, y_pred,     '--', 'LineWidth', 1.6, 'Color', [0.00 0.45 0.74]); % estimated (blue)
    ylim([-0.05 1.25]);
    ylabel('State');
    title(sprintf('Subject %s', SubjID(i)));
    
    % LS correlations (right axis), red
    corr_ls = LS_plot{i};
    if ~isempty(corr_ls) & OVERLAY_LS
        total_time_sec = numel(y_true) * seg_seconds;
        t_ls = linspace(0, total_time_sec, numel(corr_ls));
    
        yyaxis right
        plot(t_ls, corr_ls, '-', 'LineWidth', 1.4, 'Color', [0.85 0.10 0.10]); % red
        ylabel('LS corr (r)');
        ylim([-1 1]);
    end
    xlabel('Time (s)');
    
    % ---- Legend ----
    if ~isempty(corr_ls) & OVERLAY_LS
        lgd = legend({'True state', 'MSM estimated', 'LS corr'}, ...
                     'Orientation','horizontal', 'Box','off', 'Location','southoutside');
    else
        lgd = legend({'True state', 'MSM estimated'}, ...
                     'Orientation','horizontal', 'Box','off', 'Location','southoutside');
    end
    
    % Save figure
    figpath = fullfile(fig_dir, sprintf('subject_%s_msm_true_ls.png', SubjID(i)));
    exportgraphics(f, figpath, 'Resolution', 150);
    fprintf('Saved figure: %s\n', figpath);
    close(f);

end
% =========================
% Group-average figure (across subjects)
% =========================
validIdx = valid(:);
nV = numel(validIdx);
if nV > 0
    % Pad to the max number of segments
    maxSeg = max(cellfun(@numel, SS_plot(validIdx)));
    YP = nan(maxSeg, nV);   % MSM estimated (0/1)
    YT = nan(maxSeg, nV);   % True (0/1)
    LSmat = nan(maxSeg, nV);% LS corr resampled onto segment grid

    for c = 1:nV
        i = validIdx(c);
        yp = SS_plot{i};      % length Li
        yt = MOD_plot{i};     % length Li
        Li = numel(yp);

        % place on top
        YP(1:Li, c) = yp(:);
        YT(1:Li, c) = yt(:);

        % Resample LS correlation to the segment grid of this subject
        corr_ls = LS_plot{i};
        if ~isempty(corr_ls) & OVERLAY_LS
            total_time_sec = Li * seg_seconds;
            t_ls  = linspace(0, total_time_sec, numel(corr_ls));
            t_seg = (0:Li-1) * seg_seconds;
            % linear interpolation; extrap outside becomes NaN
            ls_on_seg = interp1(t_ls, corr_ls, t_seg, 'linear', NaN);
            LSmat(1:Li, c) = ls_on_seg(:);
        end
    end

    % Time vector in seconds for the group grid
    t = (0:maxSeg-1) * seg_seconds;

    % Means and SEMs (handle NaNs)
    nansem = @(X) nanstd(X,0,2) ./ sqrt(sum(~isnan(X),2));
    mu_pred = nanmean(YP, 2);  se_pred = nansem(YP);  se_pred(~isfinite(se_pred)) = 0;
    mu_true = nanmean(YT, 2);  se_true = nansem(YT);  se_true(~isfinite(se_true)) = 0;
    mu_ls   = nanmean(LSmat,2);se_ls   = nansem(LSmat);se_ls(~isfinite(se_ls))   = 0;

    % Colors (match your per-subject plots)
    col_true = [0.85 0.33 0.10];
    col_pred = [0.00 0.45 0.74];
    col_ls   = [0.85 0.10 0.10];

    % Figure
    fG = figure('Name', 'Group average: MSM vs True + LS', 'Color','w', ...
                'Units','normalized', 'Position', [0.15 0.25 0.7 0.4]);
    axG = axes('Parent', fG); hold(axG,'on');

    % Left axis: True and MSM (probability of state=1)
    yyaxis left
    plot_mean_sem(t, mu_true, se_true, col_true);   % True
    plot_mean_sem(t, mu_pred, se_pred, col_pred);   % MSM
    ylim([-0.05 1.05]); ylabel('State (probability)');
    
    if OVERLAY_LS
        % Right axis: LS correlation
        yyaxis right
        plot_mean_sem(t, mu_ls, se_ls, col_ls);
        ylim([-0.2 0.5]); ylabel('LS corr (r)');
    end

    % Labels and legend
    xlabel('Time (s)');
    title(sprintf('Group average across %d subjects (segment=%ds, fs=%g Hz)', ...
          numel(validIdx), seg_seconds, fs_target));

    % Build legend handles by plotting invisible lines w/ labels (clean legend)
    yyaxis left
    h1 = plot(NaN,NaN,'-','LineWidth',1.8,'Color',col_true);
    h2 = plot(NaN,NaN,'-','LineWidth',1.8,'Color',col_pred);
    yyaxis right
    h3 = plot(NaN,NaN,'-','LineWidth',1.8,'Color',col_ls);
    legend([h1 h2 h3], {'True (mean \pm SEM)','MSM (mean \pm SEM)','LS corr (mean \pm SEM)'}, ...
           'Location','southoutside','Orientation','horizontal','Box','off');

    grid on

    % Save
    figpathG = fullfile(fig_dir, sprintf('group_average_msm_true_ls_%.3f.png', seg_samples/fs_target));
    exportgraphics(fG, figpathG, 'Resolution', 150);
    fprintf('Saved group-average figure: %s\n', figpathG);
    close(fG);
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

function plot_mean_sem(x, m, s, col)
    m  = m(:); s = s(:); x = x(:);
    keep = isfinite(m) & isfinite(s);
    x = x(keep); m = m(keep); s = s(keep);
    if isempty(x), return; end
    fill([x; flipud(x)], [m-s; flipud(m+s)], col, ...
         'FaceAlpha', 0.15, 'EdgeColor', 'none'); hold on;
    plot(x, m, '-', 'LineWidth', 1.8, 'Color', col);
end