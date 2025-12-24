function [decoder_refined, gm_refined, decoder, gm] = pre_clustering(audio, eeg, win_samples, varargin)
    % Pre-cluster data to assign initial labels 
    % Trains LS backward model -> correlations per window
    % Fits a 2-comp GMM to correlations. Ensures component 1 = higher-mean Gaussian.
    % Selects top-X% windows most likely to belong to high-corr component.
    % Retrains decoder using only these top-X% windows.
    % Re-fits GMM on refined correlations.
    % Returns refined decoder and GMM.

    % ----- parse options -----
    p = inputParser;
    addParameter(p, 'plot', false, @(x)islogical(x) || isnumeric(x));
    addParameter(p, 'TopPercent', 20, @(x)isnumeric(x) && isscalar(x) && x>0 && x<=100);
    addParameter(p, 'CUSTOMGMM', true, @(x)islogical(x) || isnumeric(x));
    parse(p, varargin{:});
    doPlot     = logical(p.Results.plot);
    topPercent = p.Results.TopPercent;
    useCustomGMM = logical(p.Results.CUSTOMGMM);

    % --- Train initial decoder using backward model ---
    d_audio = size(audio, 2);
    d_eeg   = size(eeg, 2);

    joint_cov_ae = cov([audio eeg]);
    cov_ae = joint_cov_ae(1:d_audio, d_audio+1:d_audio+d_eeg);
    cov_ee = lwcov(eeg);
    decoder = cov_ae/(cov_ee);
    % correlations per window (N×1)
    corr_windows = ls_backward(audio, eeg, decoder, win_samples);
    corr_windows = corr_windows(:);

    % --- Fit GMM (2 components) ---
    opts = statset('MaxIter', 1000);
    if useCustomGMM
        [gm, posteriors] = gmm_customized(corr_windows);
    else
        gm = fitgmdist(corr_windows, 2, 'SharedCovariance', true, ...
                'RegularizationValue', 1e-6, ...
                'Options', opts, 'Replicates', 5);
        % --- Reorder components so that component 1 has the larger mean ---
        [~, order] = sort(gm.mu, 'descend');  % descending: comp1 = larger mean
        gm = reorderComponents(gm, order);
        % --- Compute posterior after reordering ---
        posteriors = posterior(gm, corr_windows);
    end
    % --- Optional visualization ---
    if doPlot
        visualize_gmm_1d(corr_windows, gm);
    end
    % --- Top-X% analysis ---
    topInfo = compute_top_percent_info(corr_windows, posteriors, topPercent);
    % Display info
    fprintf('Top %d%% windows: fraction confident in high-corr class = %.2f, P(class 1 | top) = %.2f\n', ...
        topInfo.topPercent, topInfo.fraction_confident, topInfo.prob_class1_given_top);
    top_indices = topInfo.indices;

    % --- Retrain decoder using only top-X% windows ---
    decoder_refined = retrain_dec(audio, eeg, win_samples, top_indices);

    % --- Fit GMM again on refined correlations ---
    corr_windows_refined = ls_backward(audio, eeg, decoder_refined, win_samples);
    corr_windows_refined = corr_windows_refined(:);
    % removing the windows that were used for training
    corr_windows_refined = corr_windows_refined(~ismember(1:numel(corr_windows_refined), top_indices));
    if useCustomGMM
        [gm_refined, ~] = gmm_customized(corr_windows_refined);
    else
        gm_refined = fitgmdist(corr_windows_refined, 2, 'SharedCovariance', true, ...
                    'RegularizationValue', 1e-6, ...
                    'Options', opts, 'Replicates', 5);
        [~, order] = sort(gm_refined.mu, 'descend');  % descending: comp1 = larger mean
        gm_refined = reorderComponents(gm_refined, order);
    end
    % --- Optional visualization ---
    if doPlot
        visualize_gmm_1d(corr_windows_refined, gm_refined);
    end
end

%% helper functions
function gm_new = reorderComponents(gm, order)
    % Create a new GMM with components reordered according to 'order'
    if gm.SharedCovariance
        Sigma = gm.Sigma;  % shared covariance -> single matrix
    else
        Sigma = gm.Sigma(:,:,order);
    end
    gm_new = gmdistribution( ...
        gm.mu(order, :), ...
        Sigma, ...
        gm.ComponentProportion(order));
end


function topInfo = compute_top_percent_info(corr_windows, posteriors, topPercent)
    % Sort by corr desc, take top X%, and compute several diagnostics
    N = numel(corr_windows);
    n_top = max(1, round(topPercent/100 * N));

    % sort descending by correlation
    [~, sort_idx] = sort(corr_windows, 'descend');
    top_idx = sort_idx(1:n_top);
    post_top = posteriors(top_idx, :);  % n_top × 2

    % 1) how many of these look like class 1 confidently?
    is_confident_high = post_top(:,1) > 0.5;
    fraction_confident = sum(is_confident_high) / n_top;

    % 2) cumulative probability (mass) of class 1 and 2 ABOVE threshold
    class1_mass_top = sum(post_top(:,1));  % sum of p(class1|x) in top set
    class2_mass_top = sum(post_top(:,2));  % sum of p(class2|x) in top set
    prob_class1_given_top = class1_mass_top / (class1_mass_top + class2_mass_top);

    topInfo = struct( ...
        'topPercent', topPercent, ...
        'indices', top_idx, ...
        'fraction_confident', fraction_confident, ...
        'class1_mass_top', class1_mass_top, ...
        'class2_mass_top', class2_mass_top, ...
        'prob_class1_given_top', prob_class1_given_top);
end

function visualize_gmm_1d(corr_windows, gm)
    % 1) histogram + mixture and components
    figure;
    hold on;
    histogram(corr_windows, 30, 'Normalization', 'pdf', 'FaceAlpha', 0.3);

    xgrid = linspace(min(corr_windows), max(corr_windows), 200)';
    % mix_pdf = pdf(gm, xgrid);
    % plot(xgrid, mix_pdf, 'k-', 'LineWidth', 2);

    mu  = gm.mu;
    sig = sqrt(squeeze(gm.Sigma));
    if gm.SharedCovariance
        sig = [sig; sig]; % same for both
    end
    w   = gm.ComponentProportion;

    for k = 1:gm.NumComponents
        comp_pdf = w(k) * normpdf(xgrid, mu(k), sig(k));
        plot(xgrid, comp_pdf, 'LineWidth', 1.5);
    end
    mix_pdf = zeros(size(xgrid));
    for k = 1:gm.NumComponents
        mix_pdf = mix_pdf + w(k) * normpdf(xgrid, mu(k), sig(k));
    end
    plot(xgrid, mix_pdf, 'k-', 'LineWidth', 2);
    title('GMM on window correlations');
    xlabel('correlation'); ylabel('pdf');
    legend({'data', 'comp1', 'comp2', 'mixture'});
end

function decoder = retrain_dec(audio, eeg, win_samples, indices)
    % Extract data segments corresponding to given window indices
    d_audio = size(audio, 2);
    d_eeg   = size(eeg, 2);
    nWindows = floor(size(audio,1) / win_samples);
    if any(indices < 1) || any(indices > nWindows)
        error('Indices out of range. Valid range: 1 to %d', nWindows);
    end
    nSelected = numel(indices);
    audio_sel = zeros(nSelected * win_samples, d_audio);
    eeg_sel   = zeros(nSelected * win_samples, d_eeg);
    for i = 1:nSelected
        w = indices(i);
        idx_start = (w-1)*win_samples + 1;
        idx_end   = w*win_samples;
        audio_sel((i-1)*win_samples+1:i*win_samples, :) = audio(idx_start:idx_end, :);
        eeg_sel(  (i-1)*win_samples+1:i*win_samples, :) = eeg(idx_start:idx_end, :);
    end
    % Retrain decoder using selected data
    joint_cov_ae = cov([audio_sel eeg_sel]);
    cov_ae = joint_cov_ae(1:d_audio, d_audio+1:d_audio+d_eeg);
    cov_ee = lwcov(eeg_sel);
    decoder = cov_ae/(cov_ee);
end
