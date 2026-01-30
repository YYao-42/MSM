function gamma = hmm_selective(audio_test, eeg_test, beta, window_samples, A, isCausal, useSingle)
%HMM_POSTPROCESSING Compute posterior gamma for HMM decoder.
    % Input:
    %   audio          : (T x 2 d_audio) matrices
    %   eeg            : (T x d_eeg) matrix
    %   beta           : (d_eeg x d_audio) decoder matrix
    %   window_samples : scalar, window length in samples
    %   A              : (2 x 2) state transition matrix
    %   isCausal       : boolean, whether to use causal decoding

    % --- Correlation on test windows ---
    corr_pairs = compute_correlation_pairs(audio_test, eeg_test, beta, window_samples);
    if ~useSingle
        % --- Compute emission probability matrix ---
        B = compute_emission_matrix(corr_pairs);
        % --- Compute posterior state probabilities ---
        gamma = forward_backward_speaker(A, B, isCausal);
        gamma = gamma.';
    else
        [gm, ~] = gmm_customized(corr_pairs(:));
        pi0 = [0.5; 0.5];
        gamma = hmm_postprocessing(audio_test(:,1), eeg_test, beta, window_samples, pi0, A, 'gm', gm);
    end
end


%% Helpers

function [acc, params] = predict_acc_bpsk(corr_pairs)
    % Unsupervised accuracy estimation from correlations
    % Based on: M. A. Lopez-Gordo, et al. (2025), IEEE TBME.
    %
    % Input:
    %   corr_pairs : (n_samples x 2) matrix of correlations
    % Output:
    %   acc        : predicted accuracy
    %   params     : structure containing (mu_a, mu_u, sigma)

    % Z_s is the sum across columns (axis 1 in Python is dim 2 in MATLAB)
    Z_s = sum(corr_pairs, 2);
    mu_s = mean(Z_s);
    sigma_d = std(Z_s);
    % Equation to solve for the positive root x
    % term3 is constant relative to the optimization
    term3_const = mean(abs(corr_pairs(:, 1) - corr_pairs(:, 2)));
    equation_to_solve = @(x) ...
        sqrt(2 / pi) * sigma_d * exp(-x^2 / (2 * sigma_d^2)) + ...
        x * erf(x / sqrt(2 * sigma_d^2)) - term3_const;
    % Solve for x starting from initial guess 1
    x = fsolve(equation_to_solve, 1);
    % Bit Error Rate calculation
    BER = 0.5 * erfc(x / (sqrt(2) * sigma_d));
    acc = 1 - BER;
    % Parameter estimations
    mu_a = (mu_s + x) / 2;
    mu_u = (mu_s - x) / 2;
    sigma = sigma_d / sqrt(2);
    params = struct('mu_a', mu_a, 'mu_u', mu_u, 'sigma', sigma);
    % print the estimated parameters
    fprintf('Estimated parameters: mu_a = %.4f, mu_u = %.4f, sigma = %.4f, predicted acc = %.4f\n', ...
            mu_a, mu_u, sigma, acc);
end

function params = predict_gmm(corr_pairs)
    corr_pairs = corr_pairs(:);
    [gm, ~] = gmm_customized(corr_pairs);
    mu_a = gm.mu(1);
    mu_u = gm.mu(2);
    sigma = sqrt(gm.Sigma);
    params = struct('mu_a', mu_a, 'mu_u', mu_u, 'sigma', sigma);
end

function corr_pairs = compute_correlation_pairs(audio, eeg, beta, window_samples)
    % Compute correlation pairs for two audio streams
    % Input:
    %   audio          : (T x 2 d_audio) matrices
    %   eeg            : (T x d_eeg) matrix
    %   beta           : (d_eeg x d_audio) decoder matrix
    %   window_samples : scalar, window length in samples
    % Output:
    %   corr_pairs     : (n_windows x 2) matrix of correlations
    audio1 = audio(:, 1:size(audio,2)/2);
    audio2 = audio(:, size(audio,2)/2+1:end);
    corr1 = ls_backward(audio1, eeg, beta, window_samples);
    corr2 = ls_backward(audio2, eeg, beta, window_samples);
    corr_pairs = [corr1, corr2];
end

function p = prob_normpdf(x, mu, sigma)
    % Normal probability density function
    coeff = 1 / (sqrt(2 * pi) * sigma);
    exponent = -0.5 * ((x - mu) / sigma).^2;
    p = coeff * exp(exponent);
end

function B = compute_emission_matrix(corr_pairs)
    % Compute emission probability matrix for HMM
    % Input:
    %   corr_pairs : (n_samples x 2) matrix of correlations
    % Output:
    %   B          : (2 x n_samples) emission probability matrix

    % Estimate parameters using the correlation pairs
    % [~, params] = predict_acc_bpsk(corr_pairs);
    params = predict_gmm(corr_pairs);
    n_samples = size(corr_pairs, 1);
    B = zeros(2, n_samples);
    for j = 1:2
        B(j, :) = prob_normpdf(corr_pairs(:, j)', params.mu_a, params.sigma) .* prob_normpdf(corr_pairs(:, 3-j)', params.mu_u, params.sigma);
    end
end

function P_final = forward_backward_speaker(A, B, isCausal)
    % A: Transition Matrix (N x N)
    % B: Emission Matrix (N x T+1) [b0, b1, ..., bT], where b_t = P(observation at time t | state j)
    % isCausal: Boolean. If true, skips backward pass (set all beta = 0)
    if nargin < 3, isCausal = false; end % Default to non-causal
    [N, T_total] = size(B);
    % 1. Initialization
    [alpha_log, beta_log] = initialize_logs(N, T_total, B);
    % 2. Forward Pass (Always performed)
    alpha_log = run_forward_pass(alpha_log, A, B, N, T_total);
    % 3. Backward Pass (Skipped if causal)
    if ~isCausal
        beta_log = run_backward_pass(beta_log, A, B, N, T_total);
    else
        % As per pseudocode: "set all beta_log = 0" 
        % This is already handled by initialize_logs, but we keep it for clarity
        beta_log = zeros(N, T_total);
    end
    % 4. Compute Posterior Probabilities
    P_final = compute_posteriors(alpha_log, beta_log, N, T_total);
end

function [alpha_log, beta_log] = initialize_logs(N, T_total, B)
    alpha_log = zeros(N, T_total);
    beta_log = zeros(N, T_total);
    % alpha_log(0) = log(b_j(0)/N)
    alpha_log(:, 1) = log(B(:, 1) ./ N);
    % beta_log(T) = 0 (Initial condition for backward pass or causal mode)
    beta_log(:, T_total) = 0;
end

function alpha_log = run_forward_pass(alpha_log, A, B, N, T_total)
    for t = 2:T_total
        for j = 1:N
            % P_vec corresponds to P_log_alpha in pseudocode
            % Matrix A(k,j) is transition from k to j
            P_vec = alpha_log(:, t-1) + log(B(j, t)) + log(A(:, j));
            alpha_log(j, t) = log_sum_exp(P_vec);
        end
    end
end

function beta_log = run_backward_pass(beta_log, A, B, N, T_total)
    for t = (T_total-1):-1:1
        for j = 1:N
            % Matrix A(j,k) is transition from j to k
            P_vec = beta_log(:, t+1) + log(B(:, t+1)) + log(A(j, :).');
            beta_log(j, t) = log_sum_exp(P_vec);
        end
    end
end

function P_final = compute_posteriors(alpha_log, beta_log, N, T_total)
    P_final = zeros(N, T_total);
    for t = 1:T_total
        % gamma_log(j) = alpha_log(j) + beta_log(j)
        gamma_log = alpha_log(:, t) + beta_log(:, t);
        % Normalize in log-space using the max trick
        gamma_max = max(gamma_log);
        log_evidence = gamma_max + log(sum(exp(gamma_log - gamma_max)));
        P_final(:, t) = exp(gamma_log - log_evidence);
    end
end

function val = log_sum_exp(P_vec)
    % Implements: P_max + log(sum(exp(P - P_max)))
    P_max = max(P_vec);
    val = P_max + log(sum(exp(P_vec - P_max)));
end