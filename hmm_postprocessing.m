function gamma = hmm_postprocessing(audio_test, eeg_test, beta, window_samples, pi0, A, varargin)
%HMM_POSTPROCESSING Compute posterior gamma for HMM decoder.
%   gamma = hmm_postprocessing(audio_test, eeg_test, beta, window_samples, pi0, A, ...)
%
% Optional trailing arguments:
%   (audio_trainB_att, eeg_trainB_att, audio_trainB_inatt, eeg_trainB_inatt)
%       → used to estimate emission Gaussian means and variances
%   or:
%   (..., 'gm', gm)
%       → directly use a fitted GMM (1D, 2 components)
%
% The function enforces mu(1) > mu(2) so that state 1 = "attended / high correlation".

    % --- Parse optional inputs ---
    gm = [];
    audio_trainB_att = [];
    eeg_trainB_att   = [];
    audio_trainB_inatt = [];
    eeg_trainB_inatt   = [];

    if ~isempty(varargin)
        % Case 1: user passed a GMM via name-value
        if numel(varargin)==2 && ischar(varargin{1}) && strcmpi(varargin{1},'gm')
            gm = varargin{2};
        % Case 2: user passed training sets
        elseif numel(varargin) >= 4
            audio_trainB_att   = varargin{1};
            eeg_trainB_att     = varargin{2};
            audio_trainB_inatt = varargin{3};
            eeg_trainB_inatt   = varargin{4};
        else
            error('Invalid input combination. Pass either 4 training sets or ''gm'', gm.');
        end
    end

    % --- Correlation on test windows ---
    corr_windows = ls_backward(audio_test, eeg_test, beta, window_samples);

    % --- Determine emission parameters (mu, sigma) ---
    if ~isempty(gm)
        % Use parameters from provided GMM
        mu = gm.mu(:)';
        sigma = sqrt(squeeze(gm.Sigma))';
        if gm.SharedCovariance
            sigma = [sigma sigma]; % same for both
        end
    elseif ~isempty(audio_trainB_att)
        % Estimate from provided training blocks
        corr_att   = ls_backward(audio_trainB_att, eeg_trainB_att, beta, window_samples);
        corr_inatt = ls_backward(audio_trainB_inatt, eeg_trainB_inatt, beta, window_samples);

        mu = [mean(corr_att), mean(corr_inatt)];
        sigma = [std(corr_att), std(corr_inatt)];
    else
        error('Either provide gm or the four training datasets.');
    end
    
    % Ensure component 1 has higher mean
    if mu(1) < mu(2)
        mu = fliplr(mu);
        sigma = fliplr(sigma);
    end
    % print the estimated parameters
    fprintf('HMM emission parameters: mu = [%.4f, %.4f], sigma = [%.4f, %.4f]\n', mu(1), mu(2), sigma(1), sigma(2));

    % --- Compute posterior state probabilities ---
    gamma = posterior_gamma_fb(corr_windows, mu, sigma, pi0, A);
end


%% Helpers
function gamma = posterior_gamma_fb(x, mu, sigma, pi0, A)
    % Posterior via forward-backward algorithm. Shape = T (time) x 2 (two states)
    logA  = log(A + 1e-300);
    logpi = log(pi0 + 1e-300);
    logB  = gaussian_logB(x, mu, sigma);
    [alpha_log, beta_log] = forward_backward_log(logB, logA, logpi);
    [T,K] = size(logB); gamma = zeros(T, K);
    for t = 1:T
        g = alpha_log(t,:) + beta_log(t,:);
        g = g - logsumexp_vec(g);
        gamma(t,:) = exp(g);
    end
end

function alpha_n = posterior_gamma_fwd(x, mu, sigma, pi0, A)
    % Posterior via forward algorithm. Shape = 2 (two states) x T (time)
    logA  = log(A + 1e-300);
    logpi = log(pi0 + 1e-300);
    logB  = gaussian_logB(x, mu, sigma);
    [T,K] = size(logB);
    alpha = -inf(T,K);
    alpha(1,:) = (logpi + logB(1,:)')';
    for t = 2:T
        for j = 1:K
            tmp = alpha(t-1,:) + logA(:,j)';
            alpha(t,j) = logB(t,j) + logsumexp_vec(tmp);
        end
    end
    alpha_n = zeros(K,T);
    for t = 1:T
        a = alpha(t,:); a = a - logsumexp_vec(a);
        alpha_n(:,t) = exp(a)';
    end
end

function [z, V] = viterbi_log(x, A, pi0, mu, sigma)
    % Viterbi decoding (log-domain)
    T = numel(x); K = 2;
    logA  = log(A + 1e-300);
    logpi = log(pi0 + 1e-300);
    logB  = gaussian_logB(x, mu, sigma);
    delta = -inf(T,K); psi = zeros(T,K);
    delta(1,:) = (logpi + logB(1,:)')';
    for t = 2:T
        for j = 1:K
            [m, arg] = max(delta(t-1,:) + logA(:,j)');
            delta(t,j) = m + logB(t,j);
            psi(t,j)   = arg;
        end
    end
    z = zeros(1,T);
    [~, z(T)] = max(delta(T,:));
    for t = T-1:-1:1
        z(t) = psi(t+1, z(t+1));
    end
    V = zeros(K,T); for t=1:T, V(z(t),t)=1; end
end

function logB = gaussian_logB(x, mu, sigma)
    % Log-emission for univariate Gaussians of two states
    % x is the correlation score; mu and sigma are the means and standard deviations of two states
    % The output is the log-probability of the correlations given the states (shape T x 2)
    T = numel(x); logB = zeros(T,2);
    sigma = max(sigma, 1e-8);
    for j = 1:2
        z = (x - mu(j)) ./ sigma(j);
        logB(:,j) = -0.5*log(2*pi) - log(sigma(j)) - 0.5*(z.^2);
    end
end

function [alpha_log, beta_log, loglik] = forward_backward_log(logB, logA, logpi)
    % Classic forward-backward in log-space
    [T,K] = size(logB);
    alpha_log = -inf(T,K); beta_log = -inf(T,K);
    % Forward pass
    alpha_log(1,:) = (logpi + logB(1,:)')';
    for t = 2:T
        for j = 1:K
            tmp = alpha_log(t-1,:) + logA(:,j)';
            alpha_log(t,j) = logB(t,j) + logsumexp_vec(tmp);
        end
    end
    % Backward pass
    beta_log(T,:) = 0;
    for t = T-1:-1:1
        for i = 1:K
            tmp = logA(i,:) + logB(t+1,:) + beta_log(t+1,:);
            beta_log(t,i) = logsumexp_vec(tmp);
        end
    end
    loglik = logsumexp_vec(alpha_log(T,:)); 
end

function v = logsumexp_vec(u)
    m = max(u); v = m + log(sum(exp(u - m)));
end
