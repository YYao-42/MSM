function [gm, posterior] = gmm_customized(corr_windows)
    % Customized GMM fitting with shared variance via EM algorithm
    % Inputs:
    %   corr_windows : NxM matrix of correlation windows (N samples, M subjects)
    % Outputs:
    %   mu1, mu2 : 1xM vectors of means for the two components (state1 and state2)
    %   sg1, sg2 : 1xM vectors of standard deviations for the two components
    %   p_k       : 2xM matrix of mixture proportions for the two components

    max_iters = 200;
    tol = 1e-6;
    EPS = 1e-8;
    lambda_var = 0.0; 

    nb_subj = size(corr_windows,2);

    mu1 = nan(1, nb_subj); sg1 = nan(1, nb_subj);
    mu2 = nan(1, nb_subj); sg2 = nan(1, nb_subj);
    p_k = nan(2, nb_subj);

    for s = 1:nb_subj
        x = corr_windows(:,s); x = x(:);
        N = numel(x);

    % --- initialization ---
        q = quantile(x,[0.13,0.87]);
        mu = [q(1); q(2)];                    
        v_prior = var(x,1); if ~isfinite(v_prior) || v_prior < EPS, v_prior = 1; end
        sigma2 = max(v_prior, EPS); % shared variance
        pi_k   = [0.5; 0.5];
        prev_ll = -inf;

    % --- EM ---
        for it = 1:max_iters
            % E-step (log space)
            logN1 = -0.5*log(2*pi) - 0.5*log(sigma2) - (x - mu(1)).^2/(2*sigma2);
            logN2 = -0.5*log(2*pi) - 0.5*log(sigma2) - (x - mu(2)).^2/(2*sigma2);
            logW1 = log(max(pi_k(1),EPS)) + logN1;
            logW2 = log(max(pi_k(2),EPS)) + logN2;
            m = max([logW1,logW2],[],2);
            denom = m + log(exp(logW1-m) + exp(logW2-m));
            r1 = exp(logW1 - denom);
            r2 = exp(logW2 - denom);

            % M-step
            N1 = sum(r1); N2 = sum(r2);
            if N1 < 1e-6*N, N1 = 1e-6*N; end
            if N2 < 1e-6*N, N2 = 1e-6*N; end

            pi_k = [N1; N2] / (N1 + N2);
            mu(1) = sum(r1 .* x) / N1;
            mu(2) = sum(r2 .* x) / N2;

            num = sum(r1 .* (x - mu(1)).^2) + sum(r2 .* (x - mu(2)).^2);
            den = (N1 + N2);
            if lambda_var > 0
                sigma2 = (num + lambda_var*v_prior) / (max(den,1) + lambda_var);
            else
                sigma2 = num / max(den,1);
            end
            sigma2 = max(sigma2, EPS);

            % Convergence criterion
            ll = sum(denom);
            if abs(ll - prev_ll) < tol*max(1,abs(prev_ll)), break; end
            prev_ll = ll;

            % (Optional stability) If μ swaps, reorder to ensure mu(1) <= mu(2)
            if mu(1) > mu(2)
                mu = flipud(mu);
                tmp = r1; r1 = r2; r2 = tmp;
                tmp = N1; N1 = N2; N2 = tmp;
                pi_k = flipud(pi_k);
            end
            p_k(:,s) = pi_k;
        end

        % --- final mapping: state1 = component with larger mean ---
        if mu(1) <= mu(2)
            mu2(s) = mu(1);  mu1(s) = mu(2);   % smaller → state2; larger → state1
            p_k(:,s) = flipud(pi_k);
        end
        sg1(s) = sqrt(sigma2);   % shared
        sg2(s) = sqrt(sigma2);

        x = corr_windows(:,s); 
        x = x(:);
    end

    % Mild clipping to avoid extremes
    allsg = [sg1 sg2];
    sg_lo = quantile(allsg(~isnan(allsg)), 0.05);
    sg_hi = quantile(allsg(~isnan(allsg)), 0.95);
    sg1 = min(max(sg1, max(EPS, 0.1*sg_lo)), 10*sg_hi);
    sg2 = min(max(sg2, max(EPS, 0.1*sg_lo)), 10*sg_hi);

    gm = struct('mu', [mu1; mu2], ...
                'Sigma', sigma2, ...
                'ComponentProportion', p_k, ...
                'NumComponents', 2, ...
                'SharedCovariance', true);
    posterior = posterior_custom_gmm(gm, corr_windows);
end


function post = posterior_custom_gmm(gm, x)
    % Compute posterior probabilities for customized GMM
    % Inputs:
    %   gm : GMM structure from gmm_customized
    %   x  : Nx1 vector of data points
    % Outputs:
    %   post : Nx2 matrix of posterior probabilities for each component
    N = size(x,1);
    K = gm.NumComponents;
    sigma2 = gm.Sigma;
    logN = zeros(N,K);
    for k = 1:K
        mu_k = gm.mu(k);
        p_k = gm.ComponentProportion(k);
        logN(:,k) = -0.5*log(2*pi) - 0.5*log(sigma2) - (x - mu_k).^2/(2*sigma2) + log(max(p_k, eps));
    end
    post_1 = 1./(1 + exp(logN(:,2) - logN(:,1)));
    post = [post_1, 1 - post_1];
end
