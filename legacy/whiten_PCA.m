function [Z, W, mu] = whiten_PCA(X)
%WHITEN Perform PCA whitening on data matrix X (T x D)
%   X  - data matrix (T samples x D channels)
%   Z  - whitened data
%   W  - whitening matrix (D x D)
%   mu - mean of each channel (1 x D)
    % 1. Compute mean across samples
    mu = mean(X, 1);
    % 2. Center the data
    Xc = X - mu;
    % 3. Compute covariance matrix (D x D)
    % Sigma = cov(Xc, 1);  % use normalization by N, not N-1
    Sigma = lwcov(Xc);
    % 4. Eigenvalue decomposition
    [E, D] = eig(Sigma);
    % 5. Whitening matrix (E * D^(-1/2) * E')
    % W = E * diag(1 ./ sqrt(diag(D) + 1e-10)) * E';
    W = E * diag(1 ./ sqrt(diag(D))) * E';
    % 6. Apply whitening transform
    Z = Xc * W';
end
