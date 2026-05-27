function [EstMdl, ss, logL, tCPU, numIter] = msm_backward(audio_norm, eeg_norm, beta1_init, beta2_init, transMat, ar_order)
% RUN_MSVAR  Fit a 2-state Markov-switching VAR(0) with exogenous regressors (X)
%            using user-provided Beta initialization for state 1 (and optional state 2).
%
% Inputs
%   audio_norm  [T x d_audio] — normalized audio (response) matrix
%   eeg_norm    [T x d_eeg]   — normalized EEG (predictor) matrix
%   beta1_init  [d_audio x d_eeg] — initial Beta for State 1 ("Attentive")
%   beta2_init  [d_audio x d_eeg] — (optional) initial Beta for State 2 ("Distracted")
%   transMat    [2 x 2]       — (optional) DTMC transition matrix
%                               default: [0.9999 0.0001; 0.0001 0.9999]
%   ar_order    [1 x 1]       — (optional) autoregressive order
%                               default: 0
%
% Outputs
%   EstMdl, ss, logL, tCPU, Mdl, Mdl0 — as in your script.

    % ------- Basic checks -------
    if size(audio_norm,1) ~= size(eeg_norm,1)
        error('audio_norm and eeg_norm must have the same number of rows (time points).');
    end
    d_audio = size(audio_norm,2);
    d_eeg   = size(eeg_norm,2);

    if ~isequal(size(beta1_init), [d_audio, d_eeg])
        error('beta1_init must be size [%d x %d].', d_audio, d_eeg);
    end

    if nargin < 4 || isempty(beta2_init)
        beta2_init = zeros(d_audio, d_eeg);
    elseif ~isequal(size(beta2_init), [d_audio, d_eeg])
        error('beta2_init must be size [%d x %d].', d_audio, d_eeg);
    end

    if nargin < 5 || isempty(transMat)
        transMat = [0.9999 0.0001; 0.0001 0.9999];
    end

    if nargin < 6 || isempty(ar_order)
        ar_order = 0;
    end

    % ------- State names -------
    statenames = ["Attentive","Distracted"];

    % ------- Model skeleton (unknowns as NaN) -------
    mdl1 = varm(d_audio, ar_order);  mdl1.Beta = NaN(d_audio, d_eeg);  mdl1.Description = statenames(1);
    mdl2 = varm(d_audio, ar_order);  mdl2.Beta = NaN(d_audio, d_eeg);  mdl2.Description = statenames(2);
    submdl = [mdl1 mdl2];

    % DTMC and msVAR spec
    mc  = dtmc(transMat, StateNames=statenames);
    Mdl = msVAR(mc, submdl);

    % ------- Initial values -------
    Sigma0 = cov(audio_norm);
    mdl01 = varm('Constant', zeros(d_audio, 1), 'Covariance', Sigma0);
    mdl01.Beta = beta1_init;
    if ar_order > 0
        for p = 1:ar_order
            mdl01.AR{p} = eye(d_audio) * 1e-4; % simple initialization
        end
    end

    mdl02 = varm('Constant', zeros(d_audio, 1), 'Covariance', Sigma0);
    mdl02.Beta = beta2_init;
    if ar_order > 0
        for p = 1:ar_order
            mdl02.AR{p} = eye(d_audio) * 0.5 / ar_order; % simple initialization
        end
    end

    submdl0 = [mdl01 mdl02];
    Mdl0    = msVAR(mc, submdl0);

    % ------- Estimate -------
    figs_before = findall(groot, 'Type', 'figure');
    tStart = cputime;
    [EstMdl, ss, logL] = estimate(Mdl, Mdl0, audio_norm, 'X', eeg_norm, 'IterationPlot', true);
    tCPU = cputime - tStart;

    % Recover EM iteration count from the IterationPlot figure, then close it
    numIter = NaN;
    new_figs = setdiff(findall(groot, 'Type', 'figure'), figs_before);
    if ~isempty(new_figs)
        lines = findall(new_figs(end), 'Type', 'line');
        if ~isempty(lines)
            numIter = numel(get(lines(1), 'XData'));
        end
        close(new_figs);
    end
end
