function [EstMdl, ss, logL, tCPU] = msm_selective(audio, eeg, beta_att, beta_unatt, transMat, ar_order)
% RUN_MSVAR  Fit a 2-state Markov-switching VAR(0) with exogenous regressors (X)
%            using user-provided Beta initialization for state 1 (and optional state 2).
%
% Inputs
%   audio           [T x 2d_audio]      — normalized audio (response) matrices, containing audio1 and audio2 
%   eeg             [T x d_eeg]         — normalized EEG (predictor) matrix
%   beta_att      [d_eeg x d_audio]   — initial Beta for State 1 ("Att_1")
%   beta_unatt      [d_eeg x d_audio]   — (optional) initial Beta for State 2 ("Att_2")
%   transMat        [2 x 2]             — (optional) DTMC transition matrix
%                                          default: [0.999 0.001; 0.001 0.999]
%   ar_order        [1 x 1]             — (optional) autoregressive order
%                                          default: 0
%
% Outputs
%   EstMdl, ss, logL, tCPU, Mdl, Mdl0 — as in your script.

    % ------- Basic checks -------
    if size(audio,1) ~= size(eeg, 1)
        error('audio and eeg must have the same number of rows (time points).');
    end
    d_audio = size(audio, 2) / 2;
    d_eeg   = size(eeg, 2);

    if ~isequal(size(beta_att), [d_audio, d_eeg])
        error('beta1_init must be size [%d x %d].', d_audio, d_eeg);
    end

    if ~isequal(size(beta_unatt), [d_audio, d_eeg])
        error('beta2_init must be size [%d x %d].', d_audio, d_eeg);
    end
    
    beta1_init = [beta_att; beta_unatt];
    beta2_init = [beta_unatt; beta_att];
    Sigma0 = lwcov(audio);
    Sigma01 = Sigma0;
    Sigma02 = Sigma0;
%     [Sigma01, Sigma02] = give_init_Sigma(audio, eeg, beta1_init, beta2_init);

    if nargin < 5 || isempty(transMat)
        transMat = [0.99 0.01; 0.01 0.99];
    end

    if nargin < 6 || isempty(ar_order)
        ar_order = 0;
    end

    % ------- State names -------
    statenames = ["Att1", "Att2"];

    % ------- Model skeleton (unknowns as NaN) -------
    mdl1 = varm(d_audio*2, ar_order);  
    mdl1.Beta = NaN(d_audio*2, d_eeg);  
%     mdl1.Beta = beta1_init;
    mdl1.Covariance = Sigma01;
    mdl1.Description = statenames(1);
    mdl2 = varm(d_audio*2, ar_order);  
    mdl2.Beta = NaN(d_audio*2, d_eeg);  
%     mdl2.Beta = beta2_init;
    mdl2.Covariance = Sigma02;
    mdl2.Description = statenames(2);
    submdl = [mdl1 mdl2];

    % DTMC and msVAR spec
    mc  = dtmc(transMat, StateNames=statenames);
    Mdl = msVAR(mc, submdl);

    % ------- Initial values -------

    mdl01 = varm('Constant', zeros(d_audio*2, 1), 'Covariance', Sigma01);
    mdl01.Beta = beta1_init;
    if ar_order > 0
        for p = 1:ar_order
            mdl01.AR{p} = eye(d_audio*2) * 1e-4; % simple initialization
        end
    end
    mdl02 = varm('Constant', zeros(d_audio*2, 1), 'Covariance', Sigma02);
    mdl02.Beta = beta2_init;
    if ar_order > 0
        for p = 1:ar_order
            mdl02.AR{p} = eye(d_eeg) * 0.5 / ar_order; % simple initialization
        end
    end

    submdl0 = [mdl01 mdl02];
    Mdl0    = msVAR(mc, submdl0);

    % ------- Estimate -------
    tStart = cputime;
    [EstMdl, ss, logL] = estimate(Mdl, Mdl0, audio, 'X', eeg);
    tCPU = cputime - tStart;
end

function [Sigma_1_init, Sigma_2_init] = give_init_Sigma(audio, eeg, beta_1_init, beta_2_init)
    % Compute initial Sigma for each state based on residuals
    res_1 = ls_residual(audio, eeg, beta_1_init);
    res_2 = ls_residual(audio, eeg, beta_2_init);
    res_all = [res_1; res_2];
    options = statset('MaxIter', 1000);
    gm = fitgmdist(res_all, 3, 'RegularizationValue', 1e-6, 'Replicates', 5, 'Options', options);
    % Assign components to states based on variance: State 1 = lower variance at (1,1), State 2 = lower variance at (2,2), 3rd component = overall high variance
    [~, idx] = sort(squeeze(gm.Sigma(1,1,:)));
    Sigma_2_init = squeeze(gm.Sigma(:,:,idx(1)));
    Sigma_1_init = squeeze(gm.Sigma(:,:,idx(2)));
end
    
function res_segs = ls_residual(audio, eeg, beta)
    audio_reconstructed = eeg * beta';
    res_segs = audio - audio_reconstructed;
end