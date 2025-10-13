function corr_windows = ls_backward(audio_norm, eeg_norm, beta, window_samples)
% Track the correlation on between audio and transformed EEG (works when
% d_audio = 1)
%
% Inputs
%   audio_norm  [T x d_audio] — normalized audio (response) matrix
%   eeg_norm    [T x d_eeg]   — normalized EEG (predictor) matrix
%   beta        [d_audio x d_eeg] — Beta for Attentive state
%   window_samples  — number of samples per window
%
% Output
%   corr: corr per window
    T = size(audio_norm, 1);
    nb_segs = floor(T/window_samples);
    audio_reconstructed = eeg_norm * beta';
    ori_segs = buffer(audio_norm, window_samples);
    rec_segs = buffer(audio_reconstructed, window_samples);
    corr_windows = nan(nb_segs, 1);
    for i = 1:nb_segs
        corr_windows(i) = corr(ori_segs(:,i), rec_segs(:,i));
    end

        
