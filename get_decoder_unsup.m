function decoder = get_decoder_unsup(audio, eeg, n_iter, update_window_length)
% Get decoder in unsupervised way using iterative label prediction and decoder retraining

    % Check that size(audio, 2) == 2
    d_audio = size(audio, 2);
    if d_audio ~= 2
        error('audio must have exactly 2 columns (2 audio streams).');
    end

    % Trim data to be divisible by update_window_length
    T = size(audio, 1);
    num_windows = floor(T / update_window_length);
    T_trimmed = num_windows * update_window_length;
    audio = audio(1:T_trimmed, :);
    eeg = eeg(1:T_trimmed, :);

    audio_sum = sum(audio, 2);
    decoder = train_decoder(audio_sum, eeg);

    for iter = 1:n_iter
        % Predict labels on audio and eeg using current decoder
        labels = predict_labels(audio, eeg, decoder, update_window_length);

        % Select attended audio streams based on predicted labels
        audio_att = select_audio_streams(audio, labels, update_window_length);

        % Retrain decoder using selected attended audio streams
        decoder = train_decoder(audio_att, eeg);
    end
end

function trials = into_trials(data, nb_samples)
    % Split data into trials of nb_samples
    num_trials = floor(size(data, 1) / nb_samples);
    trials = cell(1, num_trials);
    for i = 1:num_trials
        trials{i} = data((i-1)*nb_samples + 1 : i*nb_samples, :);
    end
end

function decoder = train_decoder(audio, eeg)
    d_audio = size(audio, 2);
    d_eeg   = size(eeg, 2);
    joint_cov_ae = cov([audio eeg]);
    cov_ae = joint_cov_ae(1:d_audio, d_audio+1:d_audio+d_eeg);
    cov_ee = lwcov(eeg);
    decoder = cov_ae/(cov_ee);
end

function labels = predict_labels(audio, eeg, decoder, window_samples)
    corr_windows_1 = ls_backward(audio(:,1), eeg, decoder, window_samples, 'fisherz', false);
    corr_windows_2 = ls_backward(audio(:,2), eeg, decoder, window_samples, 'fisherz', false);
    % Give label 1 if corr_windows_1 > corr_windows_2, else label 2
    num_windows = length(corr_windows_1);
    labels = zeros(1, num_windows);
    for w = 1:num_windows
        if corr_windows_1(w) > corr_windows_2(w)
            labels(w) = 1;
        else
            labels(w) = 2;
        end
    end
end

function audio_att = select_audio_streams(audio, labels, window_samples)
    % Select attended audio streams based on labels
    num_windows = length(labels);
    audio_att = zeros(num_windows * window_samples, 1);
    for i = 1:num_windows
        idx_start = (i-1)*window_samples + 1;
        idx_end = i*window_samples;
        if labels(i) == 1
            audio_att(idx_start:idx_end) = audio(idx_start:idx_end, 1);
        else
            audio_att(idx_start:idx_end) = audio(idx_start:idx_end, 2);
        end
    end
end