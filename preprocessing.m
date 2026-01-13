function [audio_concat, eeg_concat, modulation_concat, binary_modul, processed_data] = preprocessing(audioTrials, eegTrials, modulations, fs, varargin)
%PROCESS_AUDIO_EEG_DATA Process and concatenate audio and EEG trial data
%
% INPUTS:
%   audioTrials - Cell array where each cell contains audio data for one trial
%   eegTrials   - Cell array where each cell contains EEG data for one trial
%   modulations - Cell array where each cell contains the modulation info 
%   fs - Original sampling frequency
%
% OPTIONAL PARAMETERS (Name-Value pairs):
%   'target_fs'         - Target sampling frequency (default: 8 Hz)
%   'lowpass_freq'      - Low-pass filter frequency (default: 4 Hz)
%   'highpass_freq'     - High-pass filter frequency (default: 0.1 Hz)
%   'trials_to_exclude' - Trial numbers to exclude (default: [1,5])
%   'filter_order'      - Butterworth filter order (default: 4)
%   'show_plots'        - Show visualization plots (default: true)
%   'verbose'           - Display processing messages (default: true)
%
% OUTPUTS:
%   audio_concat    - Concatenated, filtered, and downsampled audio data
%   eeg_concat      - Concatenated, filtered, and downsampled EEG data
%   processed_data  - Structure containing:
%                     .downsampled_audio - Cell array of processed audio trials
%                     .downsampled_eeg   - Cell array of processed EEG trials
%                     .filtered_audio    - Cell array of filtered audio trials
%                     .filtered_eeg      - Cell array of filtered EEG trials
%                     .filter_coeffs     - Filter coefficients [b, a]
%                     .processing_info   - Processing parameters used
%
% EXAMPLE:
%   % Usage
%   [audio_out, eeg_out, data] = process_audio_eeg_data(audioTrials, eegTrials, ...
%       'target_fs', 20, 'trials_to_exclude', [3], 'show_plots', false);

%% Parse input parameters
p = inputParser;
addRequired(p, 'audioTrials', @(x) iscell(x));
addRequired(p, 'eegTrials', @(x) iscell(x));
addRequired(p, 'modulations', @(x) iscell(x));
addRequired(p, 'fs', @(x) isscalar(x) && x > 0);
addParameter(p, 'target_fs', 8, @(x) isscalar(x) && x > 0);
addParameter(p, 'lowpass_freq', 4, @(x) isscalar(x) && x > 0);
addParameter(p, 'highpass_freq', 0.1, @(x) isscalar(x) && x > 0);
addParameter(p, 'trials_to_exclude', [1,5], @(x) ...
    isempty(x) || (isnumeric(x) && isvector(x) && all(x > 0) && all(mod(x,1) == 0)));
addParameter(p, 'filter_order', 4, @(x) isscalar(x) && x > 0);
addParameter(p, 'shift_samples', 0, @(x) isscalar(x) && x >= 0);
addParameter(p, 'show_plots', true, @(x) islogical(x));
addParameter(p, 'verbose', true, @(x) islogical(x));

parse(p, audioTrials, eegTrials, modulations, fs, varargin{:});

% Extract parameters
original_fs = p.Results.fs;
target_fs = p.Results.target_fs;
lowpass_freq = p.Results.lowpass_freq;
highpass_freq = p.Results.highpass_freq;
trials_to_exclude = unique(p.Results.trials_to_exclude(:)');
filter_order = p.Results.filter_order;
shift_samples = p.Results.shift_samples;
show_plots = p.Results.show_plots;
verbose = p.Results.verbose;

%% Validate inputs
if length(audioTrials) ~= length(eegTrials)
    error('audioTrials and eegTrials must have the same number of trials');
end

if target_fs > original_fs
    error('Target sampling frequency must be less than original sampling frequency');
end

if lowpass_freq <= highpass_freq
    error('Low-pass frequency must be greater than high-pass frequency');
end

%% Design Butterworth bandpass filter
if verbose
    fprintf('Designing bandpass filter (%.1f - %.1f Hz)...\n', highpass_freq, lowpass_freq);
end

nyquist = original_fs / 2;
low_norm = highpass_freq / nyquist;
high_norm = lowpass_freq / nyquist;
[b, a] = butter(filter_order, [low_norm high_norm], 'bandpass');

%% Process Audio Data
[filtered_audio, downsampled_audio, kept_idx] = filt_downsample(audioTrials, b, a, original_fs, target_fs, trials_to_exclude, verbose);

%% Process EEG Data
[filtered_eeg, downsampled_eeg, ~] = filt_downsample(eegTrials, b, a, original_fs, target_fs, trials_to_exclude, verbose);

%% Concatenate all trials
if verbose
    fprintf('\nConcatenating trials...\n');
end

% Concatenate data
audio_concat = vertcat(downsampled_audio{:});
eeg_concat = vertcat(downsampled_eeg{:});
nTrials_reduced = length(downsampled_eeg);
modulation_concat = [];
for k = 1:numel(kept_idx)
    trial = kept_idx(k);
    mod_val = modulations{trial};
    % Two supported cases:
    % 1) modulations{trial} is a scalar label for the whole trial -> replicate per sample -> sAAD dataset
    % 2) modulations{trial} is a vector of per-sample labels at original_fs -> downsample -> aAAD dataset
    if isscalar(mod_val)
        % replicate label to match downsampled audio length for this kept trial
        len_ds = size(downsampled_audio{k}, 1);
        downsampled_modu = repmat(mod_val, len_ds, 1);
        aAAD = false;
    else
        % assume a per-sample vector at original_fs; downsample to target_fs
        downsampled_modu = downsample(mod_val(:), original_fs/target_fs);
        aAAD = true;
    end
    modulation_concat = [modulation_concat; downsampled_modu];
end

if aAAD
    binary_modul = (modulation_concat == 0) | (modulation_concat == 1) | (modulation_concat == -1);
else
    binary_modul = modulation_concat;
end

if shift_samples > 0
    % Shift all data by specified number of samples
    audio_concat = circshift(audio_concat, shift_samples);
    eeg_concat = circshift(eeg_concat, shift_samples);
    modulation_concat = circshift(modulation_concat, shift_samples);
    binary_modul = circshift(binary_modul, shift_samples);
end

%% Display results
if verbose
    fprintf('\n=== PROCESSING COMPLETE ===\n');
    fprintf('Original sampling rate: %d Hz\n', original_fs);
    fprintf('Target sampling rate: %d Hz\n', target_fs);
    fprintf('Filter range: %.1f - %.1f Hz\n', highpass_freq, lowpass_freq);
    
    if ~isempty(audio_concat)
        fprintf('\nConcatenated audio data:\n');
        fprintf('  Channels: %d\n', size(audio_concat, 2));
        fprintf('  Total samples: %d\n', size(audio_concat, 1));
        fprintf('  Duration: %.2f seconds\n', size(audio_concat, 2) / target_fs);
    end
    
    if ~isempty(eeg_concat)
        fprintf('\nConcatenated EEG data:\n');
        fprintf('  Channels: %d\n', size(eeg_concat, 2));
        fprintf('  Total samples: %d\n', size(eeg_concat, 1));
        fprintf('  Duration: %.2f seconds\n', size(eeg_concat, 2) / target_fs);
    end
end

%% Create output structure
processed_data = struct();
processed_data.downsampled_audio = downsampled_audio;
processed_data.downsampled_eeg = downsampled_eeg;
processed_data.filtered_audio = filtered_audio;
processed_data.filtered_eeg = filtered_eeg;
processed_data.filter_coeffs = {b, a};
processed_data.processing_info = struct(...
    'original_fs', original_fs, ...
    'target_fs', target_fs, ...
    'lowpass_freq', lowpass_freq, ...
    'highpass_freq', highpass_freq, ...
    'trials_to_exclude', trials_to_exclude, ...
    'filter_order', filter_order, ...
    'shift_samples', shift_samples ...
    );

%% Visualization (optional)
if show_plots && ~isempty(audio_concat) && ~isempty(eeg_concat)
    plot_results(audio_concat, eeg_concat, modulation_concat, binary_modul, target_fs, highpass_freq, lowpass_freq, b, a, original_fs);
end

end

%% Helper functions
function plot_results(audio_concat, eeg_concat, modulation_concat, binary_modul, target_fs, highpass_freq, lowpass_freq, b, a, original_fs)
    % Filter Response
    figure('Name', 'Filter Response');
    freqz(b, a, 1024, original_fs);
    title('Bandpass Filter Response (0.1-4 Hz)');
    
    % Time domain plots
    figure('Name', 'Processed Data - Time Domain');
    
    % Time vector for plotting
    t = (0:size(audio_concat, 1)-1) / target_fs;
    
    subplot(4, 1, 1);
    plot(t, audio_concat(:, 1)); % Plot first audio channel
    title('Processed Audio Data (First Channel)');
    xlabel('Time (s)');
    ylabel('Amplitude');
    grid on;
    
    subplot(4, 1, 2);
    plot(t, eeg_concat(:, 1)); % Plot first EEG channel
    title('Processed EEG Data (First Channel)');
    xlabel('Time (s)');
    ylabel('Amplitude');
    grid on;

    subplot(4, 1, 3);
    plot(t, modulation_concat(:)); %
    title('Modulation info');
    xlabel('Time (s)');
    ylabel('Amplitude');
    grid on;
    
    subplot(4, 1, 4);
    plot(t, binary_modul(:)); %
    title('Binary modulation info');
    xlabel('Time (s)');
    ylabel('Amplitude');
    grid on;

    % Frequency domain analysis - Power Spectral Density
    figure('Name', 'Power Spectral Density - Filtered Data');
    
    % Parameters for PSD estimation
    nfft = 2048;  % FFT length
    window_length = min(nfft, size(audio_concat, 1));
    overlap = round(window_length * 0.5);  % 50% overlap
    
    % Audio PSD
    subplot(1, 2, 1);
    [pxx_audio, f_audio] = pwelch(audio_concat(:, 1), window_length, overlap, nfft, target_fs);
    semilogy(f_audio, pxx_audio);
    title('Audio PSD (Filtered & Downsampled)');
    xlabel('Frequency (Hz)');
    ylabel('Power/Frequency (dB/Hz)');
    xlim([0, target_fs/2]);
    grid on;
    % Mark filter boundaries
    hold on;
    xline(highpass_freq, 'r--', '0.1 Hz', 'LineWidth', 1);
    xline(lowpass_freq, 'r--', '4 Hz', 'LineWidth', 1);
    hold off;
    
    % EEG PSD
    subplot(1, 2, 2);
    [pxx_eeg, f_eeg] = pwelch(eeg_concat(:, 1), window_length, overlap, nfft, target_fs);
    semilogy(f_eeg, pxx_eeg);
    title('EEG PSD (Filtered & Downsampled)');
    xlabel('Frequency (Hz)');
    ylabel('Power/Frequency (dB/Hz)');
    xlim([0, target_fs/2]);
    grid on;
    % Mark filter boundaries
    hold on;
    xline(highpass_freq, 'r--', '0.1 Hz', 'LineWidth', 1);
    xline(lowpass_freq, 'r--', '4 Hz', 'LineWidth', 1);
    hold off;
    
end

function [filtered, downsampled, kept_idx] = filt_downsample(dataTrials, b, a, original_fs, target_fs, trials_to_exclude, verbose)
    nTrials = length(dataTrials);
    % Determine which trials to keep (and preserve original order)
    all_idx  = 1:nTrials;
    kept_idx = setdiff(all_idx, trials_to_exclude, 'stable');

    % Preallocate outputs as compact cell arrays (only kept trials)
    filtered     = cell(1, numel(kept_idx));
    downsampled  = cell(1, numel(kept_idx));

    % Process each trial
    for k = 1:numel(kept_idx)
        trial = kept_idx(k);
        current = dataTrials{trial};
        % Apply bandpass filter to each channel
        filtered{k} = zeros(size(current));
        for ch = 1:size(current, 2)
            filtered{k}(:, ch) = filtfilt(b, a, current(:, ch));
        end
        % Downsample to target frequency
        downsample_factor = original_fs / target_fs;
        downsampled{k} = downsample(filtered{k}, downsample_factor);
        
        if verbose
            fprintf('Processed data trial %d: %d channels, %d -> %d samples\n', ...
                trial, size(current, 2), size(current, 1), size(downsampled{k}, 1));
        end
    end
end

