clear; clc; close all

data_dir = 'C:\Users\yyao\Documents\Experiments\data\Davina_study1';
filename = 'dataSubject7.mat';
filepath = fullfile(data_dir, filename);
load(filepath);

[audio_concat, eeg_concat, modulation_concat, ~] = preprocessing(audioTrials, eegTrials, modulations, fs);
audio_l = 9;
audio_offset = 1;
audio_hankel = hankelize(audio_concat, audio_l, audio_offset);
audio_norm = zscore(audio_hankel, 0, 'all');
d_audio = size(audio_norm, 2);
eeg_l = 1;
eeg_offset = 0;
eeg_hankel = hankelize(eeg_concat, eeg_l, eeg_offset);
eeg_norm = zscore(eeg_hankel, 0, 'all');
d_eeg = size(eeg_norm, 2);


%% Markov Switching model
statenames = ["Attentive", "Distracted"]; 

mdl1 = varm(d_eeg, 0);
mdl1.Beta = NaN(d_eeg, d_audio);
mdl1.Description = statenames(1);

mdl2 = varm(d_eeg, 0);
mdl2.Beta = NaN(d_eeg, d_audio);
mdl2.Description = statenames(2);
submdl = [mdl1 mdl2];

% Create a two-state discrete-time Markov chain. Specify an unknown transition matrix.
mc = dtmc([NaN NaN; NaN NaN], StateNames=statenames);
Mdl = msVAR(mc, submdl);

% Model containing initial values
Sigma0 = cov(eeg_norm);
mdl01 = varm('Constant', zeros(d_eeg, 1), 'Covariance', Sigma0);
mdl01.Beta = eeg_norm(modulation_concat,:).' * pinv(audio_norm(modulation_concat,:)).';
mdl02 = varm('Constant', zeros(d_eeg, 1), 'Covariance', 2*Sigma0);
mdl02.Beta = zeros(d_eeg, d_audio);
submdl0 = [mdl01 mdl02];
mc0 = dtmc([0.8 0.2; 0.2 0.8], StateNames=statenames);
Mdl0 = msVAR(mc0, submdl0);

tStart = cputime;
[EstMdl, ss, logL, ~]  = estimate(Mdl, Mdl0, eeg_norm(2800*8:3400*8-1,:), 'X', audio_norm(2800*8:3400*8-1,:));
tEnd = cputime - tStart;

