clear; clc; close all;

% Generate sample data
T = 500;
x = randn(T, 1);
% Switch
true_states = [zeros(100,1); ones(200,1); zeros(100,1); ones(100,1)];  
y = zeros(T, 1);

% True parameters
beta0_true = 1.5;
beta1_true = -0.8;
sigma0_true = 0.5;
sigma1_true = 1.2;

for t = 1:T
    if true_states(t) == 0
        y(t) = beta0_true * x(t) + sigma0_true * randn();
    else
        y(t) = beta1_true * x(t) + sigma1_true * randn();
    end
end

% Estimate model
[EstMdl, states, results] = estimateMarkovSwitching(y, x);

% Compare with true values
fprintf('True vs Estimated Parameters:\n');
fprintf('β₀: %.3f vs %.3f\n', beta0_true, results.beta0);
fprintf('β₁: %.3f vs %.3f\n', beta1_true, results.beta1);
fprintf('σ²₀: %.3f vs %.3f\n', sigma0_true^2, results.sigma2_0);
fprintf('σ²₁: %.3f vs %.3f\n', sigma1_true^2, results.sigma2_1);




function [EstMdl, states, results] = estimateMarkovSwitching(y, x)
    % y: dependent variable (T x 1)
    % x: independent variable (T x 1)
    
    % Create regime switching model with 2 states
    numStates = 2;
    Mdl = msVAR(1, numStates);  % 1 series, 2 states
    
    % Configure model - both intercept and slope switch
    Mdl.Switch = [false true true];  % [constant, AR, variance] switching
    
    % Add exogenous regressor
    Mdl = addPredictors(Mdl, x, 'Switch', true);  % Regressor coefficients switch
    
    % Estimate model
    EstMdl = estimate(Mdl, y);
    
    % Get regime probabilities and states
    [states, logL] = filter(EstMdl, y);
    
    % Extract results
    results = extractResults(EstMdl, states);
    
    % Display results
    displayResults(results);
end

function results = extractResults(EstMdl, states)
    % Extract parameters for each regime
    beta0 = EstMdl.Coeff{1}(2);  % β_0 (regime 0 coefficient)
    beta1 = EstMdl.Coeff{2}(2);  % β_1 (regime 1 coefficient)
    
    sigma2_0 = EstMdl.Covariance{1};  % σ²_0
    sigma2_1 = EstMdl.Covariance{2};  % σ²_1
    
    % Transition probabilities
    P = EstMdl.Transition;
    p00 = P(1,1);  % P(S_t = 0 | S_{t-1} = 0)
    p11 = P(2,2);  % P(S_t = 1 | S_{t-1} = 1)
    
    results.beta0 = beta0;
    results.beta1 = beta1;
    results.sigma2_0 = sigma2_0;
    results.sigma2_1 = sigma2_1;
    results.p00 = p00;
    results.p11 = p11;
    results.states = states;
    results.EstMdl = EstMdl;
end