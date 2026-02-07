function [folds, info] = train_test_split(audio, eeg, modulation, fs, varargin)
% BLOCK_CV_CONCAT
% Flexible k-fold CV over fixed-length blocks with optional training sub-sampling.
%
% Inputs
%   audio       [T x d_audio]
%   eeg         [T x d_eeg]
%   modulation  [T x d_mod] or [T x 1]
%   fs          scalar (Hz)
%
% Name-Value (optional)
%   'BlockMinutes'      (default 5)  — block length in minutes
%   'Seed'              (default []) — if set, rng(Seed) for shuffle and sampling
%   'NbFolds'           (default 3)  — number of CV folds (k)
%   'TrainBlocksToKeep' (default []) — if set, randomly keep only N blocks for training

    % ---- Parse inputs ----
    p = inputParser;
    addParameter(p, 'BlockMinutes', 5, @(x) isscalar(x) && x > 0);
    addParameter(p, 'Seed', [], @(x) isempty(x) || isscalar(x));
    addParameter(p, 'NbFolds', 3, @(x) isscalar(x) && x >= 2);
    addParameter(p, 'TrainBlocksToKeep', [], @(x) isempty(x) || (isscalar(x) && x > 0));
    parse(p, varargin{:});
    
    block_min = p.Results.BlockMinutes;
    seed      = p.Results.Seed;
    k_folds   = p.Results.NbFolds;
    n_keep    = p.Results.TrainBlocksToKeep;

    % ---- Basic checks ----
    T = size(audio,1);
    assert(size(eeg,1) == T && size(modulation,1) == T, ...
        'audio, eeg, modulation must share the same number of rows.');

    samples_per_block = round(block_min * 60 * fs);
    n_blocks = floor(T / samples_per_block);
    
    if n_blocks < k_folds
        error('Need at least %d blocks; got %d.', k_folds, n_blocks);
    end
    if mod(n_blocks, k_folds) ~= 0
        error(['Total blocks must be divisible by NbFolds (%d). ', ...
               'Got %d blocks.'], k_folds, n_blocks);
    end

    % ---- Build block ranges ----
    block_starts = (0:n_blocks-1)' * samples_per_block + 1;
    block_ends   = block_starts + samples_per_block - 1;

    % ---- Order blocks ----
    if ~isempty(seed)
        rng(seed, 'twister');
        block_order = randperm(n_blocks);
    else
        block_order = 1:n_blocks;
    end

    % ---- Fold definition ----
    fold_size = n_blocks / k_folds; 

    % Helper to concatenate selected blocks
    function Xcat = cat_blocks(X, blk_ids)
        if isempty(blk_ids), Xcat = X([],:); return; end
        rows = arrayfun(@(b) block_starts(b):block_ends(b), blk_ids, 'UniformOutput', false);
        rows = horzcat(rows{:});
        rows = rows(:);
        Xcat = X(rows, :);
    end

    folds(1, k_folds) = struct(); 

    for k = 1:k_folds
        % Define test set for this fold
        test_slice = (1:fold_size) + (k-1)*fold_size;
        test_blocks = block_order(test_slice);
        
        % Potential training blocks (all blocks NOT in test)
        all_train_blocks = setdiff(block_order, test_blocks, 'stable');
        
        % ---- Sub-sampling logic ----
        if ~isempty(n_keep)
            if n_keep > numel(all_train_blocks)
                warning('TrainBlocksToKeep (%d) exceeds available blocks (%d). Using all.', ...
                    n_keep, numel(all_train_blocks));
                train_blocks = all_train_blocks;
            else
                % Randomly sample from the available training blocks
                % idx = randperm(numel(all_train_blocks), n_keep);
                % train_blocks = all_train_blocks(idx);
                train_blocks = all_train_blocks(1:n_keep);
            end
        else
            train_blocks = all_train_blocks;
        end

        % Concatenate
        folds(k).train.audio      = cat_blocks(audio, train_blocks);
        folds(k).train.eeg        = cat_blocks(eeg,   train_blocks);
        folds(k).train.modulation = cat_blocks(modulation,   train_blocks);

        folds(k).test.audio       = cat_blocks(audio, test_blocks);
        folds(k).test.eeg         = cat_blocks(eeg,   test_blocks);
        folds(k).test.modulation  = cat_blocks(modulation,   test_blocks);

        folds(k).train_blocks = train_blocks;
        folds(k).test_blocks  = test_blocks;
    end

    % ---- Info ----
    info = struct( ...
        'samples_per_block', samples_per_block, ...
        'n_blocks',          n_blocks, ...
        'fold_size',         fold_size, ...
        'nb_folds',          k_folds, ...
        'train_kept_n',      n_keep, ...
        'block_order',       block_order, ...
        'block_starts',      block_starts, ...
        'block_ends',        block_ends, ...
        'fs',                fs);
end