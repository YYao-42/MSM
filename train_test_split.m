function [folds, info] = train_test_split(audio, eeg, modulation, fs, varargin)
% BLOCK_CV3_CONCAT
% 3-fold CV over fixed-length (default 5-min) blocks.
% Assumes the data was pre-trimmed outside the function (e.g., 72 min total).
%
% Inputs
%   audio       [T x d_audio]
%   eeg         [T x d_eeg]
%   modulation  [T x d_mod] or [T x 1]
%   fs          scalar (Hz)
%
% Name-Value (optional)
%   'BlockMinutes'  (default 5)  — block length in minutes
%   'Seed'          (default []) — if set, rng(Seed) and shuffle blocks
%
% Outputs
%   folds(1x3)   — struct array with fields:
%                  .train.audio/.eeg/.modulation, .test.audio/.eeg/.modulation
%                  .train_blocks, .test_blocks
%   info         — struct with bookkeeping:
%                  .samples_per_block, .n_blocks, .block_order, .fold_size,
%                  .block_starts, .block_ends, .fs

    % ---- Parse inputs ----
    p = inputParser;
    addParameter(p, 'BlockMinutes', 5, @(x) isscalar(x) && x > 0);
    addParameter(p, 'Seed', [], @(x) isempty(x) || isscalar(x));
    parse(p, varargin{:});
    block_min = p.Results.BlockMinutes;
    seed      = p.Results.Seed;

    % ---- Basic checks ----
    T = size(audio,1);
    assert(size(eeg,1) == T && size(modulation,1) == T, ...
        'audio, eeg, modulation must share the same number of rows.');

    samples_per_block = round(block_min * 60 * fs);
    n_blocks = floor(T / samples_per_block);
    if n_blocks < 3
        error('Need at least 3 blocks; got %d.', n_blocks);
    end
    if mod(n_blocks,3) ~= 0
        error(['For 3-fold CV, total blocks must be divisible by 3. ', ...
               'Got %d blocks. Trim or pad outside this function.'], n_blocks);
    end

    % ---- Build block ranges ----
    block_starts = (0:n_blocks-1)' * samples_per_block + 1;
    block_ends   = block_starts + samples_per_block - 1;

    % ---- Order blocks (shuffle only if Seed provided) ----
    if ~isempty(seed)
        rng(seed, 'twister');
        block_order = randperm(n_blocks);
    else
        block_order = 1:n_blocks;
    end

    % ---- Fold definition ----
    fold_size = n_blocks / 3;            % # blocks in each test fold (expected 4 when n_blocks=12)
    train_size = n_blocks - fold_size;   % # blocks in train (expected 8)

    % Helper to concatenate selected blocks
    function Xcat = cat_blocks(X, blk_ids)
        if isempty(blk_ids), Xcat = X([],:); return; end
        rows = arrayfun(@(b) block_starts(b):block_ends(b), blk_ids, 'UniformOutput', false);
        rows = horzcat(rows{:});
        rows = rows(:);
        Xcat = X(rows, :);
    end

    folds(1,3) = struct(); % preallocate

    for k = 1:3
        % Contiguous slice (in the possibly shuffled order)
        test_slice = (1:fold_size) + (k-1)*fold_size;     % indices within block_order
        test_blocks = block_order(test_slice);
        train_blocks = setdiff(block_order, test_blocks, 'stable');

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
        'block_order',       block_order, ...
        'block_starts',      block_starts, ...
        'block_ends',        block_ends, ...
        'fs',                fs);

end
