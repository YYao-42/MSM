function mtx_hankel = hankelize(mtx, l, offset)

if isvector(mtx)
    mtx = mtx(:);
end

[~, N] = size(mtx);

if offset ~= 0
    zero_mtx = zeros(offset, N);
    mtx = [mtx; zero_mtx];
end

toeplitz_matrices = cell(1, N);

for col = 1:N
    current_column = mtx(:, col);
    r = [current_column(1), zeros(1, l-1)];
    toeplitz_matrice = toeplitz(current_column, r);
    if offset ~= 0
        toeplitz_matrice = toeplitz_matrice(offset+1:end,:);
    end
    toeplitz_matrices{col} = toeplitz_matrice;
end

mtx_hankel = cat(2, toeplitz_matrices{:});

end

