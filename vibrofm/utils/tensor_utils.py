def extract_non_diagonal_matrix(matrix):
    """The off-diagonal elements of the last two dimensions: [..., n, n] -> [b, n, n - 1]."""
    flat = matrix.reshape([-1, matrix.shape[-2], matrix.shape[-1]])
    b, n, _ = flat.shape

    # drop the first element; then every row of n + 1 starts after a diagonal element and ends with the next one
    off_diagonal = flat.flatten(start_dim=1)[:, 1:]
    off_diagonal = off_diagonal.view(b, n - 1, n + 1)[:, :, :-1]
    off_diagonal = off_diagonal.reshape([b, n, n - 1])

    return off_diagonal
