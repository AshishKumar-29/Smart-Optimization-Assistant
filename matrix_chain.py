
def matrix_chain_multiplication(dimensions):

    n = len(dimensions) - 1

    # Create DP table
    dp = [[0 for _ in range(n + 1)] for _ in range(n + 1)]

    # Store optimal split positions
    split = [[0 for _ in range(n + 1)] for _ in range(n + 1)]

    # Fill DP table
    for length in range(2, n + 1):

        for i in range(1, n - length + 2):

            j = i + length - 1
            dp[i][j] = float('inf')

            for k in range(i, j):

                cost = (
                    dp[i][k]
                    + dp[k + 1][j]
                    + dimensions[i - 1] * dimensions[k] * dimensions[j]
                )

                if cost < dp[i][j]:
                    dp[i][j] = cost
                    split[i][j] = k

    # Generate optimal parenthesization
    def get_order(i, j):

        if i == j:
            return f"A{i}"

        k = split[i][j]

        left = get_order(i, k)
        right = get_order(k + 1, j)

        return f"({left} x {right})"

    return {
        "minimum_cost": dp[1][n],
        "optimal_order": get_order(1, n),
        "table": dp,
        "split_table": split
    }
