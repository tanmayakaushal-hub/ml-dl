import numpy as np


def zscore_normalize_features(X: np.ndarray):
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    X_norm = (X - mu) / sigma
    return X_norm, mu, sigma


def run_gradient_descent(X, y, alpha, num_iters):
    m, n = X.shape
    w = np.zeros(n)
    b = 0.0
    for _ in range(num_iters):
        err = (X @ w + b) - y
        w -= alpha * (X.T @ err) / m
        b -= alpha * np.sum(err) / m
    final_cost = float(np.sum(((X @ w + b) - y) ** 2) / (2 * m))
    return w, b, final_cost


if __name__ == "__main__":
    # Features with very different scales: [Size (sqft), Bedrooms, Floors, Age]
    X_train = np.array([
        [2104, 5, 1, 45],
        [1416, 3, 2, 40],
        [852,  2, 1, 35],
        [1600, 3, 2, 20],
        [2400, 4, 2, 15],
        [1950, 4, 1, 25],
    ], dtype=float)
    y_train = np.array([460, 232, 178, 315, 540, 410], dtype=float)

    # Without scaling (must use tiny alpha)
    _, _, cost_unscaled = run_gradient_descent(X_train, y_train, alpha=1e-7, num_iters=1000)
    print(f"Unscaled (alpha=1e-7, 1000 iters)   -> Final Cost: {cost_unscaled:.4f}")

    # With Z-score normalization (can use alpha=0.1)
    X_norm, mu, sigma = zscore_normalize_features(X_train)
    w_norm, b_norm, cost_scaled = run_gradient_descent(X_norm, y_train, alpha=0.1, num_iters=1000)
    print(f"Z-score Scaled (alpha=0.1, 1000 it) -> Final Cost: {cost_scaled:.4f}")

    # Predicting on a new house requires normalizing with the SAME mu and sigma
    x_new = np.array([1200, 3, 1, 40], dtype=float)
    x_new_norm = (x_new - mu) / sigma
    pred_price = x_new_norm @ w_norm + b_norm
    print(f"Predicted price for [1200 sqft, 3 bed, 1 floor, 40 yrs]: ${pred_price:.1f}k")
