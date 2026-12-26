import numpy as np


def zscore_normalize(X: np.ndarray):
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    return (X - mu) / sigma, mu, sigma


def train_gd(X, y, alpha=0.1, num_iters=5000):
    m, n = X.shape
    w = np.zeros(n)
    b = 0.0
    for _ in range(num_iters):
        err = (X @ w + b) - y
        w -= alpha * (X.T @ err) / m
        b -= alpha * np.sum(err) / m
    return w, b


if __name__ == "__main__":
    # Non-linear target: y = 1 + x^2
    x = np.arange(0, 20, 1, dtype=float)
    y = 1 + x ** 2

    # Engineer polynomial features: [x, x^2, x^3]
    X_poly = np.c_[x, x ** 2, x ** 3]
    X_norm, mu, sigma = zscore_normalize(X_poly)

    w, b = train_gd(X_norm, y, alpha=0.1, num_iters=10000)
    preds = X_norm @ w + b
    mse = np.mean((preds - y) ** 2)

    print("Learned weights on normalized [x, x^2, x^3]:", np.round(w, 2))
    print(f"Intercept b: {b:.2f} | Final MSE: {mse:.6f}")
    print("Notice how the x^2 weight dominates while x and x^3 shrink toward 0!")
