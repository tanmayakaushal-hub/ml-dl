import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def compute_cost_logistic(X, y, w, b) -> float:
    f_wb = sigmoid(X @ w + b)
    eps = 1e-15
    return float(np.mean(-y * np.log(f_wb + eps) - (1 - y) * np.log(1 - f_wb + eps)))


def compute_gradient_logistic(X, y, w, b):
    m = X.shape[0]
    err = sigmoid(X @ w + b) - y
    dj_dw = (X.T @ err) / m
    dj_db = float(np.sum(err) / m)
    return dj_dw, dj_db


def gradient_descent_logistic(X, y, alpha=0.1, num_iters=10000):
    w = np.zeros(X.shape[1])
    b = 0.0
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient_logistic(X, y, w, b)
        w -= alpha * dj_dw
        b -= alpha * dj_db
        if i % (num_iters // 5) == 0:
            print(f"Iter {i:5d}: Cost = {compute_cost_logistic(X, y, w, b):.4f}")
    return w, b


if __name__ == "__main__":
    X_train = np.array([[0.5, 1.5], [1.0, 1.0], [1.5, 0.5], [3.0, 0.5], [2.0, 2.0], [1.0, 2.5]])
    y_train = np.array([0, 0, 0, 1, 1, 1])

    w, b = gradient_descent_logistic(X_train, y_train, alpha=0.1, num_iters=10000)
    preds = (sigmoid(X_train @ w + b) >= 0.5).astype(int)
    print(f"\nLearned w: {np.round(w, 3)}, b: {b:.3f}")
    print(f"Training Accuracy: {np.mean(preds == y_train) * 100:.1f}%")
