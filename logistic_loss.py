import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def compute_cost_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    m = X.shape[0]
    f_wb = sigmoid(X @ w + b)
    eps = 1e-15
    loss = -y * np.log(f_wb + eps) - (1 - y) * np.log(1 - f_wb + eps)
    return float(np.sum(loss) / m)


if __name__ == "__main__":
    X_train = np.array([[0.5, 1.5], [1.0, 1.0], [1.5, 0.5], [3.0, 0.5], [2.0, 2.0], [1.0, 2.5]])
    y_train = np.array([0, 0, 0, 1, 1, 1])

    w = np.array([1.0, 1.0])
    print("Cost for b = -3 (good boundary):", round(compute_cost_logistic(X_train, y_train, w, b=-3.0), 4))
    print("Cost for b = -4 (shifted)      :", round(compute_cost_logistic(X_train, y_train, w, b=-4.0), 4))
