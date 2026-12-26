import numpy as np


def predict(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return X @ w + b


def compute_cost(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    m = X.shape[0]
    err = (X @ w + b) - y
    return float(np.sum(err ** 2) / (2 * m))


def compute_gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float):
    m = X.shape[0]
    err = (X @ w + b) - y
    dj_dw = (X.T @ err) / m
    dj_db = float(np.sum(err) / m)
    return dj_dw, dj_db


def gradient_descent(X, y, w_in, b_in, alpha, num_iters):
    w = w_in.copy()
    b = b_in
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(X, y, w, b)
        w -= alpha * dj_dw
        b -= alpha * dj_db
        if i % (num_iters // 5) == 0:
            print(f"Iter {i:4d}: Cost = {compute_cost(X, y, w, b):.4f}")
    return w, b


if __name__ == "__main__":
    # Features: [Size (sqft), Bedrooms, Floors, Age]
    X_train = np.array([
        [2104, 5, 1, 45],
        [1416, 3, 2, 40],
        [852,  2, 1, 35],
    ], dtype=float)
    y_train = np.array([460, 232, 178], dtype=float)

    w_init = np.zeros(X_train.shape[1])
    b_init = 0.0
    w_final, b_final = gradient_descent(X_train, y_train, w_init, b_init, alpha=5.0e-7, num_iters=1000)

    print("\nLearned w:", np.round(w_final, 4), "b:", round(b_final, 4))
    preds = predict(X_train, w_final, b_final)
    for i in range(len(y_train)):
        print(f"Prediction: {preds[i]:.2f}, Target: {y_train[i]:.2f}")
