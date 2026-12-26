import math
import numpy as np


def compute_cost(x: np.ndarray, y: np.ndarray, w: float, b: float) -> float:
    m = x.shape[0]
    return float(np.sum(((w * x + b) - y) ** 2) / (2 * m))


def compute_gradient(x: np.ndarray, y: np.ndarray, w: float, b: float):
    m = x.shape[0]
    dj_dw = 0.0
    dj_db = 0.0
    for i in range(m):
        err = (w * x[i] + b) - y[i]
        dj_dw += err * x[i]
        dj_db += err
    return dj_dw / m, dj_db / m


def gradient_descent(x, y, w_in, b_in, alpha, num_iters):
    w, b = w_in, b_in
    J_history = []

    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(x, y, w, b)
        w -= alpha * dj_dw
        b -= alpha * dj_db

        if i < 100000:
            J_history.append(compute_cost(x, y, w, b))

        if i % math.ceil(num_iters / 10) == 0:
            print(f"Iteration {i:5d}: Cost {J_history[-1]:0.4e} | w: {w:0.3f}, b: {b:0.3f}")

    return w, b, J_history


if __name__ == "__main__":
    x_train = np.array([1.0, 2.0])
    y_train = np.array([300.0, 500.0])

    w_final, b_final, _ = gradient_descent(
        x_train, y_train, w_in=0.0, b_in=0.0, alpha=1e-2, num_iters=10000
    )
    print(f"\nConverged parameters: w = {w_final:.4f}, b = {b_final:.4f}")
    print(f"1000 sqft house prediction: ${w_final * 1.0 + b_final:.1f}k")
    print(f"2000 sqft house prediction: ${w_final * 2.0 + b_final:.1f}k")
