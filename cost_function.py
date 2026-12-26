import numpy as np


def compute_cost(x: np.ndarray, y: np.ndarray, w: float, b: float) -> float:
    m = x.shape[0]
    cost_sum = 0.0
    for i in range(m):
        f_wb = w * x[i] + b
        cost_sum += (f_wb - y[i]) ** 2
    return cost_sum / (2 * m)


if __name__ == "__main__":
    x_train = np.array([1.0, 1.7, 2.0, 2.5, 3.0, 3.2])
    y_train = np.array([250.0, 300.0, 480.0, 430.0, 630.0, 730.0])

    b = 100.0
    print("Evaluating Cost J(w, b=100) across different slopes w:")
    for w in [50, 100, 150, 200, 250]:
        j = compute_cost(x_train, y_train, w, b)
        print(f"  w = {w:3d} -> J(w, b) = {j:10.2f}")
