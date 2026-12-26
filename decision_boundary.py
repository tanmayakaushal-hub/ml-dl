import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


if __name__ == "__main__":
    #  z = x0 + x1 - 3 = 0  =>  x1 = 3 - x0
    w = np.array([1.0, 1.0])
    b = -3.0

    X = np.array([[0.5, 1.5], [1.0, 1.0], [1.5, 0.5], [3.0, 0.5], [2.0, 2.0], [1.0, 2.5]])
    y = np.array([0, 0, 0, 1, 1, 1])

    z = X @ w + b
    probs = sigmoid(z)
    preds = (probs >= 0.5).astype(int)

    for i in range(len(X)):
        print(f"Point {X[i]} -> z={z[i]:+.1f}, P(y=1)={probs[i]:.3f}, Pred={preds[i]}, True={y[i]}")
