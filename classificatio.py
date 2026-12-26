import numpy as np


def sigmoid(z):
    """Computes the sigmoid of scalar or NumPy array z."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


if __name__ == "__main__":
    z_values = np.array([-10, -2, -1, 0, 1, 2, 10], dtype=float)
    g_values = sigmoid(z_values)

    print(f"{'z':>6} | {'sigmoid(z)':>10}")
    print("-" * 20)
    for z, g in zip(z_values, g_values):
        print(f"{z:6.1f} | {g:10.6f}")
