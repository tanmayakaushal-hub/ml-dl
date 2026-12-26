import numpy as np


def compute_model_output(x: np.ndarray, w: float, b: float) -> np.ndarray:
    """Computes the prediction of a linear model for all m examples."""
    m = x.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w * x[i] + b
    return f_wb


if __name__ == "__main__":
    # x_train: house size in 1000 sq ft; y_train: price in $1000s
    x_train = np.array([1.0, 2.0])
    y_train = np.array([300.0, 500.0])

    print(f"Number of training examples (m): {len(x_train)}")

    w = 200.0
    b = 100.0
    predictions = compute_model_output(x_train, w, b)

    for i in range(len(x_train)):
        print(f"x[{i}] = {x_train[i]:.1f} -> Predicted: {predictions[i]:.1f}, Actual: {y_train[i]:.1f}")

    # Predict price for a 1200 sq ft house
    x_i = 1.2
    cost_1200sqft = w * x_i + b
    print(f"Predicted price for 1200 sq ft house: ${cost_1200sqft:.0f} thousand")
