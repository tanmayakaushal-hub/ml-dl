import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDRegressor, LinearRegression


if __name__ == "__main__":
    X_train = np.array([
        [2104, 5, 1, 45],
        [1416, 3, 2, 40],
        [852,  2, 1, 35],
        [1600, 3, 2, 20],
        [2400, 4, 2, 15],
        [1950, 4, 1, 25],
    ], dtype=float)
    y_train = np.array([460, 232, 178, 315, 540, 410], dtype=float)

    # 1. Iterative Gradient Descent via SGDRegressor (requires feature scaling)
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X_train)

    sgdr = SGDRegressor(max_iter=5000, tol=1e-6, random_state=42)
    sgdr.fit(X_norm, y_train)
    print(f"SGDRegressor (iterations={sgdr.n_iter_}):")
    print("  w:", np.round(sgdr.coef_, 2), "b:", round(sgdr.intercept_[0], 2))
    print("  Predictions:", np.round(sgdr.predict(X_norm), 1))

    # 2. Closed-form Normal Equation via LinearRegression (no scaling required)
    lin_reg = LinearRegression()
    lin_reg.fit(X_train, y_train)
    print("\nLinearRegression (Closed-form):")
    print("  w:", np.round(lin_reg.coef_, 4), "b:", round(lin_reg.intercept_, 2))
    print("  Predictions:", np.round(lin_reg.predict(X_train), 1))
