import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def compute_cost_linear_reg(X, y, w, b, lambda_=1.0) -> float:
    m = X.shape[0]
    err = (X @ w + b) - y
    cost = np.sum(err ** 2) / (2 * m)
    reg_cost = (lambda_ / (2 * m)) * np.sum(w ** 2)
    return float(cost + reg_cost)


def compute_gradient_linear_reg(X, y, w, b, lambda_=1.0):
    m = X.shape[0]
    err = (X @ w + b) - y
    dj_dw = (X.T @ err) / m + (lambda_ / m) * w
    dj_db = float(np.sum(err) / m)
    return dj_dw, dj_db


def compute_cost_logistic_reg(X, y, w, b, lambda_=1.0) -> float:
    m = X.shape[0]
    f_wb = sigmoid(X @ w + b)
    eps = 1e-15
    cost = np.mean(-y * np.log(f_wb + eps) - (1 - y) * np.log(1 - f_wb + eps))
    reg_cost = (lambda_ / (2 * m)) * np.sum(w ** 2)
    return float(cost + reg_cost)


def compute_gradient_logistic_reg(X, y, w, b, lambda_=1.0):
    m = X.shape[0]
    err = sigmoid(X @ w + b) - y
    dj_dw = (X.T @ err) / m + (lambda_ / m) * w
    dj_db = float(np.sum(err) / m)
    return dj_dw, dj_db


if __name__ == "__main__":
    np.random.seed(1)
    X_tmp = np.random.rand(5, 6)
    y_tmp = np.array([0, 1, 0, 1, 0], dtype=float)
    w_tmp = np.random.rand(6) - 0.5
    b_tmp = 0.5
    lambda_tmp = 0.7

    print("Regularized Linear Cost  :", round(compute_cost_linear_reg(X_tmp, y_tmp, w_tmp, b_tmp, lambda_tmp), 4))
    dj_dw_lin, dj_db_lin = compute_gradient_linear_reg(X_tmp, y_tmp, w_tmp, b_tmp, lambda_tmp)
    print("Regularized Linear dj_db :", round(dj_db_lin, 4), "| dj_dw:", np.round(dj_dw_lin, 3))

    print("\nRegularized Logistic Cost:", round(compute_cost_logistic_reg(X_tmp, y_tmp, w_tmp, b_tmp, lambda_tmp), 4))
    dj_dw_log, dj_db_log = compute_gradient_logistic_reg(X_tmp, y_tmp, w_tmp, b_tmp, lambda_tmp)
    print("Regularized Logistic dj_db:", round(dj_db_log, 4), "| dj_dw:", np.round(dj_dw_log, 3))
