import numpy as np
from sklearn.linear_model import LogisticRegression


if __name__ == "__main__":
    X = np.array([[0.5, 1.5], [1.0, 1.0], [1.5, 0.5], [3.0, 0.5], [2.0, 2.0], [1.0, 2.5]])
    y = np.array([0, 0, 0, 1, 1, 1])

    lr_model = LogisticRegression()
    lr_model.fit(X, y)

    y_pred = lr_model.predict(X)
    print("Predictions on training set:", y_pred)
    print(f"Accuracy on training set   : {lr_model.score(X, y) * 100:.1f}%")
    print("Learned w:", np.round(lr_model.coef_[0], 3), "b:", round(lr_model.intercept_[0], 3))
