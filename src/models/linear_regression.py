"""
Enhanced Linear Regression Model
================================
Improved version using Ridge Regularization for better stability and accuracy.

Benefits:
✔ Reduces overfitting
✔ Improves generalization
✔ More stable weights
"""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


class LinearRegressionModel:
    """Enhanced linear regression model using Ridge regularization."""
    
    def __init__(self, alpha=1.0, normalize=False):
        """
        Initialize model.
        
        Args:
            alpha: Regularization strength
            normalize: Whether to scale features
        """
        self.model = Ridge(alpha=alpha)
        self.scaler = StandardScaler() if normalize else None
        
        self.weights = None
        self.intercept = None
        self.is_fitted = False

    # ------------------------------------------------
    # TRAIN MODEL
    # ------------------------------------------------
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):

        if self.scaler:
            X_train = self.scaler.fit_transform(X_train)

        self.model.fit(X_train, y_train)

        self.weights = self.model.coef_
        self.intercept = self.model.intercept_
        self.is_fitted = True

        print("✅ Linear Regression (Ridge) fitted")
        print(f"   Weights: {np.round(self.weights, 4)}")
        print(f"   Intercept: {self.intercept:.4f}")

    # ------------------------------------------------
    # PREDICT
    # ------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:

        if not self.is_fitted:
            raise ValueError("❌ Model not fitted. Call fit() first.")

        if self.scaler:
            X = self.scaler.transform(X)

        return self.model.predict(X)

    # ------------------------------------------------
    # GET WEIGHTS
    # ------------------------------------------------
    def get_weights(self) -> np.ndarray:
        return self.weights

    # ------------------------------------------------
    # MODEL INFO
    # ------------------------------------------------
    def summary(self):
        print("\n📊 Linear Regression Summary")
        print(f"Weights: {self.weights}")
        print(f"Intercept: {self.intercept}")


# ------------------------------------------------
# TEST FUNCTION
# ------------------------------------------------
def main():
    print("Testing Enhanced Linear Regression Model...")

    np.random.seed(42)

    # Dummy data
    X_train = np.random.randn(100, 4) * 10 + 50
    y_train = (
        2*X_train[:, 0]
        - 1.5*X_train[:, 1]
        + 3*X_train[:, 2]
        + 5*X_train[:, 3]
        + np.random.randn(100)*5
    )

    X_test = np.random.randn(20, 4) * 10 + 50

    print("\n" + "="*60)

    model = LinearRegressionModel(alpha=1.0, normalize=True)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print(f"\nPredictions (first 5): {np.round(preds[:5], 2)}")

    print("\n✅ Enhanced Linear Regression test successful!")


if __name__ == "__main__":
    main()