"""
Baseline Models for Comparison
===============================
Implements simple baseline models to benchmark PSO performance.

Models:
1. Mean Baseline: Predicts the mean of training data
2. Median Baseline: Predicts the median of training data
"""

import numpy as np


class MeanBaseline:
    """Predicts the mean effort from training data."""
    
    def __init__(self):
        """Initialize mean baseline model."""
        self.mean_value = None
        
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Fit model by calculating mean.
        
        Args:
            X_train: Training features (not used, for API consistency)
            y_train: Training targets
        """
        self.mean_value = np.mean(y_train)
        print(f"✅ Mean Baseline fitted: mean = {self.mean_value:.2f}")
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using mean value.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions (all equal to mean)
        """
        if self.mean_value is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        return np.full(len(X), self.mean_value)


class MedianBaseline:
    """Predicts the median effort from training data."""
    
    def __init__(self):
        """Initialize median baseline model."""
        self.median_value = None
        
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Fit model by calculating median.
        
        Args:
            X_train: Training features (not used, for API consistency)
            y_train: Training targets
        """
        self.median_value = np.median(y_train)
        print(f"✅ Median Baseline fitted: median = {self.median_value:.2f}")
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using median value.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions (all equal to median)
        """
        if self.median_value is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        return np.full(len(X), self.median_value)


class VelocityBaseline:
    """Predicts effort based on story points / velocity ratio."""
    
    def __init__(self):
        """Initialize velocity-based baseline."""
        self.hours_per_point = None
        
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Fit model by calculating average hours per story point.
        
        Args:
            X_train: Training features [SP, V, S, C]
            y_train: Training targets (actual effort)
        """
        # Assume first column is Story Points
        story_points = X_train[:, 0]
        
        # Calculate average hours per story point
        self.hours_per_point = np.mean(y_train / (story_points + 1e-6))
        print(f"✅ Velocity Baseline fitted: {self.hours_per_point:.2f} hours/point")
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict effort as story_points * hours_per_point.
        
        Args:
            X: Feature matrix [SP, V, S, C]
            
        Returns:
            Predictions
        """
        if self.hours_per_point is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        story_points = X[:, 0]
        return story_points * self.hours_per_point


def main():
    """Test baseline models."""
    print("Testing Baseline Models...")
    
    # Create dummy data
    np.random.seed(42)
    X_train = np.random.randn(100, 4) * 10 + 50
    y_train = np.random.randn(100) * 20 + 100
    X_test = np.random.randn(20, 4) * 10 + 50
    
    # Test Mean Baseline
    print("\n" + "=" * 60)
    mean_model = MeanBaseline()
    mean_model.fit(X_train, y_train)
    mean_preds = mean_model.predict(X_test)
    print(f"Mean predictions (first 5): {mean_preds[:5]}")
    
    # Test Median Baseline
    print("\n" + "=" * 60)
    median_model = MedianBaseline()
    median_model.fit(X_train, y_train)
    median_preds = median_model.predict(X_test)
    print(f"Median predictions (first 5): {median_preds[:5]}")
    
    # Test Velocity Baseline
    print("\n" + "=" * 60)
    velocity_model = VelocityBaseline()
    velocity_model.fit(X_train, y_train)
    velocity_preds = velocity_model.predict(X_test)
    print(f"Velocity predictions (first 5): {velocity_preds[:5]}")
    
    print("\n✅ All baseline models tested successfully!")


if __name__ == "__main__":
    main()
