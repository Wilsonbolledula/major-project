"""
Advanced ML Models
===================
Decision Tree, Random Forest, KNN
"""

import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor


class DecisionTreeModel:

    def __init__(self):
        self.model = DecisionTreeRegressor(max_depth=5)

    def fit(self, X, y):
        self.model.fit(X, y)
        print("✅ Decision Tree trained")

    def predict(self, X):
        return self.model.predict(X)


class RandomForestModel:

    def __init__(self):
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=6,
            random_state=42
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        print("✅ Random Forest trained")

    def predict(self, X):
        return self.model.predict(X)


class KNNModel:

    def __init__(self):
        self.model = KNeighborsRegressor(n_neighbors=5)

    def fit(self, X, y):
        self.model.fit(X, y)
        print("✅ KNN trained")

    def predict(self, X):
        return self.model.predict(X)