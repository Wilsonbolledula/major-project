"""
Main Execution Pipeline
========================
Complete pipeline for Sprint-Level Cost Estimation using PSO
with multiple ML models and statistical validation.
"""

import sys
import os
import numpy as np
import pandas as pd
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Imports
from preprocessing.data_processor import DataProcessor
from models.pso_optimizer import PSOOptimizer
from models.baseline import MeanBaseline, VelocityBaseline
from models.linear_regression import LinearRegressionModel
from models.advanced_models import (
    DecisionTreeModel,
    RandomForestModel,
    KNNModel
)
from evaluation.metrics import Evaluator, statistical_tests, confidence_interval
from visualization.plots import Visualizer


class SprintEstimationPipeline:

    def __init__(self):
        self.processor = DataProcessor()
        self.evaluator = Evaluator()
        self.visualizer = Visualizer()

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.results = {}
        self.predictions = {}
        self.weights = {}

    # ------------------------------------------------
    # RUN PIPELINE
    # ------------------------------------------------
    def run(self):

        print("\n" + "="*80)
        print("🚀 SPRINT-LEVEL COST ESTIMATION USING PSO")
        print("="*80)
        print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        self._preprocess_data()
        self._train_models()
        self._train_pso()
        self._compare_models()
        self._statistical_analysis()
        self._generate_visualizations()
        self._save_results()

        # ✅ FINAL COMPLETION MESSAGE (FIXED)
        print("\n" + "="*80)
        print("✅ PIPELINE EXECUTION COMPLETE")
        print("="*80)

    # ------------------------------------------------
    # PREPROCESSING
    # ------------------------------------------------
    def _preprocess_data(self):

        print("\nSTEP 1: Data Preprocessing")

        self.X_train, self.X_test, self.y_train, self.y_test, _ = self.processor.process(
            test_size=0.2,
            normalize=False
        )

        print(f"Data ready: {len(self.X_train)} train , {len(self.X_test)} test")

    # ------------------------------------------------
    # TRAIN MODELS
    # ------------------------------------------------
    def _train_models(self):

        print("\nSTEP 2: Training Models")

        # Mean Baseline
        mean = MeanBaseline()
        mean.fit(self.X_train, self.y_train)
        self.predictions["Mean"] = mean.predict(self.X_test)

        # Velocity Baseline
        vel = VelocityBaseline()
        vel.fit(self.X_train, self.y_train)
        self.predictions["Velocity"] = vel.predict(self.X_test)

        # Linear Regression
        lr = LinearRegressionModel()
        lr.fit(self.X_train, self.y_train)
        self.predictions["Linear Regression"] = lr.predict(self.X_test)
        self.weights["Linear Regression"] = lr.get_weights()

        # Decision Tree
        dt = DecisionTreeModel()
        dt.fit(self.X_train, self.y_train)
        self.predictions["Decision Tree"] = dt.predict(self.X_test)

        # Random Forest
        rf = RandomForestModel()
        rf.fit(self.X_train, self.y_train)
        self.predictions["Random Forest"] = rf.predict(self.X_test)

        # KNN
        knn = KNNModel()
        knn.fit(self.X_train, self.y_train)
        self.predictions["KNN"] = knn.predict(self.X_test)

        # Evaluate all models
        for model, pred in self.predictions.items():
            self.results[model] = self.evaluator.evaluate_all(self.y_test, pred)

    # ------------------------------------------------
    # PSO OPTIMIZATION
    # ------------------------------------------------
    def _train_pso(self):

        print("\nSTEP 3: PSO Optimization")

        pso = PSOOptimizer(
            n_particles=50,
            n_iterations=200,
            verbose=True
        )

        weights, history = pso.optimize(self.X_train, self.y_train)
        pred = pso.predict(self.X_test, weights)

        self.predictions["PSO"] = pred
        self.results["PSO"] = self.evaluator.evaluate_all(self.y_test, pred)

        self.weights["PSO"] = weights
        self.history = history

    # ------------------------------------------------
    # MODEL COMPARISON
    # ------------------------------------------------
    def _compare_models(self):

        print("\nSTEP 4: Model Comparison")
        self.evaluator.compare_models(self.results)

    # ------------------------------------------------
    # STATISTICAL ANALYSIS
    # ------------------------------------------------
    def _statistical_analysis(self):

        print("\nSTEP 5: Statistical Analysis")

        tests = statistical_tests(self.y_test, self.predictions)

        print("\n📊 Wilcoxon Signed-Rank Test Results:")
        for k, v in tests.items():
            print(f"{k} → p-value: {v['p_value']:.5f}")

        print("\n📊 95% Confidence Intervals (MAE):")
        for name, pred in self.predictions.items():
            errors = np.abs(self.y_test - pred)
            ci = confidence_interval(errors)
            print(f"{name}: ({ci[0]:.4f}, {ci[1]:.4f})")

    # ------------------------------------------------
    # VISUALIZATION
    # ------------------------------------------------
    def _generate_visualizations(self):

        print("\nSTEP 6: Visualizations")

        self.visualizer.plot_model_comparison(self.results)
        self.visualizer.plot_pso_convergence(self.history)
        self.visualizer.plot_actual_vs_predicted(self.y_test, self.predictions)
        self.visualizer.plot_residuals(self.y_test, self.predictions["PSO"], "PSO")

        features = ["Story Points","Velocity","Sprint Index","Complexity"]
        self.visualizer.plot_weight_comparison(self.weights, features)

    # ------------------------------------------------
    # SAVE RESULTS
    # ------------------------------------------------
    def _save_results(self):

        print("\nSTEP 7: Saving Results")

        os.makedirs("results/metrics", exist_ok=True)

        pd.DataFrame(self.results).T.to_csv("results/metrics/model_comparison.csv")
        pd.DataFrame(self.predictions).to_csv("results/metrics/predictions.csv")

        print("Results saved")


# ------------------------------------------------
# MAIN FUNCTION
# ------------------------------------------------
def main():
    pipeline = SprintEstimationPipeline()
    pipeline.run()


if __name__ == "__main__":
    main()