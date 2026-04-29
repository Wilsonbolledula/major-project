"""
Evaluation Metrics + Statistical Analysis
=========================================
Includes:
- RMSE
- MAE
- MAPE
- R² Score
- Wilcoxon Signed-Rank Test
- 95% Confidence Intervals
"""

import numpy as np
from typing import Dict
from scipy.stats import wilcoxon


class Evaluator:
    """Calculate and display model performance metrics."""

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        mse = np.mean((y_true - y_pred) ** 2)
        return np.sqrt(mse)

    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return np.mean(np.abs(y_true - y_pred))

    @staticmethod
    def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    @staticmethod
    def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

        if ss_tot == 0:
            return 0.0

        return 1 - (ss_res / ss_tot)

    @staticmethod
    def evaluate_all(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        return {
            'RMSE': Evaluator.rmse(y_true, y_pred),
            'MAE': Evaluator.mae(y_true, y_pred),
            'MAPE': Evaluator.mape(y_true, y_pred),
            'R2': Evaluator.r2_score(y_true, y_pred)
        }

    @staticmethod
    def compare_models(results: Dict[str, Dict[str, float]]):

        print("\n" + "="*80)
        print("📊 MODEL COMPARISON")
        print("="*80)
        print(f"{'Model':<25} {'RMSE':<12} {'MAE':<12} {'MAPE':<12} {'R²':<12}")
        print("-"*80)

        for model_name, metrics in results.items():
            print(f"{model_name:<25} "
                  f"{metrics['RMSE']:<12.4f} "
                  f"{metrics['MAE']:<12.4f} "
                  f"{metrics['MAPE']:<12.2f} "
                  f"{metrics['R2']:<12.4f}")

        print("="*80)

        best_model = min(results.items(), key=lambda x: x[1]['RMSE'])
        print(f"\n🏆 Best Model (by RMSE): {best_model[0]}")
        print(f"   RMSE: {best_model[1]['RMSE']:.4f}")
        print("="*80)


# -------------------------------------------------------
# Statistical Analysis (Wilcoxon Test)
# -------------------------------------------------------

def statistical_tests(y_true, predictions):
    """
    Perform Wilcoxon Signed-Rank Test between model errors
    """

    results = {}
    model_names = list(predictions.keys())

    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):

            m1 = model_names[i]
            m2 = model_names[j]

            err1 = np.abs(y_true - predictions[m1])
            err2 = np.abs(y_true - predictions[m2])

            try:
                stat, p = wilcoxon(err1, err2)
            except ValueError:
                # Handle identical or invalid cases
                stat, p = 0, 1.0

            results[f"{m1} vs {m2}"] = {
                "statistic": stat,
                "p_value": p
            }

    return results


# -------------------------------------------------------
# Confidence Interval (95%)
# -------------------------------------------------------

def confidence_interval(errors, confidence=0.95):
    """
    Compute 95% confidence interval for errors
    """

    mean = np.mean(errors)
    std = np.std(errors, ddof=1)
    n = len(errors)

    margin = 1.96 * (std / np.sqrt(n))

    return (mean - margin, mean + margin)


# -------------------------------------------------------
# Test
# -------------------------------------------------------

def main():

    print("Testing Evaluation + Statistical Analysis...")

    np.random.seed(42)

    y_true = np.random.randn(100) * 20 + 100
    y_pred1 = y_true + np.random.randn(100) * 5
    y_pred2 = y_true + np.random.randn(100) * 10

    # Metrics
    metrics1 = Evaluator.evaluate_all(y_true, y_pred1)
    metrics2 = Evaluator.evaluate_all(y_true, y_pred2)

    Evaluator.compare_models({
        "Model 1": metrics1,
        "Model 2": metrics2
    })

    # Statistical Test
    predictions = {
        "Model 1": y_pred1,
        "Model 2": y_pred2
    }

    stats = statistical_tests(y_true, predictions)

    print("\nWilcoxon Test Results:")
    for k, v in stats.items():
        print(f"{k}: p-value={v['p_value']:.5f}")

    # Confidence Interval
    ci = confidence_interval(np.abs(y_true - y_pred1))
    print("\nConfidence Interval (Model 1):", ci)

    print("\n✅ All tests successful!")


if __name__ == "__main__":
    main()