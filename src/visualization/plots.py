"""
Visualization Module
====================
Generate professional plots for research paper and presentation.

Plots:
1. PSO Convergence Curve
2. Model Comparison (RMSE & MAE)
3. Actual vs Predicted Scatter Plot
4. Residual Plot
5. Weight Comparison
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List
import os


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11


class Visualizer:
    """Generate and save visualizations."""
    
    def __init__(self, output_dir='results/figures'):
        """
        Initialize visualizer.
        
        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def plot_pso_convergence(self, fitness_history: List[float], save=True):
        """
        Plot PSO convergence curve.
        
        Args:
            fitness_history: List of best fitness values per iteration
            save: Whether to save the plot
        """
        plt.figure(figsize=(10, 6))
        plt.plot(fitness_history, linewidth=2, color='#2E86AB')
        plt.xlabel('Iteration', fontsize=12, fontweight='bold')
        plt.ylabel('Best RMSE', fontsize=12, fontweight='bold')
        plt.title('PSO Convergence Curve', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        if save:
            path = os.path.join(self.output_dir, 'pso_convergence.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            print(f"✅ Saved: {path}")
        
        plt.close()
    
    def plot_model_comparison(self, results: Dict[str, Dict[str, float]], save=True):
        """
        Plot bar chart comparing models.
        
        Args:
            results: Dictionary mapping model names to metrics
            save: Whether to save the plot
        """
        models = list(results.keys())
        rmse_values = [results[m]['RMSE'] for m in models]
        mae_values = [results[m]['MAE'] for m in models]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # RMSE comparison
        colors = ['#A23B72', '#F18F01', '#2E86AB']
        ax1.bar(models, rmse_values, color=colors, alpha=0.8, edgecolor='black')
        ax1.set_ylabel('RMSE', fontsize=12, fontweight='bold')
        ax1.set_title('RMSE Comparison', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        
        # MAE comparison
        ax2.bar(models, mae_values, color=colors, alpha=0.8, edgecolor='black')
        ax2.set_ylabel('MAE', fontsize=12, fontweight='bold')
        ax2.set_title('MAE Comparison', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            path = os.path.join(self.output_dir, 'model_comparison.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            print(f"✅ Saved: {path}")
        
        plt.close()
    
    def plot_actual_vs_predicted(self, y_true: np.ndarray, predictions: Dict[str, np.ndarray], save=True):
        """
        Plot actual vs predicted scatter plots for all models.
        
        Args:
            y_true: Actual values
            predictions: Dictionary mapping model names to predictions
            save: Whether to save the plot
        """
        n_models = len(predictions)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        colors = ['#2E86AB', '#F18F01', '#A23B72']
        
        for idx, (model_name, y_pred) in enumerate(predictions.items()):
            ax = axes[idx]
            
            # Scatter plot
            ax.scatter(y_true, y_pred, alpha=0.6, color=colors[idx % len(colors)], s=50)
            
            # Perfect prediction line
            min_val = min(y_true.min(), y_pred.min())
            max_val = max(y_true.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
            
            ax.set_xlabel('Actual Effort (hours)', fontsize=11, fontweight='bold')
            ax.set_ylabel('Predicted Effort (hours)', fontsize=11, fontweight='bold')
            ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            path = os.path.join(self.output_dir, 'actual_vs_predicted.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            print(f"✅ Saved: {path}")
        
        plt.close()
    
    def plot_residuals(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str, save=True):
        """
        Plot residual plot.
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            model_name: Name of the model
            save: Whether to save the plot
        """
        residuals = y_true - y_pred
        
        plt.figure(figsize=(10, 6))
        plt.scatter(y_pred, residuals, alpha=0.6, color='#2E86AB', s=50)
        plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
        plt.xlabel('Predicted Effort (hours)', fontsize=12, fontweight='bold')
        plt.ylabel('Residuals', fontsize=12, fontweight='bold')
        plt.title(f'Residual Plot - {model_name}', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        if save:
            path = os.path.join(self.output_dir, f'residuals_{model_name.lower().replace(" ", "_")}.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            print(f"✅ Saved: {path}")
        
        plt.close()
    
    def plot_weight_comparison(self, weights_dict: Dict[str, np.ndarray], feature_names: List[str], save=True):
        """
        Plot weight comparison across models.
        
        Args:
            weights_dict: Dictionary mapping model names to weight arrays
            feature_names: Names of features
            save: Whether to save the plot
        """
        n_features = len(feature_names)
        x = np.arange(n_features)
        width = 0.25
        
        plt.figure(figsize=(12, 6))
        
        colors = ['#2E86AB', '#F18F01', '#A23B72']
        
        for idx, (model_name, weights) in enumerate(weights_dict.items()):
            offset = width * (idx - len(weights_dict)/2 + 0.5)
            plt.bar(x + offset, weights, width, label=model_name, 
                   color=colors[idx % len(colors)], alpha=0.8, edgecolor='black')
        
        plt.xlabel('Features', fontsize=12, fontweight='bold')
        plt.ylabel('Weight Value', fontsize=12, fontweight='bold')
        plt.title('Learned Weights Comparison', fontsize=14, fontweight='bold')
        plt.xticks(x, feature_names)
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        if save:
            path = os.path.join(self.output_dir, 'weight_comparison.png')
            plt.savefig(path, dpi=300, bbox_inches='tight')
            print(f"✅ Saved: {path}")
        
        plt.close()


def main():
    """Test visualization module."""
    print("Testing Visualization Module...")
    
    # Create visualizer
    viz = Visualizer(output_dir='results/figures')
    
    # Test PSO convergence
    fitness_history = [100 - i*0.8 + np.random.randn()*2 for i in range(100)]
    viz.plot_pso_convergence(fitness_history)
    
    # Test model comparison
    results = {
        'Mean Baseline': {'RMSE': 45.2, 'MAE': 38.5},
        'Linear Regression': {'RMSE': 32.1, 'MAE': 26.3},
        'PSO': {'RMSE': 28.4, 'MAE': 22.1}
    }
    viz.plot_model_comparison(results)
    
    # Test actual vs predicted
    y_true = np.random.randn(100) * 20 + 100
    predictions = {
        'PSO': y_true + np.random.randn(100) * 5,
        'Linear Regression': y_true + np.random.randn(100) * 8,
        'Mean Baseline': np.full(100, y_true.mean())
    }
    viz.plot_actual_vs_predicted(y_true, predictions)
    
    # Test residuals
    viz.plot_residuals(y_true, predictions['PSO'], 'PSO')
    
    # Test weight comparison
    weights = {
        'PSO': np.array([2.5, -1.2, 3.0, 8.0]),
        'Linear Regression': np.array([2.3, -1.0, 2.8, 7.5])
    }
    viz.plot_weight_comparison(weights, ['SP', 'V', 'S', 'C'])
    
    print("\n✅ All visualizations generated successfully!")


if __name__ == "__main__":
    main()
