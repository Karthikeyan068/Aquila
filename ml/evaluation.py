"""
Evaluation Module

Comprehensive evaluation metrics for stock prediction models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from loguru import logger


class ModelEvaluator:
    """
    Evaluation class for stock prediction models.
    
    Metrics:
    - Regression: MSE, MAE, RMSE, R², MAPE
    - Directional: Accuracy, Precision, Recall
    - Financial: Profit Factor, Sharpe of predictions
    """
    
    def __init__(self):
        self.results = {}
    
    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "model"
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of predictions.
        
        Args:
            y_true: Actual values (samples, horizon)
            y_pred: Predicted values (samples, horizon)
            model_name: Name for logging
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Flatten for overall metrics
        y_true_flat = y_true.flatten()
        y_pred_flat = y_pred.flatten()
        
        # Regression metrics
        metrics["mse"] = mean_squared_error(y_true_flat, y_pred_flat)
        metrics["rmse"] = np.sqrt(metrics["mse"])
        metrics["mae"] = mean_absolute_error(y_true_flat, y_pred_flat)
        metrics["r2"] = r2_score(y_true_flat, y_pred_flat)
        
        # Zero division aagama paathukalam for MAPE
        valid_mask = y_true_flat != 0
        if valid_mask.sum() > 0:
            metrics["mape"] = np.mean(
                np.abs((y_true_flat[valid_mask] - y_pred_flat[valid_mask]) 
                       / y_true_flat[valid_mask])
            ) * 100
        else:
            metrics["mape"] = np.nan
        
        # Directional accuracy (first prediction step)
        pred_direction = (y_pred[:, 0] > 0)
        actual_direction = (y_true[:, 0] > 0)
        
        metrics["direction_accuracy"] = (pred_direction == actual_direction).mean()
        
        # Precision and recall for UP predictions
        true_positives = ((pred_direction == 1) & (actual_direction == 1)).sum()
        false_positives = ((pred_direction == 1) & (actual_direction == 0)).sum()
        false_negatives = ((pred_direction == 0) & (actual_direction == 1)).sum()
        
        metrics["up_precision"] = true_positives / (true_positives + false_positives + 1e-8)
        metrics["up_recall"] = true_positives / (true_positives + false_negatives + 1e-8)
        
        # Per-horizon metrics
        for h in range(y_true.shape[1]):
            metrics[f"mae_h{h+1}"] = mean_absolute_error(y_true[:, h], y_pred[:, h])
            
            h_pred_dir = (y_pred[:, h] > 0)
            h_actual_dir = (y_true[:, h] > 0)
            metrics[f"dir_acc_h{h+1}"] = (h_pred_dir == h_actual_dir).mean()
        
        # Financial metrics
        metrics.update(self._calculate_financial_metrics(y_true, y_pred))
        
        self.results[model_name] = metrics
        
        return metrics
    
    def _calculate_financial_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculate trading-related metrics"""
        metrics = {}
        
        # Toy long/short simulation: positive pred -> long, negative -> short
        predicted_direction = np.sign(y_pred[:, 0])
        actual_returns = y_true[:, 0]
        
        # Ignoring brokerage/slippage here, adhu backtesting_engine la paathukalam
        strategy_returns = predicted_direction * actual_returns
        
        # Win rate
        winning_trades = (strategy_returns > 0).sum()
        total_trades = (predicted_direction != 0).sum()
        metrics["win_rate"] = winning_trades / (total_trades + 1e-8)
        
        # Profit factor
        gross_profit = strategy_returns[strategy_returns > 0].sum()
        gross_loss = abs(strategy_returns[strategy_returns < 0].sum())
        metrics["profit_factor"] = gross_profit / (gross_loss + 1e-8)
        
        # Sharpe ratio of strategy
        if strategy_returns.std() > 0:
            metrics["strategy_sharpe"] = (
                strategy_returns.mean() / strategy_returns.std() * np.sqrt(252)
            )
        else:
            metrics["strategy_sharpe"] = 0
        
        # Information coefficient (correlation)
        metrics["information_coefficient"] = np.corrcoef(
            y_pred[:, 0], y_true[:, 0]
        )[0, 1]
        
        return metrics
    
    def compare_models(self, model_names: List[str] = None) -> pd.DataFrame:
        """Compare multiple models"""
        if model_names is None:
            model_names = list(self.results.keys())
        
        comparison = pd.DataFrame()
        
        for name in model_names:
            if name in self.results:
                comparison[name] = pd.Series(self.results[name])
        
        return comparison.T
    
    def print_report(self, model_name: str):
        """Print detailed evaluation report"""
        if model_name not in self.results:
            print(f"No results for {model_name}")
            return
        
        metrics = self.results[model_name]
        
        print("\n" + "="*60)
        print(f"Evaluation Report: {model_name}")
        print("="*60)
        
        print("\n📊 Regression Metrics:")
        print(f"  MSE:  {metrics['mse']:.6f}")
        print(f"  RMSE: {metrics['rmse']:.6f}")
        print(f"  MAE:  {metrics['mae']:.6f}")
        print(f"  R²:   {metrics['r2']:.4f}")
        print(f"  MAPE: {metrics['mape']:.2f}%")
        
        print("\n🎯 Directional Metrics:")
        print(f"  Direction Accuracy: {metrics['direction_accuracy']*100:.2f}%")
        print(f"  UP Precision: {metrics['up_precision']*100:.2f}%")
        print(f"  UP Recall: {metrics['up_recall']*100:.2f}%")
        
        print("\n💰 Financial Metrics:")
        print(f"  Win Rate: {metrics['win_rate']*100:.2f}%")
        print(f"  Profit Factor: {metrics['profit_factor']:.2f}")
        print(f"  Strategy Sharpe: {metrics['strategy_sharpe']:.2f}")
        print(f"  Information Coefficient: {metrics['information_coefficient']:.4f}")
        
        print("\n📈 Per-Horizon Accuracy:")
        for h in range(5):
            key = f"dir_acc_h{h+1}"
            if key in metrics:
                print(f"  Day {h+1}: {metrics[key]*100:.2f}%")
        
        print("="*60)


def main():
    """Demo evaluation"""
    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    horizon = 5
    
    # Simulated predictions with some skill
    y_true = np.random.randn(n_samples, horizon) * 0.02
    noise = np.random.randn(n_samples, horizon) * 0.01
    y_pred = y_true * 0.5 + noise  # Predictions with correlation
    
    evaluator = ModelEvaluator()
    
    # Evaluate
    metrics = evaluator.evaluate(y_true, y_pred, "example_model")
    
    # Print report
    evaluator.print_report("example_model")


if __name__ == "__main__":
    main()
