"""
Ensemble Predictor - Combining Transformer and LSTM Models

Implements an intelligent ensemble that combines predictions from both
the Transformer (long-term patterns) and LSTM (short-term momentum) models.
Uses learned weights and confidence calibration for optimal fusion.

The ensemble employs:
1. Dynamic weight learning based on recent performance
2. Confidence-weighted averaging
3. Market regime detection for adaptive fusion
4. Uncertainty quantification via disagreement
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .lstm_model import create_lstm_model
from .transformer_model import create_transformer_model


class ConfidenceCalibrator(nn.Module):
    """
    Calibrates raw confidence scores to better reflect actual prediction accuracy.
    Uses temperature scaling with learned parameters.
    """
    
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)
        self.bias = nn.Parameter(torch.zeros(1))
    
    def forward(self, confidence: torch.Tensor) -> torch.Tensor:
        """Apply temperature scaling to confidence scores"""
        calibrated = torch.sigmoid(
            (torch.logit(confidence.clamp(0.01, 0.99)) - self.bias) / self.temperature
        )
        return calibrated


class MarketRegimeDetector(nn.Module):
    """
    Detects current market regime (trending, mean-reverting, volatile)
    to adjust ensemble weights accordingly.
    """
    
    def __init__(self, input_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        
        self.detector = nn.Sequential(
            nn.Linear(input_dim * 10, hidden_dim),  # Last 10 time steps
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3)  # 3 regimes: trending, mean-reverting, volatile
        )
        
        # Regime-specific blend between Transformer & LSTM
        # Trending market-ku Transformer nalla work aagum; choppy/mean-reverting-na LSTM better
        self.regime_weights = nn.Parameter(torch.tensor([
            [0.7, 0.3],  # Trending: favor Transformer
            [0.3, 0.7],  # Mean-reverting: favor LSTM
            [0.5, 0.5],  # Volatile: 50-50 safe play
        ]))
    
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Detect market regime and return adaptive weights.
        
        Args:
            x: Input features (batch, seq_len, input_dim)
            
        Returns:
            regime_probs: Probability of each regime (batch, 3)
            weights: Adaptive weights for ensemble (batch, 2)
        """
        batch_size = x.size(0)
        
        # Use last 10 time steps for regime detection
        recent = x[:, -10:, :].reshape(batch_size, -1)
        regime_logits = self.detector(recent)
        regime_probs = torch.softmax(regime_logits, dim=-1)
        
        # Compute weighted ensemble weights based on regime
        weights = regime_probs @ self.regime_weights  # (batch, 2)
        
        return regime_probs, weights


class EnsemblePredictor(nn.Module):
    """
    Ensemble model combining Transformer and LSTM predictions.
    
    Features:
    - Dynamic weight learning
    - Confidence-weighted fusion
    - Market regime adaptation
    - Uncertainty quantification
    - Explainability support
    
    Attributes:
        transformer: StockTransformer model for long-term patterns
        lstm: StockLSTM model for short-term momentum
        regime_detector: Market regime detection module
        calibrator: Confidence calibration module
    """
    
    def __init__(
        self,
        input_dim: int = 32,
        transformer_seq_len: int = 60,
        lstm_seq_len: int = 30,
        prediction_horizon: int = 5,
        device: str = "cpu"
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.transformer_seq_len = transformer_seq_len
        self.lstm_seq_len = lstm_seq_len
        self.prediction_horizon = prediction_horizon
        self.device = device
        
        # Initialize sub-models
        self.transformer = create_transformer_model(
            input_dim=input_dim,
            sequence_length=transformer_seq_len,
            prediction_horizon=prediction_horizon,
            device=device
        )
        
        self.lstm = create_lstm_model(
            input_dim=input_dim,
            sequence_length=lstm_seq_len,
            prediction_horizon=prediction_horizon,
            device=device
        )
        
        # Market regime detector for adaptive weighting
        self.regime_detector = MarketRegimeDetector(input_dim=input_dim)
        
        # Confidence calibrators
        self.transformer_calibrator = ConfidenceCalibrator()
        self.lstm_calibrator = ConfidenceCalibrator()
        
        # Learnable base weights (used when regime detector is uncertain)
        self.base_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
        
        # Final prediction refinement
        self.refinement = nn.Sequential(
            nn.Linear(prediction_horizon * 2, prediction_horizon),
            nn.Tanh()
        )
        
        # Uncertainty estimation
        self.uncertainty_head = nn.Sequential(
            nn.Linear(prediction_horizon * 2 + 2, 32),  # predictions + confidences
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Softplus()
        )
    
    def forward(
        self,
        x: torch.Tensor,
        return_components: bool = False
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass combining both models.
        
        Args:
            x: Input tensor of shape (batch_size, transformer_seq_len, input_dim)
               The last lstm_seq_len steps will be used for LSTM
            return_components: Whether to return individual model outputs
            
        Returns:
            Dictionary containing:
                - predictions: Final ensemble predictions (batch, prediction_horizon)
                - confidence: Calibrated confidence score (batch, 1)
                - uncertainty: Prediction uncertainty (batch, 1)
                - regime: Detected market regime probabilities (batch, 3)
                - weights: Ensemble weights used (batch, 2)
                - transformer_pred (optional): Transformer predictions
                - lstm_pred (optional): LSTM predictions
        """
        # Slice out each model's preferred lookback window
        transformer_input = x  # Full 60-day context
        lstm_input = x[:, -self.lstm_seq_len:, :]  # Last 30 days for short-term momentum
        
        # Run both models
        trans_pred, trans_conf = self.transformer(transformer_input)
        lstm_pred, lstm_conf = self.lstm(lstm_input)
        
        # Temperature-scale confidence so neither model bluffs too hard
        trans_conf_cal = self.transformer_calibrator(trans_conf)
        lstm_conf_cal = self.lstm_calibrator(lstm_conf)
        
        # Figure out what kind of market mood we're in today
        regime_probs, adaptive_weights = self.regime_detector(x)
        
        # Blend adaptive regime weights with learned base weights
        # Regime detector confident-a irundha adaptive weights-ku priority kudupom
        regime_confidence = regime_probs.max(dim=-1, keepdim=True)[0]
        weights = regime_confidence * adaptive_weights + (1 - regime_confidence) * torch.softmax(self.base_weights, dim=0)
        
        # Keep weights summing to 1
        weights = weights / weights.sum(dim=-1, keepdim=True)
        
        # Re-weight by each model's own confidence
        conf_ratio = trans_conf_cal / (trans_conf_cal + lstm_conf_cal + 1e-8)
        effective_weights = weights * torch.cat([conf_ratio, 1 - conf_ratio], dim=-1)
        effective_weights = effective_weights / effective_weights.sum(dim=-1, keepdim=True)
        
        # Weighted blend of both forecasts
        ensemble_pred = (
            effective_weights[:, 0:1] * trans_pred + 
            effective_weights[:, 1:2] * lstm_pred
        )
        
        # Tiny residual nudge on top (0.1x scale so it doesn't overpower the blend)
        combined = torch.cat([trans_pred, lstm_pred], dim=-1)
        refinement = self.refinement(combined) * 0.1
        final_pred = ensemble_pred + refinement
        
        # Rendu model-um sanda pota (high disagreement), knock confidence down
        disagreement = torch.abs(trans_pred - lstm_pred).mean(dim=-1, keepdim=True)
        disagreement_penalty = torch.exp(-disagreement)
        combined_conf = torch.sqrt(trans_conf_cal * lstm_conf_cal) * disagreement_penalty
        
        # Uncertainty estimation
        uncertainty_input = torch.cat([trans_pred, lstm_pred, trans_conf_cal, lstm_conf_cal], dim=-1)
        uncertainty = self.uncertainty_head(uncertainty_input)
        
        results = {
            "predictions": final_pred,
            "confidence": combined_conf,
            "uncertainty": uncertainty,
            "regime": regime_probs,
            "weights": effective_weights,
        }
        
        if return_components:
            results.update({
                "transformer_pred": trans_pred,
                "lstm_pred": lstm_pred,
                "transformer_conf": trans_conf_cal,
                "lstm_conf": lstm_conf_cal,
                "transformer_attention": self.transformer.get_attention_weights(),
                "lstm_attention": self.lstm.get_attention_weights(),
            })
        
        return results
    
    def predict(self, x: torch.Tensor) -> tuple[np.ndarray, float, float]:
        """
        Make predictions with numpy output for inference.
        
        Args:
            x: Input tensor
            
        Returns:
            predictions: Numpy array of predictions
            confidence: Confidence score
            uncertainty: Uncertainty score
        """
        self.eval()
        with torch.no_grad():
            results = self.forward(x)
            return (
                results["predictions"].cpu().numpy(),
                results["confidence"].item(),
                results["uncertainty"].item()
            )
    
    def get_explanation(self, x: torch.Tensor) -> dict[str, np.ndarray]:
        """
        Get explainability data for predictions.
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary with attention weights and regime info
        """
        self.eval()
        with torch.no_grad():
            results = self.forward(x, return_components=True)
            
            regime_names = ["Trending", "Mean-Reverting", "Volatile"]
            regime_probs = results["regime"].cpu().numpy()[0]
            detected_regime = regime_names[np.argmax(regime_probs)]
            
            return {
                "transformer_attention": results["transformer_attention"].cpu().numpy(),
                "lstm_attention": results["lstm_attention"].cpu().numpy(),
                "regime": detected_regime,
                "regime_probabilities": dict(zip(regime_names, regime_probs.tolist())),
                "model_weights": {
                    "transformer": results["weights"][0, 0].item(),
                    "lstm": results["weights"][0, 1].item()
                }
            }
    
    def save(self, path: str):
        """Save ensemble model and weights"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        torch.save(self.transformer.state_dict(), path / "transformer_model.pt")
        torch.save(self.lstm.state_dict(), path / "lstm_model.pt")
        torch.save({
            "regime_detector": self.regime_detector.state_dict(),
            "transformer_calibrator": self.transformer_calibrator.state_dict(),
            "lstm_calibrator": self.lstm_calibrator.state_dict(),
            "base_weights": self.base_weights.data,
            "refinement": self.refinement.state_dict(),
            "uncertainty_head": self.uncertainty_head.state_dict(),
        }, path / "ensemble_components.pt")
        
        # Save configuration
        config = {
            "input_dim": self.input_dim,
            "transformer_seq_len": self.transformer_seq_len,
            "lstm_seq_len": self.lstm_seq_len,
            "prediction_horizon": self.prediction_horizon,
        }
        with open(path / "config.json", "w") as f:
            json.dump(config, f, indent=2)
    
    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "EnsemblePredictor":
        """Load ensemble model from disk"""
        path = Path(path)
        
        # Load configuration
        with open(path / "config.json", "r") as f:
            config = json.load(f)
        
        # Create model
        model = cls(**config, device=device)
        
        # Load weights
        model.transformer.load_state_dict(
            torch.load(path / "transformer_model.pt", map_location=device)
        )
        model.lstm.load_state_dict(
            torch.load(path / "lstm_model.pt", map_location=device)
        )
        
        components = torch.load(path / "ensemble_components.pt", map_location=device)
        model.regime_detector.load_state_dict(components["regime_detector"])
        model.transformer_calibrator.load_state_dict(components["transformer_calibrator"])
        model.lstm_calibrator.load_state_dict(components["lstm_calibrator"])
        model.base_weights.data = components["base_weights"]
        model.refinement.load_state_dict(components["refinement"])
        model.uncertainty_head.load_state_dict(components["uncertainty_head"])
        
        return model.to(device)
    
    @staticmethod
    def get_model_summary() -> str:
        """Return a human-readable model summary"""
        return """
        EnsemblePredictor Architecture:
        ───────────────────────────────
        Components:
        • Transformer: Long-term pattern recognition (60 steps)
        • LSTM: Short-term momentum capture (30 steps)
        
        Fusion Strategy:
        • Market regime detection (Trending/Mean-Reverting/Volatile)
        • Confidence-weighted averaging
        • Adaptive weight learning
        
        Outputs:
        • Predictions: 5-step price forecast
        • Confidence: Calibrated probability
        • Uncertainty: Prediction variance
        • Regime: Market state classification
        """


def create_ensemble(device: str = "cpu") -> EnsemblePredictor:
    """Factory function to create an ensemble predictor"""
    return EnsemblePredictor(
        input_dim=32,
        transformer_seq_len=60,
        lstm_seq_len=30,
        prediction_horizon=5,
        device=device
    )


if __name__ == "__main__":
    # Test the ensemble
    print("Testing EnsemblePredictor...")
    
    ensemble = create_ensemble()
    total_params = sum(p.numel() for p in ensemble.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Test input
    batch_size = 4
    seq_len = 60
    features = 32
    
    x = torch.randn(batch_size, seq_len, features)
    results = ensemble(x, return_components=True)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Predictions shape: {results['predictions'].shape}")
    print(f"Confidence shape: {results['confidence'].shape}")
    print(f"Uncertainty shape: {results['uncertainty'].shape}")
    print(f"Regime shape: {results['regime'].shape}")
    print(f"Weights shape: {results['weights'].shape}")
    
    # Test explanation
    explanation = ensemble.get_explanation(x[:1])
    print(f"\nDetected regime: {explanation['regime']}")
    print(f"Model weights: {explanation['model_weights']}")
    
    print("\n✅ EnsemblePredictor test passed!")
