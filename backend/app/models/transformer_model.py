"""
Transformer Model for Stock Price Prediction

A multi-head self-attention Transformer architecture specialized for financial
time-series forecasting. Uses positional encoding to capture temporal patterns
and attention mechanisms to identify relevant historical patterns.

Architecture:
- Input: (batch_size, sequence_length=60, num_features=32)
- Positional Encoding: Sinusoidal encoding for temporal awareness
- Encoder: 4 Transformer encoder layers with 8 attention heads
- Output Head: Fully connected layers for prediction horizon
- Output: (batch_size, prediction_horizon=5)
"""

import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for temporal awareness.
    Injects position information into the sequence embeddings.
    """
    
    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        
        # Keep pe as a non-trainable buffer so it tags along with .to(device) & state_dict
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (seq_len, batch_size, d_model)
        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class StockTransformer(nn.Module):
    """
    Transformer-based model for stock price prediction.
    
    Designed for capturing long-range dependencies in financial time series
    using multi-head self-attention mechanisms.
    
    Attributes:
        input_dim: Number of input features (default: 32)
        d_model: Dimension of the model (default: 128)
        nhead: Number of attention heads (default: 8)
        num_layers: Number of encoder layers (default: 4)
        dim_feedforward: Feedforward network dimension (default: 512)
        prediction_horizon: Number of future time steps to predict (default: 5)
        dropout: Dropout rate (default: 0.1)
    """
    
    def __init__(
        self,
        input_dim: int = 32,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        prediction_horizon: int = 5,
        dropout: float = 0.1,
        sequence_length: int = 60
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        
        # Input projection: project features to model dimension
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Positional encoding for temporal awareness
        self.positional_encoding = PositionalEncoding(
            d_model=d_model,
            max_len=sequence_length,
            dropout=dropout
        )
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=False,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model)
        )
        
        # Global attention pooling
        self.attention_pool = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Softmax(dim=0)
        )
        
        # Output prediction head
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, prediction_horizon)
        )
        
        # Confidence estimation head
        self.confidence_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        
        # Store attention weights for explainability
        self.attention_weights: torch.Tensor | None = None
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier uniform initialization"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(
        self, 
        x: torch.Tensor,
        return_attention: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the Transformer model.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_dim)
            return_attention: Whether to return attention weights
            
        Returns:
            predictions: Predicted values of shape (batch_size, prediction_horizon)
            confidence: Confidence score of shape (batch_size, 1)
        """
        # Input projection
        # (batch, seq_len, input_dim) -> (batch, seq_len, d_model)
        x = self.input_projection(x)
        
        # PyTorch TransformerEncoder expects (seq_len, batch, d_model) unless batch_first=True
        x = x.permute(1, 0, 2)
        
        # Inject sinusoidal position info (illa na model-ku order theriyadhu)
        x = self.positional_encoding(x)
        
        # Run through encoder stack
        encoded = self.transformer_encoder(x)
        
        # Pool across time using learned attention weights
        attn_weights = self.attention_pool(encoded)  # (seq_len, batch, 1)
        self.attention_weights = attn_weights.squeeze(-1).permute(1, 0)  # (batch, seq_len)
        
        # Collapse sequence dim into one context vector per sample
        context = (encoded * attn_weights).sum(dim=0)
        
        # Generate predictions
        predictions = self.output_head(context)
        
        # Generate confidence score
        confidence = self.confidence_head(context)
        
        if return_attention:
            return predictions, confidence, self.attention_weights
        
        return predictions, confidence
    
    def get_attention_weights(self) -> torch.Tensor | None:
        """
        Get the last computed attention weights for explainability.
        
        Returns:
            Attention weights of shape (batch_size, sequence_length)
        """
        return self.attention_weights
    
    @staticmethod
    def get_model_summary() -> str:
        """Return a human-readable model summary"""
        return """
        StockTransformer Architecture:
        ─────────────────────────────
        • Input: (batch, 60 timesteps, 32 features)
        • Positional Encoding: Sinusoidal
        • Encoder: 4 layers × 8 heads
        • Hidden: 128-dim, FFN: 512-dim
        • Activation: GELU
        • Output: (batch, 5 predictions)
        • Confidence: (batch, 1)
        """


def create_transformer_model(
    input_dim: int = 32,
    sequence_length: int = 60,
    prediction_horizon: int = 5,
    device: str = "cpu"
) -> StockTransformer:
    """
    Factory function to create a StockTransformer model.
    
    Args:
        input_dim: Number of input features
        sequence_length: Length of input sequence
        prediction_horizon: Number of future steps to predict
        device: Device to place model on
        
    Returns:
        Initialized StockTransformer model
    """
    model = StockTransformer(
        input_dim=input_dim,
        d_model=128,
        nhead=8,
        num_layers=4,
        dim_feedforward=512,
        prediction_horizon=prediction_horizon,
        dropout=0.1,
        sequence_length=sequence_length
    )
    return model.to(device)


if __name__ == "__main__":
    # Test the model
    print("Testing StockTransformer...")
    
    model = create_transformer_model()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test input
    batch_size = 4
    seq_len = 60
    features = 32
    
    x = torch.randn(batch_size, seq_len, features)
    predictions, confidence = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Predictions shape: {predictions.shape}")
    print(f"Confidence shape: {confidence.shape}")
    print(f"Attention weights shape: {model.get_attention_weights().shape}")
    
    print("\n✅ StockTransformer test passed!")
