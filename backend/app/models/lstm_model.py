"""
Bidirectional LSTM Model for Stock Price Prediction

A specialized LSTM architecture optimized for capturing short-term momentum
patterns in financial time series. Uses bidirectional layers to capture
both forward and backward temporal dependencies.

Architecture:
- Input: (batch_size, sequence_length=30, num_features=32)
- Encoder: 2 stacked bidirectional LSTM layers
- Attention: Self-attention over LSTM outputs
- Output Head: Fully connected layers for prediction horizon
- Output: (batch_size, prediction_horizon=5)
"""


import torch
from torch import nn


class SelfAttention(nn.Module):
    """
    Self-attention mechanism for weighting LSTM outputs.
    Allows the model to focus on the most relevant time steps.
    """
    
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, lstm_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply self-attention to LSTM outputs.
        
        Args:
            lstm_output: Tensor of shape (batch_size, seq_len, hidden_dim)
            
        Returns:
            context: Weighted context vector (batch_size, hidden_dim)
            attention_weights: Attention weights (batch_size, seq_len)
        """
        # Score each timestep and normalize with softmax so weights sum to 1
        attention_scores = self.attention(lstm_output)  # (batch, seq_len, 1)
        attention_weights = torch.softmax(attention_scores, dim=1)  # (batch, seq_len, 1)
        
        # Pull out the context vector - mukkiyamana days-ku high weight
        context = torch.sum(attention_weights * lstm_output, dim=1)  # (batch, hidden_dim)
        
        return context, attention_weights.squeeze(-1)


class StockLSTM(nn.Module):
    """
    Bidirectional LSTM model for stock price prediction.
    
    Optimized for capturing short-term momentum patterns with:
    - Bidirectional processing for complete temporal context
    - Self-attention for focusing on relevant time steps
    - Residual connections for better gradient flow
    - Layer normalization for training stability
    
    Attributes:
        input_dim: Number of input features (default: 32)
        hidden_dim: LSTM hidden dimension (default: 128)
        num_layers: Number of stacked LSTM layers (default: 2)
        prediction_horizon: Number of future time steps to predict (default: 5)
        dropout: Dropout rate (default: 0.2)
        bidirectional: Whether to use bidirectional LSTM (default: True)
    """
    
    def __init__(
        self,
        input_dim: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 2,
        prediction_horizon: int = 5,
        dropout: float = 0.2,
        bidirectional: bool = True,
        sequence_length: int = 30
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.prediction_horizon = prediction_horizon
        self.bidirectional = bidirectional
        self.sequence_length = sequence_length
        
        # Direction multiplier for bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.lstm_output_dim = hidden_dim * self.num_directions
        
        # Input normalization
        self.input_norm = nn.LayerNorm(input_dim)
        
        # Input projection
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Bidirectional LSTM layers
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Layer normalization after LSTM
        self.lstm_norm = nn.LayerNorm(self.lstm_output_dim)
        
        # Self-attention mechanism
        self.attention = SelfAttention(self.lstm_output_dim, dropout=dropout)
        
        # Momentum feature extractor (last few time steps)
        self.momentum_extractor = nn.Sequential(
            nn.Linear(self.lstm_output_dim * 3, hidden_dim),  # Last 3 steps
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Combine attention context with momentum features
        self.fusion = nn.Sequential(
            nn.Linear(self.lstm_output_dim + hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Output prediction head
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, prediction_horizon)
        )
        
        # Confidence estimation head
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Volatility prediction head (auxiliary task)
        self.volatility_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus()  # Ensures positive volatility
        )
        
        # Store attention weights for explainability
        self.attention_weights: torch.Tensor | None = None
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize LSTM weights using orthogonal initialization"""
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
                # Classic LSTM trick: forget gate bias = 1 keeps gradients alive early on
                n = param.size(0)
                param.data[n//4:n//2].fill_(1.0)
    
    def forward(
        self, 
        x: torch.Tensor,
        return_volatility: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, ...]:
        """
        Forward pass of the LSTM model.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_dim)
            return_volatility: Whether to return volatility prediction
            
        Returns:
            predictions: Predicted values of shape (batch_size, prediction_horizon)
            confidence: Confidence score of shape (batch_size, 1)
            volatility (optional): Volatility prediction of shape (batch_size, 1)
        """
        batch_size = x.size(0)
        
        # Input normalization
        x = self.input_norm(x)
        
        # Input projection
        x = self.input_projection(x)  # (batch, seq_len, hidden_dim)
        
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)  # lstm_out: (batch, seq_len, hidden_dim * num_directions)
        
        # Normalize LSTM output
        lstm_out = self.lstm_norm(lstm_out)
        
        # Self-attention over LSTM outputs
        context, attn_weights = self.attention(lstm_out)
        self.attention_weights = attn_weights
        
        # Grab the last 3 days directly so fresh price action isn't diluted
        momentum_input = lstm_out[:, -3:, :].reshape(batch_size, -1)
        momentum_features = self.momentum_extractor(momentum_input)
        
        # Merge global attention context with short-term momentum
        fused = torch.cat([context, momentum_features], dim=-1)
        fused = self.fusion(fused)
        
        # Generate predictions
        predictions = self.output_head(fused)
        
        # Generate confidence score
        confidence = self.confidence_head(fused)
        
        if return_volatility:
            volatility = self.volatility_head(fused)
            return predictions, confidence, volatility
        
        return predictions, confidence
    
    def get_attention_weights(self) -> torch.Tensor | None:
        """
        Get the last computed attention weights for explainability.
        
        Returns:
            Attention weights of shape (batch_size, sequence_length)
        """
        return self.attention_weights
    
    def get_hidden_states(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get LSTM hidden states for analysis.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_dim)
            
        Returns:
            Hidden states from LSTM
        """
        x = self.input_norm(x)
        x = self.input_projection(x)
        lstm_out, _ = self.lstm(x)
        return self.lstm_norm(lstm_out)
    
    @staticmethod
    def get_model_summary() -> str:
        """Return a human-readable model summary"""
        return """
        StockLSTM Architecture:
        ───────────────────────
        • Input: (batch, 30 timesteps, 32 features)
        • LSTM: 2 layers × 128 units (bidirectional)
        • Self-Attention: Weighted temporal focus
        • Momentum: Last 3 steps feature extraction
        • Output: (batch, 5 predictions)
        • Confidence: (batch, 1)
        • Volatility: (batch, 1) [optional]
        """


def create_lstm_model(
    input_dim: int = 32,
    sequence_length: int = 30,
    prediction_horizon: int = 5,
    device: str = "cpu"
) -> StockLSTM:
    """
    Factory function to create a StockLSTM model.
    
    Args:
        input_dim: Number of input features
        sequence_length: Length of input sequence
        prediction_horizon: Number of future steps to predict
        device: Device to place model on
        
    Returns:
        Initialized StockLSTM model
    """
    model = StockLSTM(
        input_dim=input_dim,
        hidden_dim=128,
        num_layers=2,
        prediction_horizon=prediction_horizon,
        dropout=0.2,
        bidirectional=True,
        sequence_length=sequence_length
    )
    return model.to(device)


if __name__ == "__main__":
    # Test the model
    print("Testing StockLSTM...")
    
    model = create_lstm_model()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test input
    batch_size = 4
    seq_len = 30
    features = 32
    
    x = torch.randn(batch_size, seq_len, features)
    predictions, confidence = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Predictions shape: {predictions.shape}")
    print(f"Confidence shape: {confidence.shape}")
    print(f"Attention weights shape: {model.get_attention_weights().shape}")
    
    # Test with volatility
    predictions, confidence, volatility = model(x, return_volatility=True)
    print(f"Volatility shape: {volatility.shape}")
    
    print("\n✅ StockLSTM test passed!")
