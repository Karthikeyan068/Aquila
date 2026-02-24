"""
Pydantic Schemas for Request/Response Validation

API-kku varra input ellam clean-a validate panna schemas inga irukku.
"""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class MarketType(str, Enum):
    """Supported market types"""
    US = "us"
    EU = "eu"
    ASIA = "asia"
    CRYPTO = "crypto"


class TimeframeType(str, Enum):
    """Prediction timeframes"""
    INTRADAY = "1d"
    SHORT_TERM = "5d"
    MEDIUM_TERM = "1mo"
    LONG_TERM = "3mo"


class RegimeType(str, Enum):
    """Market regime classifications"""
    TRENDING = "Trending"
    MEAN_REVERTING = "Mean-Reverting"
    VOLATILE = "Volatile"


# --- Prediction Schemas ---

class PredictionRequest(BaseModel):
    """Request schema for stock predictions"""
    
    symbol: str = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Stock ticker symbol (e.g., AAPL, GOOGL, TSLA)",
        examples=["AAPL"]
    )
    market: MarketType = Field(
        default=MarketType.US,
        description="Market type"
    )
    timeframe: TimeframeType = Field(
        default=TimeframeType.SHORT_TERM,
        description="Prediction timeframe"
    )
    include_explanation: bool = Field(
        default=False,
        description="Whether to include feature explanations"
    )
    
    @field_validator('symbol')
    @classmethod
    def uppercase_symbol(cls, v: str) -> str:
        return v.upper().strip()


class PredictionResponse(BaseModel):
    """Response schema for stock predictions"""
    
    symbol: str = Field(..., description="Stock ticker symbol")
    current_price: float = Field(..., description="Current stock price")
    predictions: list[float] = Field(
        ...,
        description="Predicted prices for each step in horizon"
    )
    prediction_dates: list[str] = Field(
        ...,
        description="Dates corresponding to predictions"
    )
    predicted_change_percent: float = Field(
        ...,
        description="Predicted percentage change"
    )
    direction: str = Field(
        ...,
        description="Predicted direction: 'UP', 'DOWN', or 'NEUTRAL'"
    )
    confidence: float = Field(
        ...,
        ge=0,
        le=1,
        description="Prediction confidence score (0-1)"
    )
    uncertainty: float = Field(
        ...,
        ge=0,
        description="Prediction uncertainty"
    )
    market_regime: str = Field(
        ...,
        description="Detected market regime"
    )
    model_weights: dict[str, float] = Field(
        ...,
        description="Weights used for each model in ensemble"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Prediction timestamp"
    )


class PredictionWithExplanation(PredictionResponse):
    """Prediction response with feature explanations"""
    
    feature_importance: dict[str, float] = Field(
        default={},
        description="SHAP feature importance scores"
    )
    attention_weights: list[float] = Field(
        default=[],
        description="Model attention weights over time"
    )
    explanation_text: str = Field(
        default="",
        description="Human-readable explanation"
    )


# --- Risk Analysis Schemas ---

class RiskRequest(BaseModel):
    """Request schema for risk analysis"""
    
    symbol: str = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Stock ticker symbol"
    )
    market: MarketType = Field(
        default=MarketType.US,
        description="Market type"
    )
    lookback_days: int = Field(
        default=252,
        ge=30,
        le=1000,
        description="Historical lookback period in days"
    )
    var_confidence: float = Field(
        default=0.95,
        ge=0.9,
        le=0.99,
        description="VaR confidence level"
    )
    
    @field_validator('symbol')
    @classmethod
    def uppercase_symbol(cls, v: str) -> str:
        return v.upper().strip()


class RiskMetrics(BaseModel):
    """Individual risk metrics"""
    
    value_at_risk_1day: float = Field(
        ...,
        description="1-day Value at Risk"
    )
    value_at_risk_5day: float = Field(
        ...,
        description="5-day Value at Risk"
    )
    max_drawdown: float = Field(
        ...,
        description="Maximum drawdown"
    )
    max_drawdown_duration_days: int = Field(
        ...,
        description="Duration of max drawdown in days"
    )
    sharpe_ratio: float = Field(
        ...,
        description="Annualized Sharpe ratio"
    )
    sortino_ratio: float = Field(
        ...,
        description="Annualized Sortino ratio"
    )
    volatility_annual: float = Field(
        ...,
        description="Annualized volatility"
    )
    volatility_forecast: float = Field(
        ...,
        description="Forecasted volatility"
    )
    beta: float | None = Field(
        default=None,
        description="Beta relative to market"
    )


class RiskResponse(BaseModel):
    """Response schema for risk analysis"""
    
    symbol: str = Field(..., description="Stock ticker symbol")
    risk_metrics: RiskMetrics = Field(..., description="Calculated risk metrics")
    risk_rating: str = Field(
        ...,
        description="Overall risk rating: LOW, MEDIUM, HIGH, EXTREME"
    )
    risk_score: float = Field(
        ...,
        ge=0,
        le=100,
        description="Composite risk score (0-100)"
    )
    warnings: list[str] = Field(
        default=[],
        description="Risk warnings and alerts"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Analysis timestamp"
    )


# --- Explanation Schemas ---

class ExplainRequest(BaseModel):
    """Request schema for model explanations"""
    
    symbol: str = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Stock ticker symbol"
    )
    market: MarketType = Field(
        default=MarketType.US,
        description="Market type"
    )
    num_features: int = Field(
        default=10,
        ge=5,
        le=30,
        description="Number of top features to explain"
    )
    
    @field_validator('symbol')
    @classmethod
    def uppercase_symbol(cls, v: str) -> str:
        return v.upper().strip()


class FeatureExplanation(BaseModel):
    """Single feature explanation"""
    
    feature_name: str = Field(..., description="Name of the feature")
    importance: float = Field(..., description="Feature importance score")
    direction: str = Field(
        ...,
        description="Impact direction: POSITIVE or NEGATIVE"
    )
    description: str = Field(..., description="Human-readable description")


class ExplainResponse(BaseModel):
    """Response schema for model explanations"""
    
    symbol: str = Field(..., description="Stock ticker symbol")
    prediction_summary: str = Field(
        ...,
        description="Summary of the prediction"
    )
    top_features: list[FeatureExplanation] = Field(
        ...,
        description="Top contributing features"
    )
    model_attention: dict[str, Any] = Field(
        default={},
        description="Model attention information"
    )
    regime_analysis: dict[str, Any] = Field(
        default={},
        description="Market regime analysis"
    )
    natural_language_explanation: str = Field(
        ...,
        description="Full natural language explanation"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Explanation timestamp"
    )


# --- Health Check Schemas ---

class HealthResponse(BaseModel):
    """Health check response"""
    
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    models_loaded: bool = Field(..., description="Whether ML models are loaded")
    redis_connected: bool = Field(..., description="Redis connection status")
    uptime_seconds: float = Field(..., description="Service uptime")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Health check timestamp"
    )


# --- Streaming Schemas ---

class StreamingDataPoint(BaseModel):
    """Single streaming data point"""
    
    symbol: str
    price: float
    volume: int
    bid: float
    ask: float
    timestamp: datetime


class StreamingPrediction(BaseModel):
    """Real-time streaming prediction"""
    
    symbol: str
    current_price: float
    predicted_next: float
    confidence: float
    signal: str  # BUY, SELL, HOLD
    timestamp: datetime


# --- Backtesting Schemas ---

class BacktestRequest(BaseModel):
    """Request schema for backtesting"""
    
    symbol: str = Field(..., description="Stock ticker symbol")
    start_date: str = Field(..., description="Start date (YYYY-MM-DD)")
    end_date: str = Field(..., description="End date (YYYY-MM-DD)")
    initial_capital: float = Field(
        default=100000,
        ge=1000,
        description="Initial capital"
    )
    position_size: float = Field(
        default=0.1,
        ge=0.01,
        le=1.0,
        description="Position size as fraction of portfolio"
    )
    
    @field_validator('symbol')
    @classmethod
    def uppercase_symbol(cls, v: str) -> str:
        return v.upper().strip()


class BacktestResponse(BaseModel):
    """Response schema for backtesting"""
    
    symbol: str
    total_return: float
    annualized_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    num_trades: int
    profit_factor: float
    equity_curve: list[dict[str, Any]]
    trades: list[dict[str, Any]]
    timestamp: datetime = Field(default_factory=datetime.utcnow)
