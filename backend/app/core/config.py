"""
Application Configuration
Ellaa env settings-um ore idathula Pydantic vechu manage panrom.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Loads config from .env or falls back to sane local defaults."""
    
    # App basics
    APP_NAME: str = "Aquila AI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    ENVIRONMENT: str = "development"
    
    # API & CORS (local dev ports included)
    API_PREFIX: str = "/api/v1"
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:8000"]
    
    # Saved model checkpoints path
    MODEL_DIR: str = "./models"
    TRANSFORMER_MODEL_PATH: str = "./models/transformer_model.pt"
    LSTM_MODEL_PATH: str = "./models/lstm_model.pt"
    ENSEMBLE_WEIGHTS_PATH: str = "./models/ensemble_weights.json"
    
    # Market data keys (yfinance-kku key thevai illa, Alpha Vantage optional)
    ALPHA_VANTAGE_API_KEY: str | None = None
    YAHOO_FINANCE_ENABLED: bool = True
    
    # Redis cache settings
    REDIS_URL: str = "redis://localhost:6379"
    CACHE_TTL_SECONDS: int = 300
    
    # Model dimensions — idha maathuna weights load aagadhu, careful!
    SEQUENCE_LENGTH: int = 60
    PREDICTION_HORIZON: int = 5
    NUM_FEATURES: int = 32
    
    # Quant risk defaults (252 trading days per year standard)
    VAR_CONFIDENCE_LEVEL: float = 0.95
    RISK_FREE_RATE: float = 0.05
    TRADING_DAYS_PER_YEAR: int = 252
    
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance"""
    return Settings()


settings = get_settings()
