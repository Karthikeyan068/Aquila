"""
Prediction Service - Core ML Inference Logic

Handles data fetching, preprocessing, model inference,
and post-processing of stock price predictions.
"""

import asyncio
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import torch
import yfinance as yf
from loguru import logger

from ..core.config import settings
from ..models import EnsemblePredictor


class PredictionService:
    """
    Service class for generating stock price predictions.
    
    Manages model loading, data preprocessing, inference,
    and result formatting.
    """
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model: EnsemblePredictor | None = None
        self.feature_columns: list[str] = []
        self._initialized = False
        
        # Try to load model on init
        self._initialize()
    
    def _initialize(self):
        """Initialize the prediction model"""
        try:
            # Spin up the ensemble (in prod we'd load trained .pt weights from disk)
            self.model = EnsemblePredictor(
                input_dim=settings.NUM_FEATURES,
                transformer_seq_len=60,
                lstm_seq_len=30,
                prediction_horizon=settings.PREDICTION_HORIZON,
                device=self.device
            )
            self.model.eval()
            
            # Define feature columns
            self.feature_columns = [
                'open', 'high', 'low', 'close', 'volume',
                'returns', 'log_returns', 'volatility_5', 'volatility_20',
                'sma_5', 'sma_20', 'sma_50', 'ema_12', 'ema_26',
                'rsi_14', 'macd', 'macd_signal', 'macd_hist',
                'bb_upper', 'bb_middle', 'bb_lower', 'bb_width',
                'atr_14', 'obv', 'vwap',
                'price_momentum_5', 'price_momentum_20',
                'volume_sma_20', 'volume_ratio',
                'high_low_range', 'close_open_range',
                'day_of_week'
            ]
            
            self._initialized = True
            logger.info(f"PredictionService initialized on {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to initialize PredictionService: {e!s}")
            self._initialized = False
    
    def is_ready(self) -> bool:
        """Check if service is ready"""
        return self._initialized and self.model is not None
    
    async def predict(
        self,
        symbol: str,
        market: str = "us",
        timeframe: str = "5d"
    ) -> dict[str, Any]:
        """
        Generate stock price predictions.
        
        Args:
            symbol: Stock ticker symbol
            market: Market type (us, eu, asia)
            timeframe: Prediction timeframe
            
        Returns:
            Dictionary with predictions, confidence, and metadata
        """
        # Fetch and preprocess data
        features, current_price, _dates = await self._prepare_data(symbol)
        
        # Run inference
        with torch.no_grad():
            input_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
            results = self.model(input_tensor, return_components=True)
        
        # Extract results
        predictions_raw = results["predictions"].cpu().numpy()[0]
        confidence = results["confidence"].item()
        uncertainty = results["uncertainty"].item()
        
        # Get regime and weights
        regime_probs = results["regime"].cpu().numpy()[0]
        regime_names = ["Trending", "Mean-Reverting", "Volatile"]
        detected_regime = regime_names[np.argmax(regime_probs)]
        
        weights = results["weights"].cpu().numpy()[0]
        
        # Convert model's normalized return outputs back into actual price levels
        predictions = self._convert_to_prices(predictions_raw, current_price)
        
        # Calculate predicted change
        predicted_change = ((predictions[-1] - current_price) / current_price) * 100
        
        # Determine direction
        if predicted_change > 1:
            direction = "UP"
        elif predicted_change < -1:
            direction = "DOWN"
        else:
            direction = "NEUTRAL"
        
        # Generate prediction dates
        prediction_dates = self._generate_prediction_dates(timeframe)
        
        return {
            "symbol": symbol,
            "current_price": round(current_price, 2),
            "predictions": [round(p, 2) for p in predictions],
            "prediction_dates": prediction_dates,
            "predicted_change_percent": round(predicted_change, 2),
            "direction": direction,
            "confidence": round(confidence, 4),
            "uncertainty": round(uncertainty, 4),
            "market_regime": detected_regime,
            "model_weights": {
                "transformer": round(float(weights[0]), 3),
                "lstm": round(float(weights[1]), 3)
            },
            "timestamp": datetime.utcnow()
        }
    
    async def predict_with_explanation(
        self,
        symbol: str,
        market: str = "us",
        timeframe: str = "5d"
    ) -> dict[str, Any]:
        """Generate predictions with explanations"""
        # Get base prediction
        result = await self.predict(symbol, market, timeframe)
        
        # Fetch data again for explanation
        features, _, _ = await self._prepare_data(symbol)
        
        with torch.no_grad():
            input_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
            explanation = self.model.get_explanation(input_tensor)
        
        # Add feature importance (simplified - would use SHAP in production)
        feature_importance = self._calculate_feature_importance(features)
        
        # Generate attention weights
        attention = explanation["transformer_attention"][0].tolist()
        
        # Generate human-readable explanation
        explanation_text = self._generate_explanation_text(
            symbol, result, feature_importance, explanation["regime"]
        )
        
        result.update({
            "feature_importance": feature_importance,
            "attention_weights": attention[-20:],  # Last 20 steps
            "explanation_text": explanation_text
        })
        
        return result
    
    async def get_streaming_prediction(self, symbol: str) -> dict[str, Any]:
        """Get real-time prediction for streaming"""
        result = await self.predict(symbol)
        
        # Determine signal
        if result["confidence"] > 0.7:
            if result["direction"] == "UP":
                signal = "BUY"
            elif result["direction"] == "DOWN":
                signal = "SELL"
            else:
                signal = "HOLD"
        else:
            signal = "HOLD"
        
        return {
            "symbol": symbol,
            "current_price": result["current_price"],
            "predicted_next": result["predictions"][0],
            "confidence": result["confidence"],
            "signal": signal,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    async def batch_predict(self, symbols: list[str]) -> list[dict[str, Any]]:
        """Generate predictions for multiple symbols"""
        tasks = [self.predict(symbol) for symbol in symbols]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        valid_results = []
        for symbol, result in zip(symbols, results):
            if isinstance(result, Exception):
                valid_results.append({
                    "symbol": symbol,
                    "error": str(result)
                })
            else:
                valid_results.append(result)
        
        return valid_results
    
    async def _prepare_data(self, symbol: str) -> tuple:
        """Fetch and preprocess data for prediction"""
        # 120 calendar days gives us ~80 trading days (extra cushion for 50-day SMA warmup)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=120)
        
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(start=start_date, end=end_date)
            
            if df.empty:
                raise ValueError(f"No data found for symbol: {symbol}")
            
            # Ensure we have enough data
            if len(df) < 70:
                raise ValueError(f"Insufficient data for {symbol}: {len(df)} days")
            
        except Exception as e:
            logger.error(f"Data fetch error for {symbol}: {e!s}")
            raise ValueError(f"Failed to fetch data for {symbol}")
        
        # Calculate features
        features_df = self._calculate_features(df)
        
        # Get current price
        current_price = float(df['Close'].iloc[-1])
        
        # Get dates
        dates = df.index[-60:].tolist()
        
        # Convert to numpy array (last 60 days)
        features = features_df.values[-60:]
        
        # Normalize features
        features = self._normalize_features(features)
        
        return features, current_price, dates
    
    def _calculate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators and features"""
        df = df.copy()
        
        # Basic price features
        df['returns'] = df['Close'].pct_change()
        df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Volatility
        df['volatility_5'] = df['returns'].rolling(5).std()
        df['volatility_20'] = df['returns'].rolling(20).std()
        
        # Moving averages
        df['sma_5'] = df['Close'].rolling(5).mean()
        df['sma_20'] = df['Close'].rolling(20).mean()
        df['sma_50'] = df['Close'].rolling(50).mean()
        
        # EMAs
        df['ema_12'] = df['Close'].ewm(span=12).mean()
        df['ema_26'] = df['Close'].ewm(span=26).mean()
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        df['rsi_14'] = 100 - (100 / (1 + rs))
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # Bollinger Bands
        df['bb_middle'] = df['Close'].rolling(20).mean()
        bb_std = df['Close'].rolling(20).std()
        df['bb_upper'] = df['bb_middle'] + (2 * bb_std)
        df['bb_lower'] = df['bb_middle'] - (2 * bb_std)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        
        # ATR
        high_low = df['High'] - df['Low']
        high_close = abs(df['High'] - df['Close'].shift())
        low_close = abs(df['Low'] - df['Close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr_14'] = tr.rolling(14).mean()
        
        # OBV
        obv = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()
        df['obv'] = obv
        
        # VWAP
        df['vwap'] = (df['Volume'] * (df['High'] + df['Low'] + df['Close']) / 3).cumsum() / df['Volume'].cumsum()
        
        # Momentum
        df['price_momentum_5'] = df['Close'] / df['Close'].shift(5) - 1
        df['price_momentum_20'] = df['Close'] / df['Close'].shift(20) - 1
        
        # Volume features
        df['volume_sma_20'] = df['Volume'].rolling(20).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_sma_20']
        
        # Range features
        df['high_low_range'] = (df['High'] - df['Low']) / df['Close']
        df['close_open_range'] = (df['Close'] - df['Open']) / df['Open']
        
        # Day of week scaled 0-1 (Monday blues to Friday profit booking)
        df['day_of_week'] = df.index.dayofweek / 6
        
        for col in df.columns:
            col_lower = col.lower()
            if col_lower in ['open', 'high', 'low', 'close']:
                # Normalize to percentage of close
                df[col_lower] = df[col] / df['Close'].iloc[-1]
        
        # Select and order features
        feature_cols = [
            'Open', 'High', 'Low', 'Close', 'Volume',
            'returns', 'log_returns', 'volatility_5', 'volatility_20',
            'sma_5', 'sma_20', 'sma_50', 'ema_12', 'ema_26',
            'rsi_14', 'macd', 'macd_signal', 'macd_hist',
            'bb_upper', 'bb_middle', 'bb_lower', 'bb_width',
            'atr_14', 'obv', 'vwap',
            'price_momentum_5', 'price_momentum_20',
            'volume_sma_20', 'volume_ratio',
            'high_low_range', 'close_open_range',
            'day_of_week'
        ]
        
        # Fill NaNs cleanly (pandas 3.0 removed method='ffill', so .ffill() dhaan use pannanum)
        df = df.ffill().fillna(0)
        
        # Ensure we have exactly 32 features
        result = df[feature_cols[:32]] if len(feature_cols) >= 32 else df[feature_cols]
        
        # Pad if necessary
        while result.shape[1] < 32:
            result[f'padding_{result.shape[1]}'] = 0
        
        return result
    
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """Normalize features using z-score normalization"""
        mean = features.mean(axis=0, keepdims=True)
        std = features.std(axis=0, keepdims=True) + 1e-8
        return (features - mean) / std
    
    def _convert_to_prices(self, predictions: np.ndarray, current_price: float) -> list[float]:
        """Convert normalized predictions back to prices"""
        # Predictions represent expected returns scaled
        # Scale factor based on typical daily return range
        scale = 0.02  # ~2% daily move max
        
        prices = []
        price = current_price
        for pred in predictions:
            # Each prediction is a normalized return
            change = pred * scale
            price = price * (1 + change)
            prices.append(price)
        
        return prices
    
    def _generate_prediction_dates(self, timeframe: str) -> list[str]:
        """Generate dates for predictions"""
        base_date = datetime.now()
        dates = []
        
        # Weekends skip panniduvom, Sat/Sun market closed!
        while len(dates) < settings.PREDICTION_HORIZON:
            base_date += timedelta(days=1)
            if base_date.weekday() < 5:  # Mon=0 .. Fri=4
                dates.append(base_date.strftime("%Y-%m-%d"))
        
        return dates
    
    def _calculate_feature_importance(self, features: np.ndarray) -> dict[str, float]:
        """Calculate simplified feature importance"""
        # Quick variance proxy for feature importance (full SHAP runs in ExplanationService)
        importance = {}
        for i, col in enumerate(self.feature_columns[:32]):
            var = np.var(features[:, i]) if i < features.shape[1] else 0
            importance[col] = round(float(var), 4)
        
        # Normalize and sort
        total = sum(importance.values()) + 1e-8
        importance = {k: round(v/total, 4) for k, v in importance.items()}
        
        # Return top 10
        sorted_importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10])
        return sorted_importance
    
    def _generate_explanation_text(
        self,
        symbol: str,
        result: dict[str, Any],
        feature_importance: dict[str, float],
        regime: str
    ) -> str:
        """Generate human-readable explanation"""
        direction = result["direction"]
        confidence = result["confidence"] * 100
        change = result["predicted_change_percent"]
        
        # Get top features
        top_features = list(feature_importance.keys())[:3]
        
        explanation = f"""
**{symbol} Prediction Analysis**

The ensemble model predicts a **{direction}** movement with **{confidence:.1f}%** confidence.
Expected price change: **{'+' if change > 0 else ''}{change:.2f}%** over the next {settings.PREDICTION_HORIZON} trading days.

**Market Regime**: {regime}
- This affects how the model weights its predictions, with the current regime favoring 
  {'trend-following Transformer signals' if 'Trend' in regime else 'mean-reversion LSTM signals'}.

**Key Drivers**:
1. **{top_features[0].replace('_', ' ').title()}** - Primary signal contributor
2. **{top_features[1].replace('_', ' ').title()}** - Supporting indicator
3. **{top_features[2].replace('_', ' ').title()}** - Contextual factor

**Model Confidence Breakdown**:
- Transformer (long-term patterns): {result['model_weights']['transformer']*100:.1f}%
- LSTM (short-term momentum): {result['model_weights']['lstm']*100:.1f}%

**Risk Note**: Prediction uncertainty is {result['uncertainty']:.4f}. Higher uncertainty 
suggests more volatile conditions and potential for larger prediction errors.
        """.strip()
        
        return explanation
