"""
Feature Engineering Module

Generates technical indicators and features for ML models.
Includes RSI, MACD, Bollinger Bands, ATR, and more.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from loguru import logger
from tqdm import tqdm


class FeatureEngineering:
    """
    Generates technical indicators and features for stock prediction.
    
    Features include:
    - Price-based: returns, log returns, normalized prices
    - Moving averages: SMA, EMA with multiple windows
    - Momentum: RSI, MACD, rate of change
    - Volatility: ATR, Bollinger Bands, historical volatility
    - Volume: OBV, volume moving averages
    - Pattern: candlestick patterns (simplified)
    """
    
    def __init__(self, sequence_length: int = 60, prediction_horizon: int = 5):
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        
        # Feature groups for reference
        self.feature_groups = {
            "price": ["open_norm", "high_norm", "low_norm", "close_norm"],
            "returns": ["returns", "log_returns", "returns_5d", "returns_20d"],
            "sma": ["sma_5", "sma_10", "sma_20", "sma_50"],
            "ema": ["ema_12", "ema_26"],
            "momentum": ["rsi_14", "rsi_7", "momentum_5", "momentum_20", "roc_10"],
            "macd": ["macd", "macd_signal", "macd_hist"],
            "volatility": ["volatility_5", "volatility_20", "atr_14", "atr_norm"],
            "bollinger": ["bb_upper", "bb_lower", "bb_width", "bb_position"],
            "volume": ["volume_norm", "volume_sma_20", "volume_ratio", "obv_norm"],
            "trend": ["trend_strength", "adx_14"],
            "temporal": ["day_of_week", "month", "quarter"]
        }
    
    def calculate_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all technical features for a DataFrame.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with features added
        """
        df = df.copy()
        
        # Step-by-step indicator pipeline - order matters since later ones reuse earlier cols
        df = self._add_normalized_prices(df)
        df = self._add_returns(df)
        df = self._add_moving_averages(df)
        df = self._add_momentum_indicators(df)
        df = self._add_volatility_indicators(df)
        df = self._add_bollinger_bands(df)
        df = self._add_volume_indicators(df)
        df = self._add_trend_indicators(df)
        df = self._add_temporal_features(df)
        
        # Targets last, kandippa shift(-horizon) only touches labels
        df = self._add_targets(df)
        
        return df
    
    def _add_normalized_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize OHLC prices relative to close"""
        for col in ['open', 'high', 'low', 'close']:
            df[f'{col}_norm'] = df[col] / df['close']
        return df
    
    def _add_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add return-based features"""
        # Daily returns
        df['returns'] = df['close'].pct_change()
        
        # Log returns
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Multi-day returns
        for days in [5, 10, 20]:
            df[f'returns_{days}d'] = df['close'].pct_change(days)
        
        return df
    
    def _add_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add SMA and EMA features"""
        # Simple Moving Averages
        for window in [5, 10, 20, 50]:
            df[f'sma_{window}'] = df['close'].rolling(window).mean()
            # Normalized relative to current price
            df[f'sma_{window}_norm'] = df[f'sma_{window}'] / df['close']
        
        # Exponential Moving Averages
        for span in [12, 26]:
            df[f'ema_{span}'] = df['close'].ewm(span=span).mean()
            df[f'ema_{span}_norm'] = df[f'ema_{span}'] / df['close']
        
        # SMA crossovers
        df['sma_5_20_cross'] = (df['sma_5'] > df['sma_20']).astype(int)
        df['sma_20_50_cross'] = (df['sma_20'] > df['sma_50']).astype(int)
        
        return df
    
    def _add_momentum_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add momentum indicators"""
        # RSI
        for period in [7, 14]:
            df[f'rsi_{period}'] = self._calculate_rsi(df['close'], period) / 100
        
        # MACD
        ema_12 = df['close'].ewm(span=12).mean()
        ema_26 = df['close'].ewm(span=26).mean()
        df['macd'] = (ema_12 - ema_26) / df['close']
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # Momentum (rate of change)
        for period in [5, 10, 20]:
            df[f'momentum_{period}'] = df['close'].pct_change(period)
        
        # Rate of Change
        df['roc_10'] = (df['close'] - df['close'].shift(10)) / df['close'].shift(10)
        
        # Williams %R
        for period in [14]:
            highest = df['high'].rolling(period).max()
            lowest = df['low'].rolling(period).min()
            df[f'williams_r_{period}'] = (highest - df['close']) / (highest - lowest + 1e-8)
        
        return df
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.rolling(period).mean()
        avg_loss = loss.rolling(period).mean()
        
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _add_volatility_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility indicators"""
        # Historical volatility
        for window in [5, 10, 20]:
            df[f'volatility_{window}'] = df['returns'].rolling(window).std()
        
        # ATR (Average True Range)
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift())
        low_close = abs(df['low'] - df['close'].shift())
        
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr_14'] = tr.rolling(14).mean()
        df['atr_norm'] = df['atr_14'] / df['close']
        
        # Normalized ATR
        df['natr_14'] = (df['atr_14'] / df['close']) * 100
        
        return df
    
    def _add_bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add Bollinger Band indicators"""
        period = 20
        num_std = 2
        
        sma = df['close'].rolling(period).mean()
        std = df['close'].rolling(period).std()
        
        df['bb_upper'] = (sma + num_std * std) / df['close']
        df['bb_lower'] = (sma - num_std * std) / df['close']
        df['bb_middle'] = sma / df['close']
        df['bb_width'] = (df['bb_upper'] - df['bb_lower'])
        
        # Where price sits inside the bands (0 = bottom band, 1 = top band)
        df['bb_position'] = (df['close'] - (sma - num_std * std)) / (2 * num_std * std + 1e-8)
        df['bb_position'] = df['bb_position'].clip(0, 1)
        
        return df
    
    def _add_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based indicators"""
        # Normalize volume
        df['volume_norm'] = df['volume'] / df['volume'].rolling(50).mean()
        
        # Volume moving average
        df['volume_sma_20'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / (df['volume_sma_20'] + 1)
        
        # On-Balance Volume (OBV)
        obv = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
        df['obv'] = obv
        df['obv_norm'] = (obv - obv.rolling(50).mean()) / (obv.rolling(50).std() + 1e-8)
        
        # Volume-Price Trend
        df['vpt'] = ((df['close'].pct_change()) * df['volume']).cumsum()
        
        # Money Flow Index (simplified)
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        money_flow = typical_price * df['volume']
        positive_flow = money_flow.where(typical_price > typical_price.shift(), 0).rolling(14).sum()
        negative_flow = money_flow.where(typical_price < typical_price.shift(), 0).rolling(14).sum()
        df['mfi_14'] = 100 - (100 / (1 + positive_flow / (negative_flow + 1e-10)))
        df['mfi_14'] = df['mfi_14'] / 100  # Normalize
        
        return df
    
    def _add_trend_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add trend indicators"""
        # Trend strength (simplified ADX-like)
        up_move = df['high'] - df['high'].shift()
        down_move = df['low'].shift() - df['low']
        
        plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0)
        
        atr = df['atr_14']
        plus_di = 100 * (plus_dm.rolling(14).sum() / (atr.rolling(14).sum() + 1e-8))
        minus_di = 100 * (minus_dm.rolling(14).sum() / (atr.rolling(14).sum() + 1e-8))
        
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-8)
        df['adx_14'] = dx.rolling(14).mean() / 100  # Normalize
        
        # Trend strength (using price vs MA)
        df['trend_strength'] = (df['close'] - df['sma_50']) / (df['sma_50'] + 1e-8)
        
        # Price position in range
        highest_20 = df['high'].rolling(20).max()
        lowest_20 = df['low'].rolling(20).min()
        df['price_position_20'] = (df['close'] - lowest_20) / (highest_20 - lowest_20 + 1e-8)
        
        return df
    
    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features"""
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            
            # Day of week (normalized 0-1)
            df['day_of_week'] = df['date'].dt.dayofweek / 4
            
            # Month (normalized 0-1)
            df['month'] = (df['date'].dt.month - 1) / 11
            
            # Quarter (normalized 0-1)
            df['quarter'] = (df['date'].dt.quarter - 1) / 3
            
            # Is month end
            df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
        
        return df
    
    def _add_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add prediction targets"""
        # Future returns at different horizons
        for horizon in [1, 2, 3, 4, 5]:
            df[f'target_{horizon}d'] = df['close'].shift(-horizon) / df['close'] - 1
        
        # Main target (5-day forward return)
        df['target'] = df['target_5d']
        
        # Direction target
        df['target_direction'] = (df['target'] > 0).astype(int)
        
        return df
    
    def get_feature_list(self) -> List[str]:
        """Get list of all feature columns"""
        features = []
        
        # Price features
        features.extend(['open_norm', 'high_norm', 'low_norm', 'close_norm'])
        
        # Return features
        features.extend(['returns', 'log_returns', 'returns_5d', 'returns_10d', 'returns_20d'])
        
        # Moving averages
        features.extend(['sma_5_norm', 'sma_10_norm', 'sma_20_norm', 'sma_50_norm'])
        features.extend(['ema_12_norm', 'ema_26_norm'])
        features.extend(['sma_5_20_cross', 'sma_20_50_cross'])
        
        # Momentum
        features.extend(['rsi_7', 'rsi_14', 'momentum_5', 'momentum_10', 'momentum_20'])
        features.extend(['macd', 'macd_signal', 'macd_hist', 'roc_10', 'williams_r_14'])
        
        # Volatility
        features.extend(['volatility_5', 'volatility_10', 'volatility_20', 'atr_norm', 'natr_14'])
        
        # Bollinger
        features.extend(['bb_upper', 'bb_lower', 'bb_width', 'bb_position'])
        
        # Volume
        features.extend(['volume_norm', 'volume_ratio', 'obv_norm', 'mfi_14'])
        
        # Trend
        features.extend(['adx_14', 'trend_strength', 'price_position_20'])
        
        # Temporal
        features.extend(['day_of_week', 'month', 'quarter', 'is_month_end'])
        
        return features
    
    def prepare_sequences(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequences for training.
        
        Args:
            df: DataFrame with features and targets
            feature_cols: List of feature columns to use
            
        Returns:
            X: Feature sequences (samples, sequence_length, features)
            y: Targets (samples, prediction_horizon)
        """
        if feature_cols is None:
            feature_cols = self.get_feature_list()
        
        # Filter to available columns
        available_cols = [c for c in feature_cols if c in df.columns]
        
        if len(available_cols) < len(feature_cols):
            missing = set(feature_cols) - set(available_cols)
            logger.warning(f"Missing {len(missing)} features: {list(missing)[:5]}...")
        
        # Get feature matrix
        features = df[available_cols].values
        
        # Get targets (5-step horizon)
        target_cols = [f'target_{h}d' for h in range(1, self.prediction_horizon + 1)]
        targets = df[target_cols].values
        
        # Slide a window of sequence_length days across the timeline
        X, y = [], []
        
        for i in range(len(df) - self.sequence_length - self.prediction_horizon + 1):
            X.append(features[i:i + self.sequence_length])
            y.append(targets[i + self.sequence_length - 1])
        
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def main():
    """Main function for feature engineering"""
    from data_ingestion import DataIngestion
    
    logger.info("Starting feature engineering...")
    
    # Load data
    ingestion = DataIngestion(data_dir="./data")
    
    # Get sample data
    print("\n📊 Fetching sample data...")
    df = ingestion.fetch_single_symbol("AAPL", period="2y")
    
    if df is None:
        print("Failed to fetch data")
        return
    
    # Calculate features
    print("\n🔧 Engineering features...")
    fe = FeatureEngineering()
    df_features = fe.calculate_all_features(df)
    
    # Prepare sequences
    print("\n📦 Preparing sequences...")
    X, y = fe.prepare_sequences(df_features)
    
    # Print summary
    print("\n" + "="*50)
    print("📈 Feature Engineering Summary")
    print("="*50)
    print(f"Original rows: {len(df)}")
    print(f"Features generated: {len(fe.get_feature_list())}")
    print(f"Sequences created: {len(X)}")
    print(f"Sequence shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print("="*50)
    
    # Show sample features
    print("\nSample features:")
    for group, cols in fe.feature_groups.items():
        print(f"  {group}: {len(cols)} features")


if __name__ == "__main__":
    main()
