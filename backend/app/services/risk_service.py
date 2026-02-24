"""
Risk Service - Quantitative Risk Analysis

VaR, Max Drawdown, Sharpe, Sortino, EWMA vol — oru stock-la evalo risk irukku nu
institutional-style metrics vechu calculate panrom.
"""

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger
from scipy import stats

from ..core.config import settings


class RiskService:
    """
    Service for computing comprehensive risk metrics.
    
    Provides institutional-quality risk analytics including
    VaR, Sharpe ratio, max drawdown, and volatility forecasts.
    """
    
    def __init__(self):
        self.trading_days = settings.TRADING_DAYS_PER_YEAR
        self.risk_free_rate = settings.RISK_FREE_RATE
        
    async def analyze_risk(
        self,
        symbol: str,
        market: str = "us",
        lookback_days: int = 252,
        var_confidence: float = 0.95
    ) -> dict[str, Any]:
        """
        Calculate comprehensive risk metrics for a symbol.
        
        Args:
            symbol: Stock ticker symbol
            market: Market type
            lookback_days: Historical lookback period
            var_confidence: Confidence level for VaR
            
        Returns:
            Dictionary with risk metrics, rating, and warnings
        """
        # Fetch historical candles first
        df = await self._fetch_data(symbol, lookback_days)
        
        if df is None or len(df) < 30:
            raise ValueError(f"Insufficient data for {symbol}")
        
        # Daily percentage returns
        returns = df['Close'].pct_change().dropna()
        
        # Crunch all risk numbers in one go
        var_1day = self._calculate_var(returns, var_confidence, horizon=1)
        var_5day = self._calculate_var(returns, var_confidence, horizon=5)
        max_dd, max_dd_duration = self._calculate_max_drawdown(df['Close'])
        sharpe = self._calculate_sharpe_ratio(returns)
        sortino = self._calculate_sortino_ratio(returns)
        volatility_annual = self._calculate_annualized_volatility(returns)
        volatility_forecast = self._forecast_volatility(returns)
        beta = await self._calculate_beta(symbol, returns)
        
        # Package nicely for the API response
        risk_metrics = {
            "value_at_risk_1day": round(var_1day * 100, 4),
            "value_at_risk_5day": round(var_5day * 100, 4),
            "max_drawdown": round(max_dd * 100, 2),
            "max_drawdown_duration_days": max_dd_duration,
            "sharpe_ratio": round(sharpe, 4),
            "sortino_ratio": round(sortino, 4),
            "volatility_annual": round(volatility_annual * 100, 2),
            "volatility_forecast": round(volatility_forecast * 100, 2),
            "beta": round(beta, 4) if beta else None
        }
        
        # Calculate composite risk score
        risk_score = self._calculate_risk_score(risk_metrics)
        
        # Determine risk rating
        risk_rating = self._determine_risk_rating(risk_score)
        
        # Generate warnings
        warnings = self._generate_warnings(risk_metrics, returns)
        
        return {
            "symbol": symbol,
            "risk_metrics": risk_metrics,
            "risk_rating": risk_rating,
            "risk_score": round(risk_score, 1),
            "warnings": warnings,
            "timestamp": datetime.utcnow()
        }
    
    def _calculate_var(
        self,
        returns: pd.Series,
        confidence: float,
        horizon: int = 1
    ) -> float:
        """
        Calculate Value at Risk using multiple methods.
        
        Uses average of Historical and Parametric VaR.
        """
        # Blend Historical VaR + Parametric VaR so tail spikes & normal curve both get a say
        historical_var = np.percentile(returns, (1 - confidence) * 100)
        
        # Parametric VaR (assumes normal distribution)
        mu = returns.mean()
        sigma = returns.std()
        parametric_var = mu - stats.norm.ppf(confidence) * sigma
        
        # Average of both methods
        var = (abs(historical_var) + abs(parametric_var)) / 2
        
        # Scale daily VaR up by sqrt(time)
        var = var * np.sqrt(horizon)
        
        return var
    
    def _calculate_max_drawdown(self, prices: pd.Series) -> tuple[float, int]:
        """
        Calculate maximum drawdown and its duration.
        
        Returns:
            max_drawdown: Maximum peak-to-trough decline
            duration: Number of days in longest drawdown
        """
        # Calculate running maximum
        running_max = prices.cummax()
        
        # Calculate drawdown series
        drawdown = (prices - running_max) / running_max
        
        # Maximum drawdown
        max_dd = drawdown.min()
        
        # Calculate drawdown duration
        # Find periods where price is below previous high
        is_in_drawdown = prices < running_max
        
        # Calculate duration of each drawdown
        drawdown_groups = (~is_in_drawdown).cumsum()
        drawdown_durations = is_in_drawdown.groupby(drawdown_groups).sum()
        
        max_duration = int(drawdown_durations.max()) if len(drawdown_durations) > 0 else 0
        
        return abs(max_dd), max_duration
    
    def _calculate_sharpe_ratio(self, returns: pd.Series) -> float:
        """
        Calculate annualized Sharpe ratio.
        
        Sharpe = (Rp - Rf) / σp
        """
        # Annualize volatility
        annual_vol = returns.std() * np.sqrt(self.trading_days)
        
        # Daily risk-free rate
        daily_rf = self.risk_free_rate / self.trading_days
        annual_excess = (returns.mean() - daily_rf) * self.trading_days
        
        if annual_vol == 0:
            return 0
        
        return annual_excess / annual_vol
    
    def _calculate_sortino_ratio(self, returns: pd.Series) -> float:
        """
        Calculate Sortino ratio (uses downside deviation).
        
        Only considers negative returns for volatility.
        """
        # Downside returns only
        downside_returns = returns[returns < 0]
        
        if len(downside_returns) == 0:
            return float('inf')
        
        # Downside deviation (annualized)
        downside_std = downside_returns.std() * np.sqrt(self.trading_days)
        
        # Daily risk-free rate
        daily_rf = self.risk_free_rate / self.trading_days
        annual_excess = (returns.mean() - daily_rf) * self.trading_days
        
        if downside_std == 0:
            return float('inf')
        
        return annual_excess / downside_std
    
    def _calculate_annualized_volatility(self, returns: pd.Series) -> float:
        """Calculate annualized volatility"""
        return returns.std() * np.sqrt(self.trading_days)
    
    def _forecast_volatility(self, returns: pd.Series, window: int = 20) -> float:
        """
        Forecast volatility using EWMA approach.
        
        Uses exponentially weighted moving average for
        more responsive volatility estimation.
        """
        # Calculate EWMA volatility
        ewma_vol = returns.ewm(span=window).std().iloc[-1]
        
        # Recent volatility (last 5 days)
        recent_vol = returns.tail(5).std()
        
        # Blend 70% EWMA + 30% last-5-day vol so sudden market panic shows up fast
        forecast = 0.7 * ewma_vol + 0.3 * recent_vol
        
        # Annualize
        return forecast * np.sqrt(self.trading_days)
    
    async def _calculate_beta(
        self,
        symbol: str,
        stock_returns: pd.Series
    ) -> float | None:
        """Calculate beta relative to market (SPY)"""
        try:
            # Fetch SPY data
            end_date = datetime.now()
            start_date = end_date - timedelta(days=300)
            
            spy = yf.Ticker("SPY")
            spy_df = spy.history(start=start_date, end=end_date)
            
            if spy_df.empty:
                return None
            
            spy_returns = spy_df['Close'].pct_change().dropna()
            
            # Align dates
            aligned = pd.concat([stock_returns, spy_returns], axis=1, join='inner')
            aligned.columns = ['stock', 'market']
            aligned = aligned.dropna()
            
            if len(aligned) < 30:
                return None
            
            # Calculate beta
            covariance = aligned['stock'].cov(aligned['market'])
            market_variance = aligned['market'].var()
            
            if market_variance == 0:
                return None
            
            return covariance / market_variance
            
        except Exception as e:
            logger.warning(f"Beta calculation failed: {e!s}")
            return None
    
    def _calculate_risk_score(self, metrics: dict[str, Any]) -> float:
        """
        Calculate composite risk score (0-100).
        
        Higher score = higher risk.
        """
        score = 0
        
        # Each bucket gives 0-25 pts; total 0-100 (high score = romba risky!)
        # VaR contribution (0-25 points)
        var_1d = abs(metrics["value_at_risk_1day"])
        if var_1d > 5:
            score += 25
        elif var_1d > 3:
            score += 20
        elif var_1d > 2:
            score += 15
        elif var_1d > 1:
            score += 10
        else:
            score += 5
        
        # Max drawdown contribution (0-25 points)
        max_dd = abs(metrics["max_drawdown"])
        if max_dd > 40:
            score += 25
        elif max_dd > 25:
            score += 20
        elif max_dd > 15:
            score += 15
        elif max_dd > 10:
            score += 10
        else:
            score += 5
        
        # Volatility contribution (0-25 points)
        vol = metrics["volatility_annual"]
        if vol > 60:
            score += 25
        elif vol > 40:
            score += 20
        elif vol > 25:
            score += 15
        elif vol > 15:
            score += 10
        else:
            score += 5
        
        # Sharpe ratio contribution (0-25 points, inverse)
        sharpe = metrics["sharpe_ratio"]
        if sharpe < 0:
            score += 25
        elif sharpe < 0.5:
            score += 20
        elif sharpe < 1:
            score += 15
        elif sharpe < 1.5:
            score += 10
        else:
            score += 5
        
        return min(100, score)
    
    def _determine_risk_rating(self, score: float) -> str:
        """Determine risk rating from score"""
        if score >= 75:
            return "EXTREME"
        elif score >= 55:
            return "HIGH"
        elif score >= 35:
            return "MEDIUM"
        else:
            return "LOW"
    
    def _generate_warnings(
        self,
        metrics: dict[str, Any],
        returns: pd.Series
    ) -> list[str]:
        """Generate risk warnings based on metrics"""
        warnings = []
        
        # VaR warning
        if abs(metrics["value_at_risk_1day"]) > 3:
            warnings.append(
                f"High 1-day VaR of {metrics['value_at_risk_1day']:.2f}% - "
                "significant daily loss potential"
            )
        
        # Drawdown warning
        if metrics["max_drawdown"] > 20:
            warnings.append(
                f"Historical max drawdown of {metrics['max_drawdown']:.1f}% - "
                "asset has experienced significant declines"
            )
        
        # Volatility warning
        if metrics["volatility_annual"] > 40:
            warnings.append(
                f"High annualized volatility of {metrics['volatility_annual']:.1f}% - "
                "expect significant price swings"
            )
        
        # Sharpe warning
        if metrics["sharpe_ratio"] < 0.5:
            warnings.append(
                f"Low Sharpe ratio of {metrics['sharpe_ratio']:.2f} - "
                "poor risk-adjusted returns historically"
            )
        
        # Recent volatility spike
        recent_vol = returns.tail(10).std() * np.sqrt(self.trading_days) * 100
        if recent_vol > metrics["volatility_annual"] * 1.5:
            warnings.append(
                "Recent volatility spike detected - "
                f"current: {recent_vol:.1f}% vs historical: {metrics['volatility_annual']:.1f}%"
            )
        
        # Negative momentum
        if returns.tail(5).sum() < -0.05:
            warnings.append(
                "Negative short-term momentum - "
                f"5-day return: {returns.tail(5).sum()*100:.1f}%"
            )
        
        return warnings
    
    async def _fetch_data(
        self,
        symbol: str,
        lookback_days: int
    ) -> pd.DataFrame | None:
        """Fetch historical data for symbol"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=lookback_days + 30)  # Extra buffer for weekends/holidays
            
            ticker = yf.Ticker(symbol)
            df = ticker.history(start=start_date, end=end_date)
            
            if df.empty:
                return None
            
            return df[-lookback_days:]
            
        except Exception as e:
            logger.error(f"Data fetch error for {symbol}: {e!s}")
            return None
