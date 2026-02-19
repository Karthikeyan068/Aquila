"""
Quant Risk Metrics Module

VaR, CVaR, Sharpe, Sortino, Drawdown, EWMA vol — portfolio risk paaka ellaa key numbers-um inga irukku.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class RiskMetricsResult:
    symbol: str
    var_1day_95: float
    var_5day_95: float
    cvar_95: float
    max_drawdown: float
    max_drawdown_duration: int
    sharpe_ratio: float
    sortino_ratio: float
    volatility_annual: float
    volatility_forecast: float
    beta: Optional[float] = None


class RiskMetricsCalculator:
    def __init__(self, risk_free_rate: float = 0.05, trading_days: int = 252):
        self.risk_free_rate = risk_free_rate
        self.trading_days = trading_days
        self.daily_rf = risk_free_rate / trading_days
    
    def calculate_all_metrics(self, prices: pd.Series, market_returns: Optional[pd.Series] = None) -> RiskMetricsResult:
        returns = prices.pct_change().dropna()
        
        var_1d_95 = self.calculate_var(returns, 0.95, 1)
        var_5d_95 = self.calculate_var(returns, 0.95, 5)
        cvar_95 = self.calculate_cvar(returns, 0.95)
        max_dd, max_dd_dur = self.calculate_max_drawdown(prices)
        sharpe = self.calculate_sharpe_ratio(returns)
        sortino = self.calculate_sortino_ratio(returns)
        vol_annual = returns.std() * np.sqrt(self.trading_days)
        vol_forecast = returns.ewm(span=20).std().iloc[-1] * np.sqrt(self.trading_days)
        beta = self.calculate_beta(returns, market_returns) if market_returns is not None else None
        
        return RiskMetricsResult("", var_1d_95, var_5d_95, cvar_95, max_dd, max_dd_dur, 
                                  sharpe, sortino, vol_annual, vol_forecast, beta)
    
    def calculate_var(self, returns: pd.Series, confidence: float = 0.95, horizon: int = 1) -> float:
        # Historical + Parametric VaR average edupom, safer estimate kidaikum
        historical_var = np.percentile(returns, (1 - confidence) * 100)
        mu, sigma = returns.mean(), returns.std()
        parametric_var = mu + stats.norm.ppf(1 - confidence) * sigma
        return (abs(historical_var) + abs(parametric_var)) / 2 * np.sqrt(horizon)
    
    def calculate_cvar(self, returns: pd.Series, confidence: float = 0.95) -> float:
        # Tail risk: VaR threshold-a thaandi pona average loss evlo nu paapom
        var_threshold = np.percentile(returns, (1 - confidence) * 100)
        tail_returns = returns[returns <= var_threshold]
        return abs(tail_returns.mean()) if len(tail_returns) > 0 else 0
    
    def calculate_max_drawdown(self, prices: pd.Series) -> Tuple[float, int]:
        # Peak-to-trough worst fall and adhukku recovery aaga evlo days aachu
        running_max = prices.cummax()
        drawdown = (prices - running_max) / running_max
        max_dd = abs(drawdown.min())
        is_in_dd = prices < running_max
        dd_groups = (~is_in_dd).cumsum()
        dd_durations = is_in_dd.groupby(dd_groups).sum()
        max_duration = int(dd_durations.max()) if len(dd_durations) > 0 else 0
        return max_dd, max_duration
    
    def calculate_sharpe_ratio(self, returns: pd.Series) -> float:
        if returns.std() == 0:
            return 0
        excess = returns - self.daily_rf
        return (excess.mean() / excess.std()) * np.sqrt(self.trading_days)
    
    def calculate_sortino_ratio(self, returns: pd.Series) -> float:
        excess = returns - self.daily_rf
        downside = excess[excess < 0]
        if len(downside) == 0 or downside.std() == 0:
            return float('inf') if excess.mean() > 0 else 0
        return (excess.mean() * self.trading_days) / (downside.std() * np.sqrt(self.trading_days))
    
    def calculate_beta(self, returns: pd.Series, market_returns: pd.Series) -> Optional[float]:
        aligned = pd.concat([returns, market_returns], axis=1, join='inner').dropna()
        if len(aligned) < 30:
            return None
        aligned.columns = ['stock', 'market']
        cov = aligned['stock'].cov(aligned['market'])
        var = aligned['market'].var()
        return cov / var if var != 0 else None


if __name__ == "__main__":
    import yfinance as yf
    ticker = yf.Ticker("AAPL")
    df = ticker.history(period="2y")
    calc = RiskMetricsCalculator()
    metrics = calc.calculate_all_metrics(df['Close'])
    print(f"VaR 1d 95%: {metrics.var_1day_95*100:.2f}%")
    print(f"Max Drawdown: {metrics.max_drawdown*100:.2f}%")
    print(f"Sharpe: {metrics.sharpe_ratio:.2f}")
