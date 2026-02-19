"""
Quant Backtesting Engine - Institutional-style strategy backtester.
Walk-forward optimization with transaction costs and slippage.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from loguru import logger


@dataclass
class Trade:
    entry_date: datetime
    exit_date: Optional[datetime]
    symbol: str
    direction: int  # 1 = long, -1 = short
    entry_price: float
    exit_price: Optional[float]
    quantity: float
    pnl: float = 0.0
    pnl_percent: float = 0.0


@dataclass
class BacktestResult:
    symbol: str
    start_date: datetime
    end_date: datetime
    initial_capital: float
    final_capital: float
    total_return: float
    annualized_return: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    num_trades: int
    avg_trade_pnl: float
    equity_curve: List[Dict]
    trades: List[Dict]


class BacktestEngine:
    """Institutional-style backtesting engine with transaction cost modeling."""
    
    def __init__(
        self,
        initial_capital: float = 100000,
        commission_rate: float = 0.001,
        slippage_rate: float = 0.0005,
        position_sizing: str = "fixed_fraction"
    ):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
        self.position_sizing = position_sizing
        
        self.capital = initial_capital
        self.positions: Dict[str, Trade] = {}
        self.trades: List[Trade] = []
        self.equity_curve: List[Dict] = []
    
    def run_backtest(
        self,
        prices: pd.DataFrame,
        signals: pd.Series,
        position_size: float = 0.1
    ) -> BacktestResult:
        """
        Run backtest with given signals.
        
        Args:
            prices: OHLCV DataFrame with datetime index
            signals: Series of signals (1=buy, -1=sell, 0=hold)
            position_size: Fraction of capital per trade
        """
        self.capital = self.initial_capital
        self.positions = {}
        self.trades = []
        self.equity_curve = []
        
        symbol = prices.get('symbol', ['UNKNOWN'])[0] if 'symbol' in prices.columns else 'UNKNOWN'
        
        for i, (date, row) in enumerate(prices.iterrows()):
            current_price = row['Close'] if 'Close' in row else row['close']
            signal = signals.iloc[i] if i < len(signals) else 0
            
            # Mark-to-market the current portfolio before acting on today's signal
            position_value = self._calculate_position_value(current_price)
            total_equity = self.capital + position_value
            
            # Log daily equity snapshot
            self.equity_curve.append({
                'date': date.isoformat() if hasattr(date, 'isoformat') else str(date),
                'equity': total_equity,
                'capital': self.capital,
                'position_value': position_value
            })
            
            # Entry/exit logic (long-only close or flip on -1)
            if signal == 1 and symbol not in self.positions:
                self._open_position(symbol, date, current_price, 1, position_size)
            elif signal == -1 and symbol in self.positions:
                self._close_position(symbol, date, current_price)
            elif signal == -1 and symbol not in self.positions:
                self._open_position(symbol, date, current_price, -1, position_size)
        
        # Square off any open positions on the final candle (ellam settle panniduvom)
        if len(prices) > 0:
            last_date = prices.index[-1]
            last_price = prices['Close'].iloc[-1] if 'Close' in prices.columns else prices['close'].iloc[-1]
            for sym in list(self.positions.keys()):
                self._close_position(sym, last_date, last_price)
        
        return self._generate_result(symbol, prices)
    
    def _open_position(self, symbol: str, date, price: float, direction: int, size_frac: float):
        slippage = price * self.slippage_rate * direction
        entry_price = price + slippage
        
        position_value = self.capital * size_frac
        commission = position_value * self.commission_rate
        quantity = (position_value - commission) / entry_price
        
        self.capital -= position_value
        
        self.positions[symbol] = Trade(
            entry_date=date, exit_date=None, symbol=symbol,
            direction=direction, entry_price=entry_price,
            exit_price=None, quantity=quantity
        )
    
    def _close_position(self, symbol: str, date, price: float):
        if symbol not in self.positions:
            return
        
        trade = self.positions[symbol]
        slippage = price * self.slippage_rate * (-trade.direction)
        exit_price = price + slippage
        
        gross_pnl = (exit_price - trade.entry_price) * trade.quantity * trade.direction
        commission = abs(exit_price * trade.quantity) * self.commission_rate
        net_pnl = gross_pnl - commission
        
        trade.exit_date = date
        trade.exit_price = exit_price
        trade.pnl = net_pnl
        trade.pnl_percent = net_pnl / (trade.entry_price * trade.quantity) * 100
        
        self.capital += (trade.entry_price * trade.quantity * trade.direction) + net_pnl
        self.trades.append(trade)
        del self.positions[symbol]
    
    def _calculate_position_value(self, current_price: float) -> float:
        value = 0
        for trade in self.positions.values():
            unrealized = (current_price - trade.entry_price) * trade.quantity * trade.direction
            value += trade.entry_price * trade.quantity + unrealized
        return value
    
    def _generate_result(self, symbol: str, prices: pd.DataFrame) -> BacktestResult:
        if not self.equity_curve:
            return BacktestResult(
                symbol=symbol, start_date=datetime.now(), end_date=datetime.now(),
                initial_capital=self.initial_capital, final_capital=self.capital,
                total_return=0, annualized_return=0, sharpe_ratio=0, sortino_ratio=0,
                max_drawdown=0, win_rate=0, profit_factor=0, num_trades=0,
                avg_trade_pnl=0, equity_curve=[], trades=[]
            )
        
        equity = [e['equity'] for e in self.equity_curve]
        final_equity = equity[-1] if equity else self.initial_capital
        total_return = (final_equity - self.initial_capital) / self.initial_capital
        
        days = len(equity)
        annualized_return = ((1 + total_return) ** (252 / max(days, 1))) - 1 if days > 0 else 0
        
        # Calculate Sharpe
        equity_series = pd.Series(equity)
        returns = equity_series.pct_change().dropna()
        sharpe = returns.mean() / (returns.std() + 1e-8) * np.sqrt(252) if len(returns) > 0 else 0
        
        # Sortino
        downside = returns[returns < 0]
        sortino = returns.mean() / (downside.std() + 1e-8) * np.sqrt(252) if len(downside) > 0 else 0
        
        # Max drawdown
        running_max = equity_series.cummax()
        drawdown = (equity_series - running_max) / running_max
        max_dd = abs(drawdown.min()) if len(drawdown) > 0 else 0
        
        # Trade stats
        winning = [t for t in self.trades if t.pnl > 0]
        losing = [t for t in self.trades if t.pnl <= 0]
        win_rate = len(winning) / len(self.trades) if self.trades else 0
        
        gross_profit = sum(t.pnl for t in winning)
        gross_loss = abs(sum(t.pnl for t in losing))
        profit_factor = gross_profit / (gross_loss + 1e-8)
        
        avg_pnl = sum(t.pnl for t in self.trades) / len(self.trades) if self.trades else 0
        
        return BacktestResult(
            symbol=symbol,
            start_date=prices.index[0] if len(prices) > 0 else datetime.now(),
            end_date=prices.index[-1] if len(prices) > 0 else datetime.now(),
            initial_capital=self.initial_capital,
            final_capital=final_equity,
            total_return=total_return,
            annualized_return=annualized_return,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_dd,
            win_rate=win_rate,
            profit_factor=profit_factor,
            num_trades=len(self.trades),
            avg_trade_pnl=avg_pnl,
            equity_curve=self.equity_curve,
            trades=[{'entry': str(t.entry_date), 'exit': str(t.exit_date), 
                     'pnl': t.pnl, 'pnl_pct': t.pnl_percent} for t in self.trades]
        )


if __name__ == "__main__":
    import yfinance as yf
    
    df = yf.Ticker("AAPL").history(period="1y")
    
    # Simple momentum signals
    sma_fast = df['Close'].rolling(10).mean()
    sma_slow = df['Close'].rolling(30).mean()
    signals = pd.Series(0, index=df.index)
    signals[sma_fast > sma_slow] = 1
    signals[sma_fast < sma_slow] = -1
    
    engine = BacktestEngine(initial_capital=100000)
    result = engine.run_backtest(df, signals, position_size=0.2)
    
    print(f"Total Return: {result.total_return*100:.2f}%")
    print(f"Sharpe: {result.sharpe_ratio:.2f}")
    print(f"Max DD: {result.max_drawdown*100:.2f}%")
    print(f"Win Rate: {result.win_rate*100:.1f}%")
    print(f"Trades: {result.num_trades}")
