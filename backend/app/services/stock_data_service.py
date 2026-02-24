"""
Stock Data Service - Fetches real market data using yfinance.

Provides real-time and historical stock data for multiple markets.
"""

from datetime import datetime
from typing import Any

import yfinance as yf
from loguru import logger

# Exchange suffixes yfinance expects (Indian stocks-ku .NS / .BO podanum)
MARKET_SUFFIXES = {
    'US': '',           # US stocks have no suffix
    'BSE': '.BO',       # Bombay Stock Exchange
    'NSE': '.NS',       # National Stock Exchange (India)
    'LSE': '.L',        # London Stock Exchange
    'TSE': '.T',        # Tokyo Stock Exchange
    'HKEX': '.HK',      # Hong Kong Stock Exchange
    'ASX': '.AX',       # Australian Stock Exchange
}

# Currency by market
MARKET_CURRENCIES = {
    'US': {'symbol': '$', 'code': 'USD'},
    'BSE': {'symbol': '₹', 'code': 'INR'},
    'NSE': {'symbol': '₹', 'code': 'INR'},
    'LSE': {'symbol': '£', 'code': 'GBP'},
    'TSE': {'symbol': '¥', 'code': 'JPY'},
    'HKEX': {'symbol': 'HK$', 'code': 'HKD'},
    'ASX': {'symbol': 'A$', 'code': 'AUD'},
}


class StockDataService:
    """Service for fetching real stock data from yfinance."""
    
    def __init__(self):
        self._cache = {}
        self._cache_ttl = 60  # 1 min cache - romba adikkadi hit panna koodadhu
    
    def _get_yf_symbol(self, symbol: str, market: str) -> str:
        """Convert symbol to yfinance format with market suffix."""
        suffix = MARKET_SUFFIXES.get(market.upper(), '')
        return f"{symbol.upper()}{suffix}"
    
    def get_stock_data(self, symbol: str, market: str = 'US') -> dict[str, Any]:
        """
        Fetch current stock data from yfinance.
        
        Args:
            symbol: Stock ticker symbol
            market: Market identifier (US, BSE, NSE, LSE, etc.)
            
        Returns:
            Dict with current price, change, volume, and other data
        """
        try:
            yf_symbol = self._get_yf_symbol(symbol, market)
            logger.info(f"Fetching data for {yf_symbol}")
            
            ticker = yf.Ticker(yf_symbol)
            
            # Get current data
            info = ticker.info
            hist = ticker.history(period='5d')
            
            if hist.empty:
                raise ValueError(f"No data found for symbol: {symbol}")
            
            current_price = hist['Close'].iloc[-1]
            prev_close = hist['Close'].iloc[-2] if len(hist) > 1 else current_price
            change_percent = ((current_price - prev_close) / prev_close) * 100
            
            currency = MARKET_CURRENCIES.get(market.upper(), MARKET_CURRENCIES['US'])
            
            return {
                'symbol': symbol.upper(),
                'market': market.upper(),
                'current_price': round(float(current_price), 2),
                'previous_close': round(float(prev_close), 2),
                'change_percent': round(float(change_percent), 2),
                'volume': int(hist['Volume'].iloc[-1]) if 'Volume' in hist else 0,
                'high': round(float(hist['High'].iloc[-1]), 2),
                'low': round(float(hist['Low'].iloc[-1]), 2),
                'open': round(float(hist['Open'].iloc[-1]), 2),
                'currency_symbol': currency['symbol'],
                'currency_code': currency['code'],
                'name': info.get('shortName', info.get('longName', symbol)),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error fetching stock data for {symbol}: {e!s}")
            raise ValueError(f"Could not fetch data for {symbol}: {e!s}")
    
    def get_historical_data(self, symbol: str, market: str = 'US', days: int = 30) -> list[dict]:
        """
        Fetch historical price data.
        
        Args:
            symbol: Stock ticker symbol
            market: Market identifier
            days: Number of days of history
            
        Returns:
            List of daily OHLCV data
        """
        try:
            yf_symbol = self._get_yf_symbol(symbol, market)
            ticker = yf.Ticker(yf_symbol)
            
            # Pick the tightest yfinance period that covers the requested days
            if days <= 5:
                period = '5d'
            elif days <= 30:
                period = '1mo'
            elif days <= 90:
                period = '3mo'
            elif days <= 180:
                period = '6mo'
            else:
                period = '1y'
            
            hist = ticker.history(period=period)
            
            if hist.empty:
                raise ValueError(f"No historical data for {symbol}")
            
            data = []
            for date, row in hist.iterrows():
                data.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'open': round(float(row['Open']), 2),
                    'high': round(float(row['High']), 2),
                    'low': round(float(row['Low']), 2),
                    'close': round(float(row['Close']), 2),
                    'volume': int(row['Volume'])
                })
            
            return data[-days:]  # Trim to exact day count asked by caller
            
        except Exception as e:
            logger.error(f"Error fetching historical data for {symbol}: {e!s}")
            raise ValueError(f"Could not fetch historical data for {symbol}")
    
    def get_watchlist_data(self, symbols: list[str], market: str = 'US') -> list[dict]:
        """
        Fetch data for multiple symbols (watchlist).
        
        Args:
            symbols: List of stock symbols
            market: Market identifier
            
        Returns:
            List of stock data dicts
        """
        results = []
        for symbol in symbols:
            try:
                data = self.get_stock_data(symbol, market)
                results.append(data)
            except Exception as e:
                logger.warning(f"Could not fetch {symbol}: {e!s}")
                continue
        return results
    
    def get_index_data(self, market: str = 'US') -> dict[str, Any]:
        """
        Fetch major index data for a market.
        
        Args:
            market: Market identifier
            
        Returns:
            Dict with index data
        """
        indices = {
            'US': '^GSPC',      # S&P 500
            'BSE': '^BSESN',    # SENSEX
            'NSE': '^NSEI',     # NIFTY 50
            'LSE': '^FTSE',     # FTSE 100
            'TSE': '^N225',     # Nikkei 225
            'HKEX': '^HSI',     # Hang Seng
            'ASX': '^AXJO',     # ASX 200
        }
        
        index_names = {
            'US': 'S&P 500',
            'BSE': 'SENSEX',
            'NSE': 'NIFTY 50',
            'LSE': 'FTSE 100',
            'TSE': 'Nikkei 225',
            'HKEX': 'Hang Seng',
            'ASX': 'ASX 200',
        }
        
        try:
            index_symbol = indices.get(market.upper(), '^GSPC')
            ticker = yf.Ticker(index_symbol)
            hist = ticker.history(period='5d')
            
            if hist.empty:
                raise ValueError(f"No index data for {market}")
            
            current = hist['Close'].iloc[-1]
            prev = hist['Close'].iloc[-2] if len(hist) > 1 else current
            change = ((current - prev) / prev) * 100
            currency = MARKET_CURRENCIES.get(market.upper(), MARKET_CURRENCIES['US'])
            
            return {
                'name': index_names.get(market.upper(), 'S&P 500'),
                'symbol': index_symbol,
                'current': round(float(current), 2),
                'change_percent': round(float(change), 2),
                'currency_symbol': currency['symbol'],
                'currency_code': currency['code'],
                'market': market.upper()
            }
            
        except Exception as e:
            logger.error(f"Error fetching index data for {market}: {e!s}")
            raise ValueError(f"Could not fetch index data for {market}")


# Singleton instance
stock_data_service = StockDataService()
