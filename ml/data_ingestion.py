"""
Data Ingestion Module - Stock Data Fetching

Fetches real stock data from Yahoo Finance and Alpha Vantage.
Handles multiple markets, missing data, and stock splits.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json
from loguru import logger
from tqdm import tqdm
import time


class DataIngestion:
    """
    Handles fetching and preprocessing of stock market data.
    
    Supports:
    - Multiple markets (US, EU, Asia)
    - Historical data with adjustments for splits/dividends
    - Batch processing for multiple symbols
    - Data validation and cleaning
    """
    
    # Market-specific symbol suffixes
    MARKET_SUFFIXES = {
        "us": "",
        "eu": {
            "uk": ".L",
            "de": ".DE",
            "fr": ".PA",
        },
        "asia": {
            "jp": ".T",
            "hk": ".HK",
            "in": ".NS",
        }
    }
    
    # Default symbols for different markets
    DEFAULT_SYMBOLS = {
        "us": [
            "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM",
            "V", "UNH", "XOM", "JNJ", "WMT", "PG", "MA", "HD", "CVX", "BAC",
            "ABBV", "KO", "PFE", "COST", "MRK", "AVGO", "PEP", "TMO", "CSCO",
            "MCD", "ACN", "ABT", "DHR", "NKE", "CMCSA", "VZ", "ADBE", "INTC"
        ],
        "indices": ["SPY", "QQQ", "DIA", "IWM", "VTI"],
        "sectors": ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]
    }
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.raw_dir.mkdir(exist_ok=True)
        self.processed_dir.mkdir(exist_ok=True)
    
    def fetch_single_symbol(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        period: str = "2y"
    ) -> Optional[pd.DataFrame]:
        """
        Fetch historical data for a single symbol.
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            period: Alternative to dates (e.g., '2y', '5y')
            
        Returns:
            DataFrame with OHLCV data or None if failed
        """
        try:
            ticker = yf.Ticker(symbol)
            
            if start_date and end_date:
                df = ticker.history(start=start_date, end=end_date, auto_adjust=True)
            else:
                df = ticker.history(period=period, auto_adjust=True)
            
            if df.empty:
                logger.warning(f"No data returned for {symbol}")
                return None
            
            # Lowercase column names so we don't trip over casing later
            df.columns = df.columns.str.lower()
            
            df['symbol'] = symbol
            
            # Pull date out of index into a regular column
            df = df.reset_index()
            df = df.rename(columns={'Date': 'date', 'Datetime': 'date'})
            
            df['date'] = pd.to_datetime(df['date'])
            
            # Dividends & splits clutter the feature pipeline, thookidalam
            if 'dividends' in df.columns:
                df = df.drop(columns=['dividends', 'stock splits'], errors='ignore')
            
            logger.info(f"Fetched {len(df)} days for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching {symbol}: {str(e)}")
            return None
    
    def fetch_multiple_symbols(
        self,
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        period: str = "2y",
        delay: float = 0.1
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for multiple symbols with rate limiting.
        
        Args:
            symbols: List of ticker symbols
            start_date: Start date
            end_date: End date
            period: Alternative period string
            delay: Delay between requests (seconds)
            
        Returns:
            Dictionary mapping symbol to DataFrame
        """
        results = {}
        
        for symbol in tqdm(symbols, desc="Fetching stocks"):
            df = self.fetch_single_symbol(symbol, start_date, end_date, period)
            if df is not None:
                results[symbol] = df
            
            # Small pause so Yahoo Finance doesn't rate-limit us (block aayita kashtam)
            time.sleep(delay)
        
        logger.info(f"Successfully fetched {len(results)}/{len(symbols)} symbols")
        return results
    
    def fetch_training_dataset(
        self,
        symbols: Optional[List[str]] = None,
        years: int = 5
    ) -> pd.DataFrame:
        """
        Fetch comprehensive training dataset.
        
        Args:
            symbols: List of symbols (uses defaults if None)
            years: Number of years of history
            
        Returns:
            Combined DataFrame with all symbols
        """
        if symbols is None:
            symbols = self.DEFAULT_SYMBOLS["us"] + self.DEFAULT_SYMBOLS["indices"]
        
        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=years*365)).strftime("%Y-%m-%d")
        
        logger.info(f"Fetching training data for {len(symbols)} symbols from {start_date} to {end_date}")
        
        all_data = self.fetch_multiple_symbols(symbols, start_date, end_date)
        
        if not all_data:
            raise ValueError("No data fetched for any symbol")
        
        # Combine all DataFrames
        combined = pd.concat(all_data.values(), ignore_index=True)
        
        # Sort by symbol and date
        combined = combined.sort_values(['symbol', 'date']).reset_index(drop=True)
        
        logger.info(f"Combined dataset: {len(combined)} rows, {combined['symbol'].nunique()} symbols")
        
        return combined
    
    def validate_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """
        Validate and clean data.
        
        Returns:
            Cleaned DataFrame and dictionary of issue counts
        """
        issues = {
            "missing_values": 0,
            "zero_volume": 0,
            "negative_prices": 0,
            "outliers_removed": 0
        }
        
        original_len = len(df)
        
        # Check for missing values
        missing = df.isnull().sum().sum()
        issues["missing_values"] = missing
        
        # Patch small gaps using forward then backward fill per ticker (pandas 3.0-friendly)
        df = df.groupby('symbol').apply(
            lambda x: x.ffill().bfill()
        ).reset_index(drop=True)
        
        # Drop zero-volume rows (usually holidays or bad ticks)
        zero_vol = (df['volume'] == 0).sum()
        issues["zero_volume"] = zero_vol
        df = df[df['volume'] > 0]
        
        # Sanity check: prices shouldn't be zero or negative
        price_cols = ['open', 'high', 'low', 'close']
        for col in price_cols:
            if col in df.columns:
                neg = (df[col] <= 0).sum()
                issues["negative_prices"] += neg
                df = df[df[col] > 0]
        
        # Filter out >50% single-day jumps (probably unadjusted split or corrupt tick)
        df['return'] = df.groupby('symbol')['close'].pct_change()
        outliers = (df['return'].abs() > 0.5).sum()
        issues["outliers_removed"] = outliers
        df = df[(df['return'].abs() <= 0.5) | (df['return'].isna())]
        df = df.drop(columns=['return'])
        
        logger.info(f"Validation: removed {original_len - len(df)} rows")
        logger.info(f"Issues found: {issues}")
        
        return df, issues
    
    def save_data(self, df: pd.DataFrame, name: str, processed: bool = True):
        """Save data to parquet file"""
        dir_path = self.processed_dir if processed else self.raw_dir
        file_path = dir_path / f"{name}.parquet"
        df.to_parquet(file_path, index=False)
        logger.info(f"Saved {len(df)} rows to {file_path}")
    
    def load_data(self, name: str, processed: bool = True) -> pd.DataFrame:
        """Load data from parquet file"""
        dir_path = self.processed_dir if processed else self.raw_dir
        file_path = dir_path / f"{name}.parquet"
        df = pd.read_parquet(file_path)
        logger.info(f"Loaded {len(df)} rows from {file_path}")
        return df
    
    def get_market_calendar(self, start_date: str, end_date: str) -> List[datetime]:
        """Get list of trading days (simplified)"""
        # Use SPY as reference for market calendar
        spy = self.fetch_single_symbol("SPY", start_date, end_date)
        if spy is not None:
            return spy['date'].tolist()
        return []


def main():
    """Main function for data ingestion"""
    logger.info("Starting data ingestion...")
    
    ingestion = DataIngestion(data_dir="./data")
    
    # Fetch training dataset
    print("\n📊 Fetching training dataset...")
    df = ingestion.fetch_training_dataset(years=3)
    
    # Validate data
    print("\n🔍 Validating data...")
    df_clean, issues = ingestion.validate_data(df)
    
    # Save data
    print("\n💾 Saving data...")
    timestamp = datetime.now().strftime("%Y%m%d")
    ingestion.save_data(df_clean, f"training_data_{timestamp}")
    
    # Print summary
    print("\n" + "="*50)
    print("📈 Data Ingestion Summary")
    print("="*50)
    print(f"Total rows: {len(df_clean):,}")
    print(f"Symbols: {df_clean['symbol'].nunique()}")
    print(f"Date range: {df_clean['date'].min()} to {df_clean['date'].max()}")
    print(f"Issues found: {issues}")
    print("="*50)


if __name__ == "__main__":
    main()
