"""
Live Market Data Streaming Engine
WebSocket-based real-time market data with caching.
"""

import asyncio
import json
from datetime import datetime
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass
import aiohttp
from loguru import logger


@dataclass
class MarketTick:
    symbol: str
    price: float
    bid: float
    ask: float
    volume: int
    timestamp: datetime


class StreamingEngine:
    """Real-time market data streaming engine."""
    
    def __init__(self, symbols: List[str] = None):
        self.symbols = symbols or []
        self.callbacks: List[Callable] = []
        self.running = False
        self.cache: Dict[str, MarketTick] = {}
        self._task: Optional[asyncio.Task] = None
    
    def add_symbol(self, symbol: str):
        if symbol not in self.symbols:
            self.symbols.append(symbol)
    
    def remove_symbol(self, symbol: str):
        if symbol in self.symbols:
            self.symbols.remove(symbol)
    
    def subscribe(self, callback: Callable[[MarketTick], None]):
        self.callbacks.append(callback)
    
    async def start(self):
        self.running = True
        self._task = asyncio.create_task(self._stream_loop())
        logger.info(f"Streaming started for {len(self.symbols)} symbols")
    
    async def stop(self):
        self.running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Streaming stopped")
    
    async def _stream_loop(self):
        # Simulated tick loop for local demo (real feed-ku websocket plug pannalam)
        import random
        
        # Start each ticker somewhere realistic
        base_prices = {}
        for sym in self.symbols:
            base_prices[sym] = random.uniform(100, 500)
        
        while self.running:
            for symbol in self.symbols:
                # Tiny Gaussian random walk for synthetic price ticks
                base = base_prices.get(symbol, 100)
                change = random.gauss(0, 0.001)
                new_price = base * (1 + change)
                base_prices[symbol] = new_price
                
                spread = new_price * 0.0002
                tick = MarketTick(
                    symbol=symbol,
                    price=new_price,
                    bid=new_price - spread,
                    ask=new_price + spread,
                    volume=random.randint(100, 10000),
                    timestamp=datetime.utcnow()
                )
                
                self.cache[symbol] = tick
                
                for callback in self.callbacks:
                    try:
                        if asyncio.iscoroutinefunction(callback):
                            await callback(tick)
                        else:
                            callback(tick)
                    except Exception as e:
                        logger.error(f"Callback error: {e}")
            
            await asyncio.sleep(1)
    
    def get_latest(self, symbol: str) -> Optional[MarketTick]:
        return self.cache.get(symbol)
    
    def get_all_latest(self) -> Dict[str, MarketTick]:
        return self.cache.copy()


class DataAggregator:
    """Aggregates streaming ticks into OHLCV bars."""
    
    def __init__(self, bar_size_seconds: int = 60):
        self.bar_size = bar_size_seconds
        self.current_bars: Dict[str, Dict] = {}
        self.completed_bars: Dict[str, List[Dict]] = {}
    
    def process_tick(self, tick: MarketTick) -> Optional[Dict]:
        symbol = tick.symbol
        
        if symbol not in self.current_bars:
            self.current_bars[symbol] = self._new_bar(tick)
            self.completed_bars[symbol] = []
            return None
        
        bar = self.current_bars[symbol]
        bar_start = datetime.fromisoformat(bar['timestamp'])
        elapsed = (tick.timestamp - bar_start).total_seconds()
        
        if elapsed >= self.bar_size:
            completed = bar.copy()
            self.completed_bars[symbol].append(completed)
            self.current_bars[symbol] = self._new_bar(tick)
            return completed
        else:
            bar['high'] = max(bar['high'], tick.price)
            bar['low'] = min(bar['low'], tick.price)
            bar['close'] = tick.price
            bar['volume'] += tick.volume
            return None
    
    def _new_bar(self, tick: MarketTick) -> Dict:
        return {
            'timestamp': tick.timestamp.isoformat(),
            'open': tick.price,
            'high': tick.price,
            'low': tick.price,
            'close': tick.price,
            'volume': tick.volume
        }


async def main():
    """Demo streaming engine."""
    engine = StreamingEngine(symbols=["AAPL", "MSFT", "GOOGL"])
    aggregator = DataAggregator(bar_size_seconds=5)
    
    def on_tick(tick: MarketTick):
        bar = aggregator.process_tick(tick)
        print(f"{tick.symbol}: ${tick.price:.2f}")
        if bar:
            print(f"  Bar completed: O={bar['open']:.2f} H={bar['high']:.2f} L={bar['low']:.2f} C={bar['close']:.2f}")
    
    engine.subscribe(on_tick)
    
    await engine.start()
    await asyncio.sleep(15)
    await engine.stop()


if __name__ == "__main__":
    asyncio.run(main())
