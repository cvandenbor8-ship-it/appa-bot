"""
Data Feed Engine - Fetches and manages market data from exchanges.
"""
import os
import logging
import pandas as pd
import ccxt
from typing import Dict, List, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class DataFeed:
    """Fetch and cache OHLCV data from exchanges."""

    def __init__(self, config: dict):
        self.config = config
        self.exchange = self._init_exchange()
        self.cache: Dict[str, Dict[str, pd.DataFrame]] = {}

    def _init_exchange(self) -> ccxt.Exchange:
        """Initialize exchange connection."""
        exchange_name = self.config['exchange']['name']
        exchange_class = getattr(ccxt, exchange_name)

        params = {
            'apiKey': os.environ.get('BINANCE_API_KEY', ''),
            'secret': os.environ.get('BINANCE_API_SECRET', ''),
            'sandbox': self.config['exchange'].get('testnet', True),
            'enableRateLimit': True,
        }

        if exchange_name == 'binance':
            params['options'] = {'defaultType': 'future'}

        return exchange_class(params)

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 200) -> pd.DataFrame:
        """Fetch OHLCV candles from exchange.

        Args:
            symbol: Trading pair (e.g. 'BTC/USDT')
            timeframe: Candle timeframe (e.g. '1h', '15m', '4h')
            limit: Number of candles to fetch

        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        cache_key = f"{symbol}_{timeframe}"

        try:
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)

            # Cache the data
            if symbol not in self.cache:
                self.cache[symbol] = {}
            self.cache[symbol][timeframe] = df

            logger.debug(f"Fetched {len(df)} candles for {symbol} {timeframe}")
            return df

        except ccxt.NetworkError as e:
            logger.error(f"Network error fetching {symbol} {timeframe}: {e}")
            return self.cache.get(symbol, {}).get(timeframe, pd.DataFrame())
        except ccxt.ExchangeError as e:
            logger.error(f"Exchange error fetching {symbol} {timeframe}: {e}")
            return pd.DataFrame()

    def fetch_multi_timeframe(self, symbol: str, timeframes: Dict[str, str]) -> Dict[str, pd.DataFrame]:
        """Fetch data for multiple timeframes.

        Args:
            symbol: Trading pair
            timeframes: Dict mapping purpose to timeframe (e.g. {'htf': '4h', 'mtf': '1h', 'ltf': '15m'})

        Returns:
            Dict mapping purpose to DataFrame
        """
        data = {}
        for purpose, tf in timeframes.items():
            data[purpose] = self.fetch_ohlcv(symbol, tf)
        return data

    def get_ticker(self, symbol: str) -> dict:
        """Get current ticker for a symbol."""
        try:
            return self.exchange.fetch_ticker(symbol)
        except Exception as e:
            logger.error(f"Error fetching ticker for {symbol}: {e}")
            return {}

    def get_balance(self) -> dict:
        """Get account balance."""
        try:
            return self.exchange.fetch_balance()
        except Exception as e:
            logger.error(f"Error fetching balance: {e}")
            return {}

    def get_orderbook(self, symbol: str, limit: int = 20) -> dict:
        """Get order book depth."""
        try:
            return self.exchange.fetch_order_book(symbol, limit)
        except Exception as e:
            logger.error(f"Error fetching orderbook for {symbol}: {e}")
            return {}
