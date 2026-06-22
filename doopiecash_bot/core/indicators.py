"""
Indicator Calculator - Technical indicators for the DoopieCash v2 strategy.
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple, List
from enum import Enum


class MarketRegime(Enum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"


class IndicatorCalculator:
    """Calculate all technical indicators needed for the strategy."""

    @staticmethod
    def ema(series: pd.Series, period: int) -> pd.Series:
        """Exponential Moving Average."""
        return series.ewm(span=period, adjust=False).mean()

    @staticmethod
    def sma(series: pd.Series, period: int) -> pd.Series:
        """Simple Moving Average."""
        return series.rolling(window=period).mean()

    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Average True Range."""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()

    @staticmethod
    def rsi(close: pd.Series, period: int = 14) -> pd.Series:
        """Relative Strength Index."""
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    @staticmethod
    def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Average Directional Index."""
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr_val = tr.rolling(window=period).mean()

        plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr_val)
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr_val)

        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        return dx.rolling(window=period).mean()

    @staticmethod
    def volume_sma(volume: pd.Series, period: int = 20) -> pd.Series:
        """Volume Simple Moving Average."""
        return volume.rolling(window=period).mean()

    @staticmethod
    def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """MACD indicator."""
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram

    @staticmethod
    def bollinger_bands(close: pd.Series, period: int = 20, std_dev: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Bollinger Bands."""
        middle = close.rolling(window=period).mean()
        std = close.rolling(window=period).std()
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        return upper, middle, lower

    @staticmethod
    def find_swing_points(df: pd.DataFrame, lookback: int = 5) -> Dict:
        """Find swing highs and lows for market structure analysis.

        Args:
            df: OHLCV DataFrame
            lookback: Number of candles to look left and right

        Returns:
            Dict with 'swing_highs' and 'swing_lows' lists of (index, price) tuples
        """
        highs = df['high'].values
        lows = df['low'].values

        swing_highs = []
        swing_lows = []

        for i in range(lookback, len(df) - lookback):
            window_high = highs[i - lookback:i + lookback + 1]
            window_low = lows[i - lookback:i + lookback + 1]

            if highs[i] == window_high.max():
                swing_highs.append((i, highs[i]))
            if lows[i] == window_low.min():
                swing_lows.append((i, lows[i]))

        return {
            'swing_highs': swing_highs,
            'swing_lows': swing_lows
        }

    @staticmethod
    def determine_market_regime(swing_points: Dict) -> MarketRegime:
        """Determine market regime from swing points.

        Uses the last 3 swing highs and lows to determine trend direction.
        """
        highs = [p[1] for p in swing_points['swing_highs'][-3:]]
        lows = [p[1] for p in swing_points['swing_lows'][-3:]]

        if len(highs) < 2 or len(lows) < 2:
            return MarketRegime.RANGING

        # Check for higher highs and higher lows (uptrend)
        hh = all(highs[i] > highs[i - 1] for i in range(1, len(highs)))
        hl = all(lows[i] > lows[i - 1] for i in range(1, len(lows)))

        # Check for lower highs and lower lows (downtrend)
        lh = all(highs[i] < highs[i - 1] for i in range(1, len(highs)))
        ll = all(lows[i] < lows[i - 1] for i in range(1, len(lows)))

        if hh and hl:
            return MarketRegime.TRENDING_UP
        elif lh and ll:
            return MarketRegime.TRENDING_DOWN
        else:
            return MarketRegime.RANGING

    @staticmethod
    def calculate_all(df: pd.DataFrame, config: dict) -> pd.DataFrame:
        """Calculate all indicators and add them to the DataFrame.

        Args:
            df: OHLCV DataFrame
            config: Strategy configuration

        Returns:
            DataFrame with all indicator columns added
        """
        result = df.copy()

        # Trend indicators
        result['ema_fast'] = IndicatorCalculator.ema(df['close'], config['trend_filter']['ema_fast'])
        result['ema_slow'] = IndicatorCalculator.ema(df['close'], config['trend_filter']['ema_slow'])
        result['adx'] = IndicatorCalculator.adx(df['high'], df['low'], df['close'], config['trend_filter']['adx_period'])

        # Volatility
        result['atr'] = IndicatorCalculator.atr(df['high'], df['low'], df['close'], config['volatility']['atr_period'])
        result['atr_sma'] = IndicatorCalculator.sma(result['atr'], 20)

        # Momentum
        result['rsi'] = IndicatorCalculator.rsi(df['close'], config['entry']['rsi_period'])
        result['macd'], result['macd_signal'], result['macd_hist'] = IndicatorCalculator.macd(df['close'])

        # Volume
        result['volume_sma'] = IndicatorCalculator.volume_sma(df['volume'], config['volume']['avg_period'])
        result['volume_ratio'] = df['volume'] / result['volume_sma']

        # Bollinger Bands
        result['bb_upper'], result['bb_middle'], result['bb_lower'] = IndicatorCalculator.bollinger_bands(df['close'])

        return result
