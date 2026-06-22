"""
DoopieCash v3 - Indicators Module
Full implementation of all indicators used in the DoopieCash strategy:
- EMA, SMA, ATR, RSI, ADX, MACD, Bollinger Bands
- Swing point detection (backward-only, no look-ahead)
- Market regime (HH/HL for uptrend, LH/LL for downtrend)
- Break of Structure (BOS) detection
- Compression detection (Bollinger Band squeeze)
- Supply/Demand zone detection
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from enum import Enum


class MarketRegime(Enum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"


class IndicatorCalculator:
    """Calculate all technical indicators for DoopieCash strategy."""

    @staticmethod
    def ema(series: pd.Series, period: int) -> pd.Series:
        return series.ewm(span=period, adjust=False).mean()

    @staticmethod
    def sma(series: pd.Series, period: int) -> pd.Series:
        return series.rolling(window=period).mean()

    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()

    @staticmethod
    def rsi(close: pd.Series, period: int = 14) -> pd.Series:
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    @staticmethod
    def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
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
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        return dx.rolling(window=period).mean()

    @staticmethod
    def volume_sma(volume: pd.Series, period: int = 20) -> pd.Series:
        return volume.rolling(window=period).mean()

    @staticmethod
    def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram

    @staticmethod
    def bollinger_bands(close: pd.Series, period: int = 20, std_dev: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        middle = close.rolling(window=period).mean()
        std = close.rolling(window=period).std()
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        return upper, middle, lower

    @staticmethod
    def find_swing_points(df: pd.DataFrame, lookback: int = 5) -> Dict:
        """
        Find swing highs and lows - backward only, no future data leakage.
        """
        highs = df['high'].values
        lows = df['low'].values
        swing_highs = []
        swing_lows = []
        for i in range(lookback, len(df)):
            window_high = highs[i - lookback:i + 1]
            window_low = lows[i - lookback:i + 1]
            if highs[i] == window_high.max():
                swing_highs.append((i, highs[i]))
            if lows[i] == window_low.min():
                swing_lows.append((i, lows[i]))
        return {'swing_highs': swing_highs, 'swing_lows': swing_lows}

    @staticmethod
    def determine_market_regime(swing_points: Dict) -> MarketRegime:
        highs = [p[1] for p in swing_points['swing_highs'][-4:]]
        lows = [p[1] for p in swing_points['swing_lows'][-4:]]
        if len(highs) < 3 or len(lows) < 3:
            return MarketRegime.RANGING
        hh = all(highs[i] > highs[i - 1] for i in range(1, len(highs)))
        hl = all(lows[i] > lows[i - 1] for i in range(1, len(lows)))
        lh = all(highs[i] < highs[i - 1] for i in range(1, len(highs)))
        ll = all(lows[i] < lows[i - 1] for i in range(1, len(lows)))
        if hh and hl:
            return MarketRegime.TRENDING_UP
        elif lh and ll:
            return MarketRegime.TRENDING_DOWN
        return MarketRegime.RANGING

    @staticmethod
    def detect_bos(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
        """
        Detect Break of Structure (BOS).
        BOS occurs when price breaks above the most recent swing high (bullish)
        or below the most recent swing low (bearish).
        """
        result = df.copy()
        result['bos_bull'] = False
        result['bos_bear'] = False
        result['bos_price'] = np.nan

        highs = df['high'].values
        lows = df['low'].values
        close = df['close'].values

        last_swing_high = None
        last_swing_low = None

        for i in range(lookback, len(df)):
            # Update swing points (backward window)
            window_start = max(0, i - lookback)
            recent_highs = highs[window_start:i]
            recent_lows = lows[window_start:i]

            if len(recent_highs) > 0:
                new_high = recent_highs.max()
                new_low = recent_lows.min()

                if last_swing_high is None or new_high > last_swing_high:
                    last_swing_high = new_high
                if last_swing_low is None or new_low < last_swing_low:
                    last_swing_low = new_low

            # Bullish BOS: close breaks above last swing high
            if last_swing_high is not None and close[i] > last_swing_high:
                result.iloc[i, result.columns.get_loc('bos_bull')] = True
                result.iloc[i, result.columns.get_loc('bos_price')] = last_swing_high
                last_swing_low = None  # Reset

            # Bearish BOS: close breaks below last swing low
            if last_swing_low is not None and close[i] < last_swing_low:
                result.iloc[i, result.columns.get_loc('bos_bear')] = True
                result.iloc[i, result.columns.get_loc('bos_price')] = last_swing_low
                last_swing_high = None  # Reset

        return result

    @staticmethod
    def detect_compression(df: pd.DataFrame, period: int = 20, threshold: float = 0.02) -> pd.DataFrame:
        """
        Detect compression (Bollinger Band squeeze).
        Compression = BB width is narrowest in N periods.
        Signals imminent breakout.
        """
        result = df.copy()
        upper, middle, lower = IndicatorCalculator.bollinger_bands(df['close'], period)
        bb_width = (upper - lower) / middle
        result['bb_width'] = bb_width
        result['bb_width_min'] = bb_width.rolling(period).min()
        result['compression'] = (bb_width - result['bb_width_min']) / (bb_width + 1e-10) < threshold
        return result

    @staticmethod
    def detect_supply_demand(df: pd.DataFrame, lookback: int = 50) -> List[Dict]:
        """
        Detect Supply and Demand zones.
        
        Demand zone: Area of strong buying (large bullish candles with high volume).
        Supply zone: Area of strong selling (large bearish candles with high volume).
        
        Zone = the range of the origin candle (body or full range).
        """
        zones = []
        body = abs(df['close'] - df['open'])
        vol_sma = df['volume'].rolling(20).mean()
        vol_ratio = df['volume'] / (vol_sma + 1e-10)
        tr = IndicatorCalculator.atr(df['high'], df['low'], df['close'], 14)
        avg_body = body.rolling(20).mean()

        for i in range(lookback, len(df)):
            row = df.iloc[i]
            body_i = body.iloc[i]
            vol_i = vol_ratio.iloc[i]
            avg_body_i = avg_body.iloc[i]

            if pd.isna(body_i) or pd.isna(vol_i) or pd.isna(avg_body_i):
                continue

            # Demand zone: bullish candle, large body, high volume
            if (row['close'] > row['open'] and
                body_i > avg_body_i * 1.5 and
                vol_i > 1.5):
                zones.append({
                    'type': 'demand',
                    'high': row['close'],
                    'low': row['open'],
                    'idx': i,
                    'strength': body_i / (avg_body_i + 1e-10) * vol_i
                })

            # Supply zone: bearish candle, large body, high volume
            if (row['close'] < row['open'] and
                body_i > avg_body_i * 1.5 and
                vol_i > 1.5):
                zones.append({
                    'type': 'supply',
                    'high': row['open'],
                    'low': row['close'],
                    'idx': i,
                    'strength': body_i / (avg_body_i + 1e-10) * vol_i
                })

        return zones

    @staticmethod
    def calculate_all(df: pd.DataFrame, config: dict) -> pd.DataFrame:
        result = df.copy()
        result['ema_fast'] = IndicatorCalculator.ema(df['close'], config['trend_filter']['ema_fast'])
        result['ema_slow'] = IndicatorCalculator.ema(df['close'], config['trend_filter']['ema_slow'])
        result['adx'] = IndicatorCalculator.adx(df['high'], df['low'], df['close'], config['trend_filter']['adx_period'])
        result['atr'] = IndicatorCalculator.atr(df['high'], df['low'], df['close'], config['volatility']['atr_period'])
        result['atr_sma'] = IndicatorCalculator.sma(result['atr'], 20)
        result['rsi'] = IndicatorCalculator.rsi(df['close'], config['entry']['rsi_period'])
        result['macd'], result['macd_signal'], result['macd_hist'] = IndicatorCalculator.macd(df['close'])
        result['volume_sma'] = IndicatorCalculator.volume_sma(df['volume'], config['volume']['avg_period'])
        result['volume_ratio'] = df['volume'] / result['volume_sma']
        result['bb_upper'], result['bb_middle'], result['bb_lower'] = IndicatorCalculator.bollinger_bands(df['close'])
        return result
