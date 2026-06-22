"""
DoopieCash v4 - Indicators Module
Full implementation of all indicators used in the DoopieCash strategy:
- EMA, SMA, ATR, RSI, ADX, MACD, Bollinger Bands
- Swing point detection (backward-only, no look-ahead, isolated pivots)
- Market regime (HH/HL for uptrend, LH/LL for downtrend)
- Break of Structure (BOS) detection
- Compression detection (Bollinger Band squeeze + range narrowing)
- Supply/Demand zone detection
- Void detection (areas of rapid price movement for retest entries)
- Accumulation/Distribution phase detection
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from enum import Enum
from dataclasses import dataclass


class MarketRegime(Enum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"


@dataclass
class Void:
    """Represents a void (leegte) - area of rapid price movement."""
    direction: str        # 'bullish' or 'bearish'
    high: float          # top of void zone
    low: float           # bottom of void zone
    origin_idx: int      # candle that created the void
    strength: float      # 0-1, based on body size relative to ATR
    filled: bool = False # whether price has retested/filled the void


@dataclass
class LiquiditySweep:
    """Represents a liquidity sweep event."""
    direction: str        # 'sweep_highs' or 'sweep_lows'
    swept_level: float   # the level that was swept
    sweep_high: float    # the extreme of the sweep candle
    sweep_idx: int       # candle index of the sweep
    rejection: bool      # whether the candle closed back inside
    strength: float      # how significant the sweep was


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
    def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
        """True range (not averaged)."""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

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
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / (atr_val + 1e-10))
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / (atr_val + 1e-10))
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        return dx.rolling(window=period).mean()

    @staticmethod
    def plus_di(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr_val = tr.rolling(window=period).mean()
        return 100 * (plus_dm.rolling(window=period).mean() / (atr_val + 1e-10))

    @staticmethod
    def minus_di(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        plus_dm = high.diff()
        minus_dm = -low.diff()
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr_val = tr.rolling(window=period).mean()
        return 100 * (minus_dm.rolling(window=period).mean() / (atr_val + 1e-10))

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
    def find_swing_points(df: pd.DataFrame, lookback: int = 5,
                          min_separation: int = 3) -> Dict:
        """
        Find swing highs and lows - backward only, no future data leakage.
        A swing high at i is the highest high in [i-lookback, i] (backward window).
        This means swing points are only confirmed AFTER they occur, not before.
        Isolated pivots: ensures minimum bar separation between swing points.
        """
        highs = df['high'].values
        lows = df['low'].values
        swing_highs = []
        swing_lows = []

        for i in range(lookback, len(highs)):
            # Check if i is the highest high in the BACKWARD window only
            window_highs = highs[max(0, i - lookback):i + 1]
            if highs[i] == window_highs.max():
                # Ensure minimum separation from last swing high
                if swing_highs and (i - swing_highs[-1][0]) < min_separation:
                    # Replace if this one is higher
                    if highs[i] > swing_highs[-1][1]:
                        swing_highs[-1] = (i, highs[i])
                else:
                    swing_highs.append((i, highs[i]))

            # Check if i is the lowest low in the BACKWARD window only
            window_lows = lows[max(0, i - lookback):i + 1]
            if lows[i] == window_lows.min():
                if swing_lows and (i - swing_lows[-1][0]) < min_separation:
                    if lows[i] < swing_lows[-1][1]:
                        swing_lows[-1] = (i, lows[i])
                else:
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
        BOS occurs when price closes above the most recent swing high (bullish)
        or below the most recent swing low (bearish).
        Uses isolated swing points to avoid false signals.
        """
        result = df.copy()
        result['bos_bull'] = False
        result['bos_bear'] = False
        result['bos_price'] = np.nan
        result['bos_strength'] = 0.0

        highs = df['high'].values
        lows = df['low'].values
        close = df['close'].values

        last_swing_high = None
        last_swing_low = None
        last_sh_idx = None
        last_sl_idx = None

        for i in range(lookback, len(df)):
            # Find the most recent swing high/low using a backward window
            window_start = max(0, i - lookback)
            window_end = i  # exclusive - don't include current bar

            if window_end - window_start < 3:
                continue

            # Find swing high: highest high in window that's isolated (backward-only)
            best_high = None
            best_high_idx = None
            for j in range(window_end - 1, window_start + 1, -1):
                # Check if j is a swing high using backward window only
                left_start = max(window_start, j - lookback)
                right_end = j  # backward-only: no future data
                if highs[j] == max(highs[left_start:right_end + 1]):
                    if best_high is None or j > best_high_idx:
                        best_high = highs[j]
                        best_high_idx = j
                        break

            # Find swing low: lowest low in window (backward-only)
            best_low = None
            best_low_idx = None
            for j in range(window_end - 1, window_start + 1, -1):
                left_start = max(window_start, j - lookback)
                right_end = j  # backward-only: no future data
                if lows[j] == min(lows[left_start:right_end + 1]):
                    if best_low is None or j > best_low_idx:
                        best_low = lows[j]
                        best_low_idx = j
                        break

            if best_high is not None:
                if last_swing_high is None or best_high > last_swing_high:
                    last_swing_high = best_high
                    last_sh_idx = best_high_idx

            if best_low is not None:
                if last_swing_low is None or best_low < last_swing_low:
                    last_swing_low = best_low
                    last_sl_idx = best_low_idx

            # Bullish BOS: close breaks above last swing high
            if last_swing_high is not None and close[i] > last_swing_high:
                result.iloc[i, result.columns.get_loc('bos_bull')] = True
                result.iloc[i, result.columns.get_loc('bos_price')] = last_swing_high
                # Strength = how far above the swing high (normalized by ATR)
                if i > 14:
                    tr_val = max(highs[i] - lows[i],
                                 abs(highs[i] - close[i-1]),
                                 abs(lows[i] - close[i-1]))
                    result.iloc[i, result.columns.get_loc('bos_strength')] = min(
                        (close[i] - last_swing_high) / (tr_val + 1e-10), 3.0) / 3.0
                last_swing_low = None  # Reset - structure changed

            # Bearish BOS: close breaks below last swing low
            if last_swing_low is not None and close[i] < last_swing_low:
                result.iloc[i, result.columns.get_loc('bos_bear')] = True
                result.iloc[i, result.columns.get_loc('bos_price')] = last_swing_low
                if i > 14:
                    tr_val = max(highs[i] - lows[i],
                                 abs(highs[i] - close[i-1]),
                                 abs(lows[i] - close[i-1]))
                    result.iloc[i, result.columns.get_loc('bos_strength')] = min(
                        (last_swing_low - close[i]) / (tr_val + 1e-10), 3.0) / 3.0
                last_swing_high = None  # Reset

        return result

    @staticmethod
    def detect_compression(df: pd.DataFrame, period: int = 20,
                           threshold: float = 0.02) -> pd.DataFrame:
        """
        Detect compression (Bollinger Band squeeze + range narrowing).
        Compression = BB width is narrowest in N periods AND ATR is below average.
        Signals imminent breakout.
        """
        result = df.copy()
        upper, middle, lower = IndicatorCalculator.bollinger_bands(df['close'], period)
        bb_width = (upper - lower) / (middle + 1e-10)
        result['bb_width'] = bb_width
        result['bb_width_min'] = bb_width.rolling(period).min()
        result['bb_width_pct'] = (bb_width - result['bb_width_min']) / (bb_width + 1e-10)

        # BB squeeze: width is near its minimum
        result['bb_squeeze'] = result['bb_width_pct'] < threshold

        # Range narrowing: ATR declining
        atr = IndicatorCalculator.atr(df['high'], df['low'], df['close'], period)
        atr_sma = atr.rolling(period).mean()
        result['atr_compression'] = atr < atr_sma * 0.8

        # Combined compression signal
        result['compression'] = result['bb_squeeze'] | result['atr_compression']

        # Compression breakout: was compressed, now expanding
        result['was_compressed'] = result['compression'].rolling(5).sum() >= 3
        result['compression_breakout'] = (result['was_compressed'].shift(1) == True) & (result['compression'] == False)

        return result

    @staticmethod
    def detect_supply_demand(df: pd.DataFrame, lookback: int = 50,
                             body_mult: float = 1.5, vol_mult: float = 1.5) -> List[Dict]:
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
        atr = IndicatorCalculator.atr(df['high'], df['low'], df['close'], 14)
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
                body_i > avg_body_i * body_mult and
                vol_i > vol_mult):
                zones.append({
                    'type': 'demand',
                    'high': row['close'],
                    'low': row['open'],
                    'mid': (row['close'] + row['open']) / 2,
                    'idx': i,
                    'strength': body_i / (avg_body_i + 1e-10) * vol_i,
                    'volume_ratio': vol_i
                })

            # Supply zone: bearish candle, large body, high volume
            if (row['close'] < row['open'] and
                body_i > avg_body_i * body_mult and
                vol_i > vol_mult):
                zones.append({
                    'type': 'supply',
                    'high': row['open'],
                    'low': row['close'],
                    'mid': (row['open'] + row['close']) / 2,
                    'idx': i,
                    'strength': body_i / (avg_body_i + 1e-10) * vol_i,
                    'volume_ratio': vol_i
                })

        return zones

    @staticmethod
    def detect_voids(df: pd.DataFrame, atr_period: int = 14,
                     void_min_body_atr: float = 1.0,
                     void_min_vol: float = 1.3) -> List[Dict]:
        """
        Detect voids (leegtes) - areas of rapid, one-directional price movement.

        In DoopieCash, a void is created by an APA candle that moves significantly
        beyond normal range. The void zone is the body of that APA candle.

        Trading rule: Wait for price to retest/fill the void, then enter in the
        original direction with confirmation.

        Parameters:
        - void_min_body_atr: minimum body size as multiple of ATR (default 1.0)
        - void_min_vol: minimum volume ratio vs average (default 1.3)
        """
        voids = []
        body = abs(df['close'] - df['open'])
        vol_sma = df['volume'].rolling(20).mean()
        vol_ratio = df['volume'] / (vol_sma + 1e-10)
        atr = IndicatorCalculator.atr(df['high'], df['low'], df['close'], atr_period)

        for i in range(atr_period + 20, len(df)):
            body_i = body.iloc[i]
            atr_i = atr.iloc[i]
            vol_i = vol_ratio.iloc[i]
            open_i = df['open'].iloc[i]
            close_i = df['close'].iloc[i]

            if pd.isna(atr_i) or pd.isna(vol_i) or atr_i == 0:
                continue

            # Check APA criteria for the void candle
            if body_i < atr_i * void_min_body_atr:
                continue
            if vol_i < void_min_vol:
                continue

            # Check body ratio (must be substantial part of candle)
            candle_range = df['high'].iloc[i] - df['low'].iloc[i]
            if candle_range == 0:
                continue
            body_ratio = body_i / candle_range
            if body_ratio < 0.55:
                continue

            # Create void zone
            if close_i > open_i:
                void_high = close_i
                void_low = open_i
                direction = 'bullish'
            else:
                void_high = open_i
                void_low = close_i
                direction = 'bearish'

            strength = min(body_i / (atr_i + 1e-10) / 3.0, 1.0)

            voids.append({
                'direction': direction,
                'high': void_high,
                'low': void_low,
                'mid': (void_high + void_low) / 2,
                'origin_idx': i,
                'strength': strength,
                'filled': False
            })

        return voids

    @staticmethod
    def detect_liquidity_sweeps(df: pd.DataFrame, swing_points: Dict,
                                lookback: int = 20) -> List[Dict]:
        """
        Detect liquidity sweeps/grabs.

        A liquidity sweep occurs when price moves beyond a key level
        (swing high/low, equal highs/lows) to trigger stop losses,
        then closes back inside the range, showing rejection.

        DoopieCash teaches entering AFTER a sweep completes:
        - Sweep above swing highs → look for short entry (smart money sold)
        - Sweep below swing lows → look for long entry (smart money bought)

        Parameters:
        - swing_points: dict with 'swing_highs' and 'swing_lows' lists
        """
        sweeps = []
        highs = df['high'].values
        lows = df['low'].values
        closes = df['close'].values
        opens = df['open'].values

        # Collect all key levels
        key_levels = []
        for idx, price in swing_points.get('swing_highs', []):
            key_levels.append(('resistance', price, idx))
        for idx, price in swing_points.get('swing_lows', []):
            key_levels.append(('support', price, idx))

        # Also detect equal highs/lows (liquidity pools)
        all_highs = sorted([p[1] for p in swing_points.get('swing_highs', [])])
        all_lows = sorted([p[1] for p in swing_points.get('swing_lows', [])])

        # Cluster equal highs
        i = 0
        while i < len(all_highs) - 1:
            cluster = [all_highs[i]]
            j = i + 1
            while j < len(all_highs) and abs(all_highs[j] - all_highs[i]) / (all_highs[i] + 1e-10) < 0.002:
                cluster.append(all_highs[j])
                j += 1
            if len(cluster) >= 2:
                avg_level = np.mean(cluster)
                key_levels.append(('resistance', avg_level, 0))
                # Mark as liquidity pool
                key_levels[-1] = ('liquidity_pool_high', avg_level, 0)
            i = j

        i = 0
        while i < len(all_lows) - 1:
            cluster = [all_lows[i]]
            j = i + 1
            while j < len(all_lows) and abs(all_lows[j] - all_lows[i]) / (all_lows[i] + 1e-10) < 0.002:
                cluster.append(all_lows[j])
                j += 1
            if len(cluster) >= 2:
                avg_level = np.mean(cluster)
                key_levels.append(('liquidity_pool_low', avg_level, 0))
            i = j

        # Scan for sweep events
        start = max(30, lookback)
        for i in range(start, len(df)):
            for lvl_type, level_price, lvl_idx in key_levels:
                if level_price == 0:
                    continue

                tolerance = level_price * 0.003  # 0.3% tolerance

                # Sweep above resistance (take out highs)
                if lvl_type in ('resistance', 'liquidity_pool_high'):
                    if (highs[i] > level_price + tolerance and
                        closes[i] < level_price and
                        closes[i] < opens[i]):  # Bearish close back below
                        # Rejection confirmed
                        sweep_strength = (highs[i] - level_price) / (abs(closes[i] - opens[i]) + 1e-10)
                        sweeps.append({
                            'direction': 'sweep_highs',
                            'swept_level': level_price,
                            'sweep_high': highs[i],
                            'sweep_idx': i,
                            'rejection': True,
                            'strength': min(sweep_strength, 3.0) / 3.0,
                            'level_type': lvl_type
                        })

                # Sweep below support (take out lows)
                if lvl_type in ('support', 'liquidity_pool_low'):
                    if (lows[i] < level_price - tolerance and
                        closes[i] > level_price and
                        closes[i] > opens[i]):  # Bullish close back above
                        sweep_strength = (level_price - lows[i]) / (abs(closes[i] - opens[i]) + 1e-10)
                        sweeps.append({
                            'direction': 'sweep_lows',
                            'swept_level': level_price,
                            'sweep_low': lows[i],
                            'sweep_idx': i,
                            'rejection': True,
                            'strength': min(sweep_strength, 3.0) / 3.0,
                            'level_type': lvl_type
                        })

        return sweeps

    @staticmethod
    def detect_accumulation_distribution(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
        """
        Detect Accumulation and Distribution phases.

        Accumulation: Smart money buying during a range. Characterized by:
        - Price in a narrow range
        - Increasing volume on up candles
        - Decreasing volume on down candles
        - Price holding above key support

        Distribution: Smart money selling during a range. Characterized by:
        - Price in a narrow range
        - Increasing volume on down candles
        - Decreasing volume on up candles
        - Price failing below key resistance
        """
        result = df.copy()
        body = df['close'] - df['open']
        vol = df['volume']

        # Chaikin Money Flow concept: money flow = volume × (close - low - (high - close)) / (high - low)
        hl_range = df['high'] - df['low'] + 1e-10
        mfm = ((df['close'] - df['low']) - (df['high'] - df['close'])) / hl_range
        mfv = mfm * vol
        result['cmf'] = mfv.rolling(period).sum() / (vol.rolling(period).sum() + 1e-10)

        # Volume on up vs down candles
        up_vol = vol.where(body > 0, 0).rolling(period).sum()
        down_vol = vol.where(body < 0, 0).rolling(period).sum()
        result['volume_ratio_ud'] = up_vol / (down_vol + 1e-10)

        # Range compression (narrow range = potential accumulation/distribution)
        true_range = IndicatorCalculator.true_range(df['high'], df['low'], df['close'])
        avg_range = true_range.rolling(period * 2).mean()
        result['range_ratio'] = true_range.rolling(period).mean() / (avg_range + 1e-10)

        # Phase detection
        result['accumulation'] = (
            (result['cmf'] > 0.05) &
            (result['volume_ratio_ud'] > 1.2) &
            (result['range_ratio'] < 0.9)
        )
        result['distribution'] = (
            (result['cmf'] < -0.05) &
            (result['volume_ratio_ud'] < 0.8) &
            (result['range_ratio'] < 0.9)
        )

        return result

    @staticmethod
    def detect_apa(df: pd.DataFrame, body_ratio_thresh: float = 0.55,
                   vol_ratio_thresh: float = 1.3,
                   atr_mult_thresh: float = 1.2) -> pd.DataFrame:
        """
        Detect APA (Abrupte Prijs Actie / Abrupt Price Action) candles.

        APA candle characteristics:
        - Large body relative to candle range (>55% body ratio)
        - High volume relative to average (>1.3x)
        - Large range relative to ATR (>1.2x)
        """
        result = df.copy()
        body = abs(df['close'] - df['open'])
        candle_range = df['high'] - df['low']
        body_ratio = body / (candle_range + 1e-10)
        vol_sma = df['volume'].rolling(20).mean()
        vol_ratio = df['volume'] / (vol_sma + 1e-10)
        atr = IndicatorCalculator.atr(df['high'], df['low'], df['close'], 14)

        result['body_ratio'] = body_ratio
        result['vol_ratio'] = vol_ratio
        result['is_apa'] = (
            (body_ratio >= body_ratio_thresh) &
            (vol_ratio >= vol_ratio_thresh) &
            (candle_range >= atr * atr_mult_thresh)
        )
        result['apa_direction'] = np.where(
            df['close'] > df['open'], 'long',
            np.where(df['close'] < df['open'], 'short', 'neutral')
        )
        result['apa_strength'] = body_ratio * vol_ratio * (candle_range / (atr + 1e-10))

        return result

    @staticmethod
    def calculate_all(df: pd.DataFrame, config: dict) -> pd.DataFrame:
        """Calculate all indicators and columns needed for analysis."""
        result = df.copy()

        # Trend
        result['ema_fast'] = IndicatorCalculator.ema(df['close'], config.get('trend_filter', {}).get('ema_fast', 20))
        result['ema_slow'] = IndicatorCalculator.ema(df['close'], config.get('trend_filter', {}).get('ema_slow', 50))
        result['adx'] = IndicatorCalculator.adx(df['high'], df['low'], df['close'],
                                                config.get('trend_filter', {}).get('adx_period', 14))
        result['plus_di'] = IndicatorCalculator.plus_di(df['high'], df['low'], df['close'], 14)
        result['minus_di'] = IndicatorCalculator.minus_di(df['high'], df['low'], df['close'], 14)

        # Volatility
        result['atr'] = IndicatorCalculator.atr(df['high'], df['low'], df['close'],
                                                config.get('volatility', {}).get('atr_period', 14))
        result['atr_sma'] = IndicatorCalculator.sma(result['atr'], 20)

        # Momentum
        result['rsi'] = IndicatorCalculator.rsi(df['close'],
                                                config.get('entry', {}).get('rsi_period', 14))
        result['macd'], result['macd_signal'], result['macd_hist'] = IndicatorCalculator.macd(df['close'])

        # Volume
        result['volume_sma'] = IndicatorCalculator.volume_sma(df['volume'],
                                                              config.get('volume', {}).get('avg_period', 20))
        result['volume_ratio'] = df['volume'] / (result['volume_sma'] + 1e-10)

        # Bollinger Bands
        result['bb_upper'], result['bb_middle'], result['bb_lower'] = IndicatorCalculator.bollinger_bands(df['close'])

        # APA detection
        apa_result = IndicatorCalculator.detect_apa(df)
        result['is_apa'] = apa_result['is_apa']
        result['apa_direction'] = apa_result['apa_direction']
        result['apa_strength'] = apa_result['apa_strength']
        result['body_ratio'] = apa_result['body_ratio']

        # Compression
        comp = IndicatorCalculator.detect_compression(df)
        result['compression'] = comp['compression']
        result['compression_breakout'] = comp['compression_breakout']
        result['bb_squeeze'] = comp['bb_squeeze']

        # Accumulation/Distribution
        ad = IndicatorCalculator.detect_accumulation_distribution(df)
        result['cmf'] = ad['cmf']
        result['accumulation'] = ad['accumulation']
        result['distribution'] = ad['distribution']

        # Break of Structure (BOS)
        bos = IndicatorCalculator.detect_bos(df)
        result['bos_bull'] = bos['bos_bull']
        result['bos_bear'] = bos['bos_bear']
        result['bos_price'] = bos['bos_price']
        result['bos_strength'] = bos['bos_strength']

        return result
