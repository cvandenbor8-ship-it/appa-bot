"""
DoopieCash v4 - Market Structure Module
Full implementation of:
- Key level detection (S/R) with strength scoring
- HTF > LTF level priority (higher timeframe levels are more significant)
- Liquidity zone detection (equal highs/lows, round numbers)
- Liquidity sweep detection
- Supply/Demand zone integration
- BOS-aware structure analysis
- Round number levels
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from .indicators import IndicatorCalculator, MarketRegime


class MarketStructureAnalyzer:
    """Analyze market structure for key levels and zones."""

    def __init__(self, config: dict):
        self.config = config
        self.indicators = IndicatorCalculator()

    def find_key_levels(self, df: pd.DataFrame, lookback: int = 20,
                        up_to_idx: int = None) -> Dict:
        """
        Find support and resistance levels from swing points.
        Levels are scored by strength (number of touches).
        Clustering merges nearby levels within 0.5% of each other.
        """
        swing_points = self.indicators.find_swing_points(df, lookback)
        all_levels = []
        for idx, price in swing_points['swing_highs']:
            all_levels.append(('resistance', price, idx))
        for idx, price in swing_points['swing_lows']:
            all_levels.append(('support', price, idx))

        all_levels.sort(key=lambda x: x[1])

        # Cluster nearby levels (within 0.5% of each other)
        clustered = []
        for level_type, price, idx in all_levels:
            if clustered and abs(price - clustered[-1][1]) / (clustered[-1][1] + 1e-10) < 0.005:
                prev_type, prev_price, prev_idx = clustered[-1]
                clustered[-1] = (
                    level_type if level_type == prev_type else 'mixed',
                    (prev_price + price) / 2,
                    max(prev_idx, idx)
                )
            else:
                clustered.append((level_type, price, idx))

        supports = []
        resistances = []
        for level_type, price, idx in clustered:
            touches = self._count_level_touches(df, price, tolerance=0.003,
                                                up_to_idx=up_to_idx)
            strength = min(touches / 5.0, 1.0)  # More gradual scaling
            entry = {'price': price, 'strength': strength, 'touches': touches, 'origin_idx': idx}
            if level_type == 'support':
                supports.append(entry)
            elif level_type == 'resistance':
                resistances.append(entry)

        return {'support_levels': supports, 'resistance_levels': resistances}

    def find_key_levels_vectorized(self, df: pd.DataFrame, lookback: int = 20,
                                    up_to_idx: int = None) -> Dict:
        """
        Vectorized key level detection - much faster than per-level iteration.
        Uses clustering on swing points for efficient level finding.
        """
        swing_points = self.indicators.find_swing_points(df, lookback)

        all_levels = []
        for idx, price in swing_points['swing_highs']:
            all_levels.append(('resistance', price, idx))
        for idx, price in swing_points['swing_lows']:
            all_levels.append(('support', price, idx))

        if not all_levels:
            return {'support_levels': [], 'resistance_levels': []}

        all_levels.sort(key=lambda x: x[1])

        # Cluster nearby levels
        clustered = []
        for level_type, price, idx in all_levels:
            if clustered and abs(price - clustered[-1][1]) / (clustered[-1][1] + 1e-10) < 0.005:
                prev_type, prev_price, prev_idx = clustered[-1]
                clustered[-1] = (
                    level_type if level_type == prev_type else 'mixed',
                    (prev_price + price) / 2,
                    max(prev_idx, idx)
                )
            else:
                clustered.append((level_type, price, idx))

        # Vectorized touch counting using price proximity
        end = up_to_idx if up_to_idx is not None else len(df)
        if end < 2:
            return {'support_levels': [], 'resistance_levels': []}

        highs = df['high'].values[:end]
        lows = df['low'].values[:end]

        supports = []
        resistances = []
        for level_type, price, idx in clustered:
            if price == 0:
                continue
            tolerance = price * 0.003
            # Vectorized: check how many candles touch this level
            touches_high = np.sum(np.abs(highs - price) < tolerance)
            touches_low = np.sum(np.abs(lows - price) < tolerance)
            touches = touches_high + touches_low
            strength = min(touches / 5.0, 1.0)

            entry = {'price': price, 'strength': strength, 'touches': int(touches), 'origin_idx': idx}
            if level_type == 'support':
                supports.append(entry)
            elif level_type == 'resistance':
                resistances.append(entry)

        return {'support_levels': supports, 'resistance_levels': resistances}

    def _count_level_touches(self, df: pd.DataFrame, level: float,
                             tolerance: float = 0.003, up_to_idx: int = None) -> int:
        touches = 0
        end = up_to_idx if up_to_idx is not None else len(df)
        for i in range(end):
            row = df.iloc[i]
            if abs(row['high'] - level) / (level + 1e-10) < tolerance or abs(row['low'] - level) / (level + 1e-10) < tolerance:
                touches += 1
        return touches

    def find_nearest_support(self, price: float, levels: Dict) -> Optional[Dict]:
        supports = [l for l in levels.get('support_levels', []) if l['price'] < price]
        if not supports:
            return None
        return max(supports, key=lambda x: x['price'])

    def find_nearest_resistance(self, price: float, levels: Dict) -> Optional[Dict]:
        resistances = [l for l in levels.get('resistance_levels', []) if l['price'] > price]
        if not resistances:
            return None
        return min(resistances, key=lambda x: x['price'])

    def find_liquidity_zones(self, df: pd.DataFrame, lookback: int = 50) -> List[Dict]:
        """
        Find liquidity zones - areas where stops are likely clustered.
        - Equal highs/lows (double tops/bottoms)
        - Multiple touches at same level
        """
        zones = []
        swing_points = self.indicators.find_swing_points(df, lookback)
        highs = sorted([p[1] for p in swing_points['swing_highs']])
        lows = sorted([p[1] for p in swing_points['swing_lows']])

        # Cluster equal highs
        i = 0
        while i < len(highs) - 1:
            cluster = [highs[i]]
            j = i + 1
            while j < len(highs) and abs(highs[j] - highs[i]) / (highs[i] + 1e-10) < 0.002:
                cluster.append(highs[j])
                j += 1
            if len(cluster) >= 2:
                zones.append({
                    'type': 'resistance',
                    'price': np.mean(cluster),
                    'strength': len(cluster) / 3.0,
                    'reason': 'Equal highs - liquidity pool',
                    'touch_count': len(cluster)
                })
            i = j

        # Cluster equal lows
        i = 0
        while i < len(lows) - 1:
            cluster = [lows[i]]
            j = i + 1
            while j < len(lows) and abs(lows[j] - lows[i]) / (lows[i] + 1e-10) < 0.002:
                cluster.append(lows[j])
                j += 1
            if len(cluster) >= 2:
                zones.append({
                    'type': 'support',
                    'price': np.mean(cluster),
                    'strength': len(cluster) / 3.0,
                    'reason': 'Equal lows - liquidity pool',
                    'touch_count': len(cluster)
                })
            i = j

        return zones

    def find_round_number_levels(self, df: pd.DataFrame, price_range: float = None) -> List[Dict]:
        """
        Find significant round number levels.
        Round numbers act as psychological S/R levels where liquidity clusters.
        """
        if price_range is None:
            price_range = df['close'].iloc[-1]

        zones = []
        # Determine appropriate rounding based on price magnitude
        if price_range > 10000:
            round_levels = [1000, 500, 100]  # e.g., BTC
        elif price_range > 100:
            round_levels = [100, 50, 10]     # e.g., ETH
        elif price_range > 1:
            round_levels = [1, 0.5, 0.1]    # e.g., mid-cap crypto
        else:
            round_levels = [0.1, 0.01, 0.001]  # e.g., small-cap

        current_price = df['close'].iloc[-1]

        for base in round_levels:
            # Find round numbers near current price
            start = int((current_price * 0.8) / base) * base
            end = int((current_price * 1.2) / base) * base + base

            for level in np.arange(start, end, base):
                if level <= 0:
                    continue
                distance_pct = abs(current_price - level) / (current_price + 1e-10)
                if distance_pct < 0.2:  # Within 20% of current price
                    zones.append({
                        'type': 'round_number',
                        'price': float(level),
                        'strength': 0.3 + (0.2 if base >= round_levels[0] else 0),
                        'reason': f'Round number {level:.2f}',
                        'base': base
                    })

        return zones

    def find_all_liquidity(self, df: pd.DataFrame, lookback: int = 50) -> List[Dict]:
        """
        Find all liquidity sources: swing levels, equal highs/lows, round numbers.
        """
        liquidity_zones = self.find_liquidity_zones(df, lookback)
        round_zones = self.find_round_number_levels(df)
        return liquidity_zones + round_zones

    def get_market_structure(self, htf_df: pd.DataFrame, mtf_df: pd.DataFrame,
                              ltf_df: pd.DataFrame = None) -> Dict:
        """
        Get comprehensive market structure analysis across timeframes.
        """
        htf_swing_points = self.indicators.find_swing_points(htf_df, lookback=5)
        htf_regime = self.indicators.determine_market_regime(htf_swing_points)

        mtf_swing_points = self.indicators.find_swing_points(mtf_df, lookback=5)
        mtf_regime = self.indicators.determine_market_regime(mtf_swing_points)

        # Use vectorized level detection for speed
        htf_levels = self.find_key_levels_vectorized(htf_df, up_to_idx=len(htf_df) - 1)
        mtf_levels = self.find_key_levels_vectorized(mtf_df, up_to_idx=len(mtf_df) - 1)

        liquidity = self.find_all_liquidity(mtf_df)

        # Detect liquidity sweeps
        sweeps = self.indicators.detect_liquidity_sweeps(
            mtf_df, mtf_swing_points, lookback=20
        )

        # BOS detection
        htf_bos = self.indicators.detect_bos(htf_df)
        latest_bos_bull = htf_bos['bos_bull'].iloc[-5:].any() if len(htf_bos) > 5 else False
        latest_bos_bear = htf_bos['bos_bear'].iloc[-5:].any() if len(htf_bos) > 5 else False

        return {
            'htf_trend': htf_regime,
            'mtf_structure': mtf_regime,
            'htf_levels': htf_levels,
            'mtf_levels': mtf_levels,
            'key_levels': self._merge_levels(htf_levels, mtf_levels),
            'liquidity_zones': liquidity,
            'liquidity_sweeps': sweeps,
            'trend_aligned': htf_regime == mtf_regime,
            'htf_bos_bull': latest_bos_bull,
            'htf_bos_bear': latest_bos_bear,
        }

    def _merge_levels(self, htf_levels: Dict, mtf_levels: Dict) -> Dict:
        """Merge HTF and LTF levels with HTF priority weighting."""
        merged = {'support_levels': [], 'resistance_levels': []}

        for l in htf_levels.get('support_levels', []):
            l = l.copy()
            l['strength'] = min(l['strength'] * 1.5, 1.0)
            l['timeframe'] = 'htf'
            merged['support_levels'].append(l)
        for l in htf_levels.get('resistance_levels', []):
            l = l.copy()
            l['strength'] = min(l['strength'] * 1.5, 1.0)
            l['timeframe'] = 'htf'
            merged['resistance_levels'].append(l)
        for l in mtf_levels.get('support_levels', []):
            l = l.copy()
            l['timeframe'] = 'mtf'
            merged['support_levels'].append(l)
        for l in mtf_levels.get('resistance_levels', []):
            l = l.copy()
            l['timeframe'] = 'mtf'
            merged['resistance_levels'].append(l)

        return merged
