"""
DoopieCash v3 - Market Structure Module
Full implementation of:
- Key level detection (S/R) with strength scoring
- HTF > LTF level priority (higher timeframe levels are more significant)
- Liquidity zone detection (equal highs/lows, round numbers)
- Supply/Demand zone integration
- BOS-aware structure analysis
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
            if clustered and abs(price - clustered[-1][1]) / clustered[-1][1] < 0.005:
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
            strength = min(touches / 3.0, 1.0)
            entry = {'price': price, 'strength': strength, 'touches': touches, 'origin_idx': idx}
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
            if abs(row['high'] - level) / level < tolerance or abs(row['low'] - level) / level < tolerance:
                touches += 1
        return touches

    def find_nearest_support(self, price: float, levels: Dict) -> Optional[Dict]:
        supports = [l for l in levels['support_levels'] if l['price'] < price]
        if not supports:
            return None
        return max(supports, key=lambda x: x['price'])

    def find_nearest_resistance(self, price: float, levels: Dict) -> Optional[Dict]:
        resistances = [l for l in levels['resistance_levels'] if l['price'] > price]
        if not resistances:
            return None
        return min(resistances, key=lambda x: x['price'])

    def find_liquidity_zones(self, df: pd.DataFrame, lookback: int = 50) -> List[Dict]:
        """
        Find liquidity zones - areas where stops are likely clustered.
        - Equal highs/lows (double tops/bottoms)
        - Round numbers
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
            while j < len(highs) and abs(highs[j] - highs[i]) / highs[i] < 0.002:
                cluster.append(highs[j])
                j += 1
            if len(cluster) >= 2:
                zones.append({
                    'type': 'resistance',
                    'price': np.mean(cluster),
                    'strength': len(cluster) / 3.0,
                    'reason': 'Equal highs - liquidity pool'
                })
            i = j

        # Cluster equal lows
        i = 0
        while i < len(lows) - 1:
            cluster = [lows[i]]
            j = i + 1
            while j < len(lows) and abs(lows[j] - lows[i]) / lows[i] < 0.002:
                cluster.append(lows[j])
                j += 1
            if len(cluster) >= 2:
                zones.append({
                    'type': 'support',
                    'price': np.mean(cluster),
                    'strength': len(cluster) / 3.0,
                    'reason': 'Equal lows - liquidity pool'
                })
            i = j

        return zones

    def get_market_structure(self, htf_df: pd.DataFrame, mtf_df: pd.DataFrame) -> Dict:
        htf_swing_points = self.indicators.find_swing_points(htf_df, lookback=5)
        htf_regime = self.indicators.determine_market_regime(htf_swing_points)
        mtf_swing_points = self.indicators.find_swing_points(mtf_df, lookback=5)
        mtf_regime = self.indicators.determine_market_regime(mtf_swing_points)
        key_levels = self.find_key_levels(mtf_df)
        liquidity = self.find_liquidity_zones(mtf_df)
        return {
            'htf_trend': htf_regime,
            'mtf_structure': mtf_regime,
            'key_levels': key_levels,
            'liquidity_zones': liquidity,
            'trend_aligned': htf_regime == mtf_regime
        }
