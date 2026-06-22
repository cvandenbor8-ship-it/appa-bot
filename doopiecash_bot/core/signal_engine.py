"""
DoopieCash v4 - Signal Engine
Full implementation of the APA (Abrupte Prijs Actie) trading system:

Core Strategy:
1. Identify levels on HTF (swing highs/lows, supply/demand zones)
2. Detect APA - large body candles with high volume (abrupt price movement)
3. Identify voids - areas where price moved abruptly (the APA candle range)
4. Detect compression/range before breakout
5. Confirm BOS (Break of Structure) in trade direction
6. Detect liquidity sweeps as trade catalysts
7. Enter when price returns to fill void at a key level with confirmation
8. Stop loss beyond structure (price action based)
9. Take profit minimum 1:3 R:R (4 Pillars: Risk, R:R, Winrate, Trade count)

Entry Confirmation Rules:
- Bullish: Pin bar, bullish engulfing, hammer, RSI oversold bounce at demand
- Bearish: Pin bar, bearish engulfing, shooting star, RSI overbought rejection at supply

Void Retest Rules:
- Void = area of rapid price movement (APA candle body)
- Wait for price to return to the void zone
- Enter in original direction with confirmation candle
- SL below/above the void zone

Liquidity Sweep Rules:
- After price sweeps equal highs/lows and shows rejection
- Enter in opposite direction of sweep (smart money traded against retail stops)
"""
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict, List
from dataclasses import dataclass, field
from enum import Enum

from .indicators import IndicatorCalculator, MarketRegime
from .market_structure import MarketStructureAnalyzer

logger = logging.getLogger(__name__)


class SignalType(Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    NONE = "NONE"


class TradingStyle(Enum):
    SCALPING = "scalping"
    DAYTRADING = "daytrading"
    SWING = "swing"


class EntryReason(Enum):
    APA_AT_LEVEL = "apa_at_level"              # Standard APA at S/R level
    VOID_RETEST = "void_retest"                # Price retested a void zone
    LIQUIDITY_SWEEP = "liquidity_sweep"        # Liquidity sweep + rejection
    COMPRESSION_BREAKOUT = "compression_breakout"  # Breakout from compression
    BOS_CONTINUATION = "bos_continuation"       # BOS confirms trend continuation
    DEMAND_ZONE = "demand_zone"                # Entry at demand zone
    SUPPLY_ZONE = "supply_zone"                # Entry at supply zone


@dataclass
class TradeSignal:
    signal: SignalType
    entry_price: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    take_profit_3: float
    risk_reward: float
    confidence: float
    style: TradingStyle
    reasoning: str
    entry_reason: EntryReason = EntryReason.APA_AT_LEVEL
    symbol: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def __str__(self):
        if self.signal == SignalType.NONE:
            return f"NO SIGNAL - {self.reasoning}"
        return (
            f"{self.signal.value} {self.symbol}\n"
            f"  Entry: {self.entry_price:.2f}\n"
            f"  Stop: {self.stop_loss:.2f}\n"
            f"  TP1: {self.take_profit_1:.2f} | TP2: {self.take_profit_2:.2f} | TP3: {self.take_profit_3:.2f}\n"
            f"  R:R: {self.risk_reward:.1f} | Confidence: {self.confidence:.0f}%\n"
            f"  Style: {self.style.value}\n"
            f"  Reason: {self.entry_reason.value}\n"
            f"  Reasoning: {self.reasoning}"
        )


class SignalEngine:
    """Generate trading signals based on DoopieCash APA strategy rules."""

    def __init__(self, config: dict):
        self.config = config
        self.indicators = IndicatorCalculator()
        self.structure = MarketStructureAnalyzer(config)

    def analyze(self, htf_df: pd.DataFrame, mtf_df: pd.DataFrame,
                ltf_df: pd.DataFrame, symbol: str = "") -> TradeSignal:
        """
        Main analysis - generates trade signal.

        Flow:
        1. Determine HTF trend (4H/1H) via market structure (HH/HL/LH/LL)
        2. Check for recent BOS in trade direction
        3. Check ADX for trend strength
        4. Check ATR for volatility
        5. Detect APA on LTF (15m)
        6. Check for void retest opportunity
        7. Check for liquidity sweep opportunity
        8. Check for compression breakout
        9. Check if price is at key level
        10. Check for confirmation pattern
        11. Calculate entry/SL/TP with proper R:R
        """
        # Calculate indicators on all timeframes
        htf_ind = self.indicators.calculate_all(htf_df, self.config)
        mtf_ind = self.indicators.calculate_all(mtf_df, self.config)
        ltf_ind = self.indicators.calculate_all(ltf_df, self.config)

        # Step 1: HTF trend bias via market structure
        trend_bias = self._determine_trend_bias(htf_ind)
        if trend_bias == SignalType.NONE:
            return self._no_signal(symbol, "No clear HTF trend bias")

        # Step 2: Check for BOS confirmation
        bos_bull = htf_ind['bos_bull'].iloc[-5:].any() if len(htf_ind) > 5 else False
        bos_bear = htf_ind['bos_bear'].iloc[-5:].any() if len(htf_ind) > 5 else False

        # BOS should confirm the trade direction
        if trend_bias == SignalType.LONG and not bos_bull:
            # Allow if there's no recent BOS in either direction (fresh structure)
            if bos_bear:
                return self._no_signal(symbol, "Bearish BOS on HTF contradicts long bias")
        elif trend_bias == SignalType.SHORT and not bos_bear:
            if bos_bull:
                return self._no_signal(symbol, "Bullish BOS on HTF contradicts short bias")

        # Step 3: ADX filter
        current_adx = htf_ind['adx'].iloc[-1]
        if pd.isna(current_adx) or current_adx < self.config.get('trend_filter', {}).get('adx_threshold', 20):
            return self._no_signal(symbol, f"ADX {current_adx:.1f} below threshold")

        # Step 4: ATR volatility filter
        current_atr = mtf_ind['atr'].iloc[-1]
        atr_avg = mtf_ind['atr_sma'].iloc[-1]
        if pd.isna(current_atr) or pd.isna(atr_avg):
            return self._no_signal(symbol, "ATR data insufficient")
        if current_atr < atr_avg * self.config.get('volatility', {}).get('min_atr_multiple', 0.8):
            return self._no_signal(symbol, f"ATR {current_atr:.2f} below minimum")

        # Step 5: Find key levels (HTF > LTF priority)
        htf_levels = self.structure.find_key_levels_vectorized(htf_df, up_to_idx=len(htf_df) - 1)
        mtf_levels = self.structure.find_key_levels_vectorized(mtf_df, up_to_idx=len(mtf_df) - 1)
        ltf_levels = self.structure.find_key_levels_vectorized(ltf_df, up_to_idx=len(ltf_df) - 1)

        all_levels = self._merge_levels(htf_levels, mtf_levels, ltf_levels)

        # Step 6: Detect APA on LTF
        apa = self._detect_apa(ltf_df)
        if not apa:
            return self._no_signal(symbol, "No APA detected on LTF")

        current_price = ltf_df['close'].iloc[-1]

        # Step 7: Check for void retest opportunity (highest priority)
        void_signal = self._check_void_retest(ltf_df, current_price, trend_bias, current_atr, apa, symbol)
        if void_signal and void_signal.signal != SignalType.NONE:
            return void_signal

        # Step 8: Check for liquidity sweep opportunity
        sweep_signal = self._check_liquidity_sweep(mtf_df, current_price, trend_bias, current_atr, apa, symbol)
        if sweep_signal and sweep_signal.signal != SignalType.NONE:
            return sweep_signal

        # Step 9: Check for compression breakout
        comp_signal = self._check_compression_breakout(ltf_df, current_price, trend_bias, current_atr, apa, symbol)
        if comp_signal and comp_signal.signal != SignalType.NONE:
            return comp_signal

        # Step 10: Check if APA is at a key level (standard entry)
        if trend_bias == SignalType.LONG:
            if apa['direction'] != 'long':
                return self._no_signal(symbol, f"APA is {apa['direction']}, need long for bullish bias")
            level = self.structure.find_nearest_support(current_price, all_levels)
            if level is None:
                return self._no_signal(symbol, "No nearby support for long")
            distance_pct = (current_price - level['price']) / (current_price + 1e-10)
            if distance_pct > 0.015:
                return self._no_signal(symbol, f"Price {distance_pct:.2%} above support - too far")
            return self._check_long_entry(ltf_df, level, current_price, current_adx,
                                          current_atr, atr_avg, apa, symbol,
                                          EntryReason.APA_AT_LEVEL)
        else:
            if apa['direction'] != 'short':
                return self._no_signal(symbol, f"APA is {apa['direction']}, need short for bearish bias")
            level = self.structure.find_nearest_resistance(current_price, all_levels)
            if level is None:
                return self._no_signal(symbol, "No nearby resistance for short")
            distance_pct = (level['price'] - current_price) / (current_price + 1e-10)
            if distance_pct > 0.015:
                return self._no_signal(symbol, f"Price {distance_pct:.2%} below resistance - too far")
            return self._check_short_entry(ltf_df, level, current_price, current_adx,
                                           current_atr, atr_avg, apa, symbol,
                                           EntryReason.APA_AT_LEVEL)

    def _determine_trend_bias(self, df: pd.DataFrame) -> SignalType:
        """Determine trend bias using market structure (HH/HL/LH/LL)."""
        # Primary: Use EMA crossover
        ema_fast = df['ema_fast'].iloc[-1]
        ema_slow = df['ema_slow'].iloc[-1]

        if pd.isna(ema_fast) or pd.isna(ema_slow):
            return SignalType.NONE

        ema_bias = SignalType.LONG if ema_fast > ema_slow else SignalType.SHORT

        # Confirm with swing point structure
        swing_points = self.indicators.find_swing_points(df, lookback=5)
        regime = self.indicators.determine_market_regime(swing_points)

        # If structure and EMAs agree, strong signal
        if regime == MarketRegime.TRENDING_UP and ema_bias == SignalType.LONG:
            return SignalType.LONG
        elif regime == MarketRegime.TRENDING_DOWN and ema_bias == SignalType.SHORT:
            return SignalType.SHORT
        elif regime == MarketRegime.RANGING:
            return SignalType.NONE  # No clear bias in ranging market
        else:
            return ema_bias  # Use EMA as tiebreaker

    def _detect_apa(self, df: pd.DataFrame) -> Optional[Dict]:
        """
        Detect APA (Abrupte Prijs Actie) - Abrupt Price Action.
        Large body candle with high volume relative to average.
        """
        if len(df) < 25:
            return None

        last = df.iloc[-1]
        body = abs(last['close'] - last['open'])
        candle_range = last['high'] - last['low']

        if candle_range == 0:
            return None

        body_ratio = body / candle_range

        # Volume check
        vol_sma = df['volume'].rolling(20).mean().iloc[-1]
        vol_ratio = last['volume'] / (vol_sma + 1e-10)

        # ATR check
        atr = df['high'].sub(df['low']).rolling(14).mean().iloc[-1]
        if pd.isna(atr) or atr == 0:
            return None

        # APA criteria: large body (>55% of range), high volume (>1.3x avg), large candle (>1.2x ATR)
        if (body_ratio < 0.55 or
            vol_ratio < 1.3 or
            candle_range < atr * 1.2):
            return None

        direction = 'long' if last['close'] > last['open'] else 'short'
        strength = body_ratio * vol_ratio * (candle_range / atr)

        return {
            'direction': direction,
            'strength': strength,
            'body_ratio': body_ratio,
            'vol_ratio': vol_ratio,
            'candle_range': candle_range,
            'body_high': max(last['open'], last['close']),
            'body_low': min(last['open'], last['close']),
            'idx': len(df) - 1
        }

    def _check_void_retest(self, df: pd.DataFrame, current_price: float,
                           trend_bias: SignalType, atr: float,
                           apa: Dict, symbol: str) -> Optional[TradeSignal]:
        """
        Check for void retest entry opportunity.

        DoopieCash void retest rules:
        1. A void (leegte) is the body zone of a previous APA candle
        2. Price moves away from the void
        3. Price returns to retest the void zone
        4. Enter in the original void direction with confirmation
        """
        if len(df) < 30:
            return None

        # Find recent voids (APA candles in last 20 bars)
        recent_bars = df.iloc[-25:-1]  # Exclude current bar
        for i in range(len(recent_bars) - 1, max(len(recent_bars) - 20, -1), -1):
            row = recent_bars.iloc[i]
            body = abs(row['close'] - row['open'])
            candle_range = row['high'] - row['low']

            if candle_range == 0:
                continue

            body_ratio = body / candle_range
            vol_sma = df['volume'].rolling(20).mean().iloc[-(25 - i)]
            vol_ratio = row['volume'] / (vol_sma + 1e-10)

            if pd.isna(vol_ratio):
                continue

            # Check if this was an APA candle (potential void origin)
            atr_val = df['high'].sub(df['low']).rolling(14).mean().iloc[-(25 - i)]
            if pd.isna(atr_val) or atr_val == 0:
                continue

            if body_ratio < 0.55 or vol_ratio < 1.3 or candle_range < atr_val * 1.2:
                continue

            # This is a void-origin candle
            void_high = max(row['open'], row['close'])
            void_low = min(row['open'], row['close'])
            void_direction = 'long' if row['close'] > row['open'] else 'short'

            # Check if current price is retesting this void zone
            in_void = void_low <= current_price <= void_high

            # Allow retest within 0.3% of void boundaries
            proximity = atr * 0.003
            near_void = (abs(current_price - void_high) < proximity or
                        abs(current_price - void_low) < proximity or
                        (void_low - proximity <= current_price <= void_high + proximity))

            if not (in_void or near_void):
                continue

            # Direction must match trend bias
            if void_direction == 'long' and trend_bias != SignalType.LONG:
                continue
            if void_direction == 'short' and trend_bias != SignalType.SHORT:
                continue

            # Check for confirmation
            if void_direction == 'long':
                trigger = self._check_bullish_trigger(df)
                if not trigger:
                    continue

                entry = current_price
                stop = void_low - atr * 0.5  # SL below void zone
                risk = entry - stop

                if risk <= 0:
                    continue

                tp1 = entry + risk * 1.5
                tp2 = entry + risk * 3.0
                tp3 = entry + risk * 5.0
                rr = (tp2 - entry) / risk  # Correct R:R calculation

                confidence = self._calculate_confidence(
                    self._get_current_adx(df), atr,
                    df['atr_sma'].iloc[-1] if 'atr_sma' in df.columns else atr,
                    apa_strength=apa['strength']
                )

                return TradeSignal(
                    signal=SignalType.LONG,
                    entry_price=entry,
                    stop_loss=stop,
                    take_profit_1=tp1,
                    take_profit_2=tp2,
                    take_profit_3=tp3,
                    risk_reward=rr,
                    confidence=confidence,
                    style=TradingStyle.DAYTRADING,
                    reasoning=f"VOID RETEST LONG at {void_low:.2f}-{void_high:.2f} | {trigger}",
                    entry_reason=EntryReason.VOID_RETEST,
                    symbol=symbol
                )
            else:
                trigger = self._check_bearish_trigger(df)
                if not trigger:
                    continue

                entry = current_price
                stop = void_high + atr * 0.5  # SL above void zone
                risk = stop - entry

                if risk <= 0:
                    continue

                tp1 = entry - risk * 1.5
                tp2 = entry - risk * 3.0
                tp3 = entry - risk * 5.0
                rr = (entry - tp2) / risk  # Correct R:R calculation

                confidence = self._calculate_confidence(
                    self._get_current_adx(df), atr,
                    df['atr_sma'].iloc[-1] if 'atr_sma' in df.columns else atr,
                    apa_strength=apa['strength']
                )

                return TradeSignal(
                    signal=SignalType.SHORT,
                    entry_price=entry,
                    stop_loss=stop,
                    take_profit_1=tp1,
                    take_profit_2=tp2,
                    take_profit_3=tp3,
                    risk_reward=rr,
                    confidence=confidence,
                    style=TradingStyle.DAYTRADING,
                    reasoning=f"VOID RETEST SHORT at {void_low:.2f}-{void_high:.2f} | {trigger}",
                    entry_reason=EntryReason.VOID_RETEST,
                    symbol=symbol
                )

        return None

    def _check_liquidity_sweep(self, df: pd.DataFrame, current_price: float,
                                trend_bias: SignalType, atr: float,
                                apa: Dict, symbol: str) -> Optional[TradeSignal]:
        """
        Check for liquidity sweep entry opportunity.

        DoopieCash liquidity sweep rules:
        1. Price sweeps beyond equal highs/lows (traps retail stops)
        2. Candle closes back inside the range (rejection)
        3. Enter in the direction AWAY from the sweep
        4. SL beyond the sweep extreme
        """
        if len(df) < 30:
            return None

        swing_points = self.indicators.find_swing_points(df, lookback=10)
        sweeps = self.indicators.detect_liquidity_sweeps(df, swing_points, lookback=20)

        # Check recent sweeps (last 3 bars)
        for sweep in reversed(sweeps):
            if sweep['sweep_idx'] < len(df) - 4:
                continue  # Too old

            if sweep['direction'] == 'sweep_highs':
                # Price swept above highs, then rejected → look for SHORT
                if trend_bias != SignalType.SHORT:
                    continue

                trigger = self._check_bearish_trigger(df)
                if not trigger:
                    continue

                entry = current_price
                stop = sweep['sweep_high'] + atr * 0.3  # SL above sweep extreme
                risk = stop - entry

                if risk <= 0:
                    continue

                tp1 = entry - risk * 1.5
                tp2 = entry - risk * 3.0
                tp3 = entry - risk * 5.0
                rr = (entry - tp2) / risk

                confidence = self._calculate_confidence(
                    self._get_current_adx(df), atr,
                    df['atr_sma'].iloc[-1] if 'atr_sma' in df.columns else atr,
                    apa_strength=sweep['strength']
                )

                return TradeSignal(
                    signal=SignalType.SHORT,
                    entry_price=entry,
                    stop_loss=stop,
                    take_profit_1=tp1,
                    take_profit_2=tp2,
                    take_profit_3=tp3,
                    risk_reward=rr,
                    confidence=confidence + 5,  # Bonus for liquidity sweep
                    style=TradingStyle.DAYTRADING,
                    reasoning=f"LIQUIDITY SWEEP SHORT | Swept {sweep['swept_level']:.2f} | {trigger}",
                    entry_reason=EntryReason.LIQUIDITY_SWEEP,
                    symbol=symbol
                )

            elif sweep['direction'] == 'sweep_lows':
                # Price swept below lows, then rejected → look for LONG
                if trend_bias != SignalType.LONG:
                    continue

                trigger = self._check_bullish_trigger(df)
                if not trigger:
                    continue

                entry = current_price
                stop = sweep['sweep_low'] - atr * 0.3  # SL below sweep extreme
                risk = entry - stop

                if risk <= 0:
                    continue

                tp1 = entry + risk * 1.5
                tp2 = entry + risk * 3.0
                tp3 = entry + risk * 5.0
                rr = (tp2 - entry) / risk

                confidence = self._calculate_confidence(
                    self._get_current_adx(df), atr,
                    df['atr_sma'].iloc[-1] if 'atr_sma' in df.columns else atr,
                    apa_strength=sweep['strength']
                )

                return TradeSignal(
                    signal=SignalType.LONG,
                    entry_price=entry,
                    stop_loss=stop,
                    take_profit_1=tp1,
                    take_profit_2=tp2,
                    take_profit_3=tp3,
                    risk_reward=rr,
                    confidence=confidence + 5,  # Bonus for liquidity sweep
                    style=TradingStyle.DAYTRADING,
                    reasoning=f"LIQUIDITY SWEEP LONG | Swept {sweep['swept_level']:.2f} | {trigger}",
                    entry_reason=EntryReason.LIQUIDITY_SWEEP,
                    symbol=symbol
                )

        return None

    def _check_compression_breakout(self, df: pd.DataFrame, current_price: float,
                                     trend_bias: SignalType, atr: float,
                                     apa: Dict, symbol: str) -> Optional[TradeSignal]:
        """
        Check for compression breakout entry.

        DoopieCash compression rules:
        1. Identify compression via BB squeeze + declining ATR
        2. Wait for breakout candle (large candle with volume)
        3. Enter on breakout in trend direction
        4. SL at the compression boundary
        """
        if len(df) < 30:
            return None

        # Check if there was recent compression (within last 5 bars)
        comp = IndicatorCalculator.detect_compression(df)
        was_compressed = comp['was_compressed'].iloc[-6:-1].any() if len(comp) > 6 else False
        is_breakout = comp['compression_breakout'].iloc[-1] if len(comp) > 0 else False

        if not (was_compressed and is_breakout):
            return None

        # Check that current bar is an APA (breakout candle)
        if not apa or apa['direction'] == 'neutral':
            return None

        # Direction must match trend bias
        if apa['direction'] == 'long' and trend_bias != SignalType.LONG:
            return None
        if apa['direction'] == 'short' and trend_bias != SignalType.SHORT:
            return None

        trigger = (self._check_bullish_trigger(df) if apa['direction'] == 'long'
                   else self._check_bearish_trigger(df))

        if not trigger:
            return None

        # SL at compression boundary
        bb_lower = df['bb_lower'].iloc[-1] if 'bb_lower' in df.columns else current_price - atr * 2
        bb_upper = df['bb_upper'].iloc[-1] if 'bb_upper' in df.columns else current_price + atr * 2

        if apa['direction'] == 'long':
            entry = current_price
            stop = min(bb_lower, current_price - atr * 1.0)
            risk = entry - stop

            if risk <= 0:
                return None

            tp1 = entry + risk * 1.5
            tp2 = entry + risk * 3.0
            tp3 = entry + risk * 5.0
            rr = (tp2 - entry) / risk

            confidence = self._calculate_confidence(
                self._get_current_adx(df), atr,
                df['atr_sma'].iloc[-1] if 'atr_sma' in df.columns else atr,
                apa_strength=apa['strength']
            )

            return TradeSignal(
                signal=SignalType.LONG,
                entry_price=entry,
                stop_loss=stop,
                take_profit_1=tp1,
                take_profit_2=tp2,
                take_profit_3=tp3,
                risk_reward=rr,
                confidence=confidence,
                style=TradingStyle.DAYTRADING,
                reasoning=f"COMPRESSION BREAKOUT LONG | {trigger}",
                entry_reason=EntryReason.COMPRESSION_BREAKOUT,
                symbol=symbol
            )
        else:
            entry = current_price
            stop = max(bb_upper, current_price + atr * 1.0)
            risk = stop - entry

            if risk <= 0:
                return None

            tp1 = entry - risk * 1.5
            tp2 = entry - risk * 3.0
            tp3 = entry - risk * 5.0
            rr = (entry - tp2) / risk

            confidence = self._calculate_confidence(
                self._get_current_adx(df), atr,
                df['atr_sma'].iloc[-1] if 'atr_sma' in df.columns else atr,
                apa_strength=apa['strength']
            )

            return TradeSignal(
                signal=SignalType.SHORT,
                entry_price=entry,
                stop_loss=stop,
                take_profit_1=tp1,
                take_profit_2=tp2,
                take_profit_3=tp3,
                risk_reward=rr,
                confidence=confidence,
                style=TradingStyle.DAYTRADING,
                reasoning=f"COMPRESSION BREAKOUT SHORT | {trigger}",
                entry_reason=EntryReason.COMPRESSION_BREAKOUT,
                symbol=symbol
            )

    def _check_long_entry(self, df: pd.DataFrame, level: Dict,
                          current_price: float, adx: float, atr: float,
                          atr_avg: float, apa: Dict, symbol: str,
                          entry_reason: EntryReason = EntryReason.APA_AT_LEVEL) -> TradeSignal:
        # Check for bullish confirmation
        trigger = self._check_bullish_trigger(df)
        if not trigger:
            return self._no_signal(symbol, "No bullish trigger at support")

        entry = current_price
        stop = level['price'] - (atr * self.config.get('volatility', {}).get('atr_multiplier_stop', 1.0))
        stop = max(stop, level['price'] - atr * 0.5)
        risk = entry - stop

        if risk <= 0:
            return self._no_signal(symbol, "Invalid stop placement")

        tp1 = entry + (risk * 1.5)
        tp2 = entry + (risk * 3.0)
        tp3 = entry + (risk * 5.0)
        rr = (tp2 - entry) / risk  # Correct R:R calculation

        confidence = self._calculate_confidence(adx, atr, atr_avg, level.get('strength', 0.5), apa['strength'])

        return TradeSignal(
            signal=SignalType.LONG,
            entry_price=entry,
            stop_loss=stop,
            take_profit_1=tp1,
            take_profit_2=tp2,
            take_profit_3=tp3,
            risk_reward=rr,
            confidence=confidence,
            style=TradingStyle.DAYTRADING,
            reasoning=f"LONG APA ({apa['direction']}) at support {level['price']:.2f} | {trigger} | ADX:{adx:.0f} ATR:{atr:.0f}",
            entry_reason=entry_reason,
            symbol=symbol
        )

    def _check_short_entry(self, df: pd.DataFrame, level: Dict,
                           current_price: float, adx: float, atr: float,
                           atr_avg: float, apa: Dict, symbol: str,
                           entry_reason: EntryReason = EntryReason.APA_AT_LEVEL) -> TradeSignal:
        trigger = self._check_bearish_trigger(df)
        if not trigger:
            return self._no_signal(symbol, "No bearish trigger at resistance")

        entry = current_price
        stop = level['price'] + (atr * self.config.get('volatility', {}).get('atr_multiplier_stop', 1.0))
        stop = min(stop, level['price'] + atr * 0.5)
        risk = stop - entry

        if risk <= 0:
            return self._no_signal(symbol, "Invalid stop placement")

        tp1 = entry - (risk * 1.5)
        tp2 = entry - (risk * 3.0)
        tp3 = entry - (risk * 5.0)
        rr = (entry - tp2) / risk  # Correct R:R calculation

        confidence = self._calculate_confidence(adx, atr, atr_avg, level.get('strength', 0.5), apa['strength'])

        return TradeSignal(
            signal=SignalType.SHORT,
            entry_price=entry,
            stop_loss=stop,
            take_profit_1=tp1,
            take_profit_2=tp2,
            take_profit_3=tp3,
            risk_reward=rr,
            confidence=confidence,
            style=TradingStyle.DAYTRADING,
            reasoning=f"SHORT APA ({apa['direction']}) at resistance {level['price']:.2f} | {trigger} | ADX:{adx:.0f} ATR:{atr:.0f}",
            entry_reason=entry_reason,
            symbol=symbol
        )

    def _check_bullish_trigger(self, df: pd.DataFrame) -> Optional[str]:
        """Check for bullish confirmation patterns."""
        if len(df) < 3:
            return None
        last = df.iloc[-1]
        prev = df.iloc[-2]
        body = abs(last['close'] - last['open'])
        lower_wick = min(last['open'], last['close']) - last['low']
        upper_wick = last['high'] - max(last['open'], last['close'])

        if body > 0 and lower_wick > body * 2 and lower_wick > upper_wick * 2:
            return "Bullish Pin Bar"
        prev_body = abs(prev['close'] - prev['open'])
        if (last['close'] > last['open'] and prev['close'] < prev['open'] and
                last['close'] > prev['open'] and body > prev_body):
            return "Bullish Engulfing"
        if body > 0 and lower_wick > body * 2.5 and upper_wick < body * 0.3:
            return "Hammer"
        if len(df) >= 14:
            rsi_val = df['rsi'].iloc[-1] if 'rsi' in df.columns else None
            if rsi_val and not pd.isna(rsi_val) and rsi_val < 35:
                return "RSI Oversold Bounce"
        return None

    def _check_bearish_trigger(self, df: pd.DataFrame) -> Optional[str]:
        """Check for bearish confirmation patterns."""
        if len(df) < 3:
            return None
        last = df.iloc[-1]
        prev = df.iloc[-2]
        body = abs(last['close'] - last['open'])
        lower_wick = min(last['open'], last['close']) - last['low']
        upper_wick = last['high'] - max(last['open'], last['close'])

        if body > 0 and upper_wick > body * 2 and upper_wick > lower_wick * 2:
            return "Bearish Pin Bar"
        prev_body = abs(prev['close'] - prev['open'])
        if (last['close'] < last['open'] and prev['close'] > prev['open'] and
                last['close'] < prev['open'] and body > prev_body):
            return "Bearish Engulfing"
        if body > 0 and upper_wick > body * 2.5 and lower_wick < body * 0.3:
            return "Shooting Star"
        if len(df) >= 14:
            rsi_val = df['rsi'].iloc[-1] if 'rsi' in df.columns else None
            if rsi_val and not pd.isna(rsi_val) and rsi_val > 65:
                return "RSI Overbought Rejection"
        return None

    def _calculate_confidence(self, adx: float, atr: float, atr_avg: float,
                              level_strength: float = 0.5, apa_strength: float = 1.0) -> float:
        confidence = 35
        if adx > 40:
            confidence += 25
        elif adx > 30:
            confidence += 15
        elif adx > 25:
            confidence += 10
        vol_ratio = atr / (atr_avg + 1e-10) if atr_avg > 0 else 1
        if vol_ratio > 1.5:
            confidence += 15
        elif vol_ratio > 1.2:
            confidence += 10
        elif vol_ratio > 1.0:
            confidence += 5
        confidence += min(level_strength * 10, 10)
        confidence += min(apa_strength * 2, 5)
        return min(confidence, 100)

    def _get_current_adx(self, df: pd.DataFrame) -> float:
        """Get current ADX value safely."""
        if 'adx' in df.columns:
            val = df['adx'].iloc[-1]
            return val if not pd.isna(val) else 20.0
        return 20.0

    def _merge_levels(self, htf_levels: Dict, mtf_levels: Dict,
                      ltf_levels: Dict) -> Dict:
        """Merge HTF/MTF/LTF levels with HTF priority weighting."""
        all_levels = {'support_levels': [], 'resistance_levels': []}

        for l in htf_levels.get('support_levels', []):
            l = l.copy()
            l['strength'] = min(l['strength'] * 1.5, 1.0)
            l['timeframe'] = 'htf'
            all_levels['support_levels'].append(l)
        for l in htf_levels.get('resistance_levels', []):
            l = l.copy()
            l['strength'] = min(l['strength'] * 1.5, 1.0)
            l['timeframe'] = 'htf'
            all_levels['resistance_levels'].append(l)
        for l in mtf_levels.get('support_levels', []):
            l = l.copy()
            l['timeframe'] = 'mtf'
            all_levels['support_levels'].append(l)
        for l in mtf_levels.get('resistance_levels', []):
            l = l.copy()
            l['timeframe'] = 'mtf'
            all_levels['resistance_levels'].append(l)
        for l in ltf_levels.get('support_levels', []):
            l = l.copy()
            l['timeframe'] = 'ltf'
            all_levels['support_levels'].append(l)
        for l in ltf_levels.get('resistance_levels', []):
            l = l.copy()
            l['timeframe'] = 'ltf'
            all_levels['resistance_levels'].append(l)

        return all_levels

    def _no_signal(self, symbol: str, reason: str) -> TradeSignal:
        return TradeSignal(
            signal=SignalType.NONE,
            entry_price=0, stop_loss=0,
            take_profit_1=0, take_profit_2=0, take_profit_3=0,
            risk_reward=0, confidence=0,
            style=TradingStyle.DAYTRADING,
            reasoning=reason,
            symbol=symbol
        )
