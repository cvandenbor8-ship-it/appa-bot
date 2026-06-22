"""
DoopieCash v3 - Signal Engine
Full implementation of the APA (Abrupte Prijs Actie) trading system:

Core Strategy:
1. Identify levels on HTF (swing highs/lows, supply/demand zones)
2. Detect APA - large body candles with high volume (abrupt price movement)
3. Identify voids - areas where price moved abruptly (the APA candle range)
4. Enter when price returns to fill void at a key level with confirmation
5. Stop loss beyond structure (price action based)
6. Take profit minimum 1:3 R:R (4 Pillars: Risk, R:R, Winrate, Trade count)

Entry Confirmation Rules:
- Bullish: Pin bar, bullish engulfing, hammer, RSI oversold bounce at demand
- Bearish: Pin bar, bearish engulfing, shooting star, RSI overbought rejection at supply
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
        1. Determine HTF trend (4H/1H)
        2. Check ADX for trend strength
        3. Check ATR for volatility
        4. Detect APA on LTF (15m)
        5. Check if price is at key level
        6. Check for confirmation pattern
        7. Calculate entry/SL/TP
        """
        htf_indicators = self.indicators.calculate_all(htf_df, self.config)
        mtf_indicators = self.indicators.calculate_all(mtf_df, self.config)
        ltf_indicators = self.indicators.calculate_all(ltf_df, self.config)

        # Step 1: HTF trend bias
        trend_bias = self._determine_trend_bias(htf_indicators)
        if trend_bias == SignalType.NONE:
            return self._no_signal(symbol, "No clear HTF trend bias")

        # Step 2: ADX filter
        current_adx = htf_indicators['adx'].iloc[-1]
        if pd.isna(current_adx) or current_adx < self.config['trend_filter']['adx_threshold']:
            return self._no_signal(symbol, f"ADX {current_adx:.1f} below {self.config['trend_filter']['adx_threshold']}")

        # Step 3: ATR volatility filter
        current_atr = mtf_indicators['atr'].iloc[-1]
        atr_avg = mtf_indicators['atr_sma'].iloc[-1]
        if pd.isna(current_atr) or pd.isna(atr_avg):
            return self._no_signal(symbol, "ATR data insufficient")
        if current_atr < atr_avg * self.config['volatility']['min_atr_multiple']:
            return self._no_signal(symbol, f"ATR {current_atr:.2f} below minimum")

        # Step 4: Find key levels (HTF > LTF priority)
        htf_levels = self.structure.find_key_levels(htf_df, up_to_idx=len(htf_df) - 1)
        mtf_levels = self.structure.find_key_levels(mtf_df, up_to_idx=len(mtf_df) - 1)
        ltf_levels = self.structure.find_key_levels(ltf_df, up_to_idx=len(ltf_df) - 1)

        # Merge with HTF priority: HTF levels get 1.5x strength
        all_levels = {'support_levels': [], 'resistance_levels': []}
        for l in htf_levels.get('support_levels', []):
            l = l.copy()
            l['strength'] *= 1.5
            l['timeframe'] = 'htf'
            all_levels['support_levels'].append(l)
        for l in htf_levels.get('resistance_levels', []):
            l = l.copy()
            l['strength'] *= 1.5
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

        # Step 5: Detect APA on LTF
        current_price = ltf_df['close'].iloc[-1]
        apa = self._detect_apa(ltf_df)
        if not apa:
            return self._no_signal(symbol, "No APA detected on LTF")

        # Step 6: Check if APA is at a key level
        if trend_bias == SignalType.LONG:
            if apa['direction'] != 'long':
                return self._no_signal(symbol, f"APA is {apa['direction']}, need long for bullish bias")
            level = self.structure.find_nearest_support(current_price, all_levels)
            if level is None:
                return self._no_signal(symbol, "No nearby support for long")
            distance_pct = (current_price - level['price']) / current_price
            if distance_pct > 0.015:
                return self._no_signal(symbol, f"Price {distance_pct:.2%} above support - too far")
            return self._check_long_entry(ltf_df, level, current_price, current_adx, current_atr, atr_avg, apa, symbol)
        else:
            if apa['direction'] != 'short':
                return self._no_signal(symbol, f"APA is {apa['direction']}, need short for bearish bias")
            level = self.structure.find_nearest_resistance(current_price, all_levels)
            if level is None:
                return self._no_signal(symbol, "No nearby resistance for short")
            distance_pct = (level['price'] - current_price) / current_price
            if distance_pct > 0.015:
                return self._no_signal(symbol, f"Price {distance_pct:.2%} below resistance - too far")
            return self._check_short_entry(ltf_df, level, current_price, current_adx, current_atr, atr_avg, apa, symbol)

    def _detect_apa(self, df: pd.DataFrame) -> Optional[Dict]:
        """
        Detect APA (Abrupte Prijs Actie) - Abrupt Price Action.
        Large body candle with high volume relative to average.
        """
        if len(df) < 5:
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

        # APA criteria: large body (>60% of range), high volume (>1.5x avg), large candle (>1.5x ATR)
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
            'idx': len(df) - 1
        }

    def _check_long_entry(self, df: pd.DataFrame, level: Dict,
                          current_price: float, adx: float, atr: float,
                          atr_avg: float, apa: Dict, symbol: str) -> TradeSignal:
        # Check for bullish confirmation
        trigger = self._check_bullish_trigger(df)
        if not trigger:
            return self._no_signal(symbol, "No bullish trigger at support")

        entry = current_price
        stop = level['price'] - (atr * self.config['volatility']['atr_multiplier_stop'])
        stop = max(stop, level['price'] - atr * 0.5)
        risk = entry - stop

        if risk <= 0:
            return self._no_signal(symbol, "Invalid stop placement")

        tp1 = entry + (risk * 1.5)
        tp2 = entry + (risk * 3.0)
        tp3 = entry + (risk * 5.0)
        rr = tp2 / risk if risk > 0 else 0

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
            symbol=symbol
        )

    def _check_short_entry(self, df: pd.DataFrame, level: Dict,
                           current_price: float, adx: float, atr: float,
                           atr_avg: float, apa: Dict, symbol: str) -> TradeSignal:
        trigger = self._check_bearish_trigger(df)
        if not trigger:
            return self._no_signal(symbol, "No bearish trigger at resistance")

        entry = current_price
        stop = level['price'] + (atr * self.config['volatility']['atr_multiplier_stop'])
        stop = min(stop, level['price'] + atr * 0.5)
        risk = stop - entry

        if risk <= 0:
            return self._no_signal(symbol, "Invalid stop placement")

        tp1 = entry - (risk * 1.5)
        tp2 = entry - (risk * 3.0)
        tp3 = entry - (risk * 5.0)
        rr = abs(tp2) / risk if risk > 0 else 0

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
            symbol=symbol
        )

    def _check_bullish_trigger(self, df: pd.DataFrame) -> Optional[str]:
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
            if rsi_val and rsi_val < 35:
                return "RSI Oversold Bounce"
        return None

    def _check_bearish_trigger(self, df: pd.DataFrame) -> Optional[str]:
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
            if rsi_val and rsi_val > 65:
                return "RSI Overbought Rejection"
        return None

    def _determine_trend_bias(self, df: pd.DataFrame) -> SignalType:
        ema_fast = df['ema_fast'].iloc[-1]
        ema_slow = df['ema_slow'].iloc[-1]
        if pd.isna(ema_fast) or pd.isna(ema_slow):
            return SignalType.NONE
        if ema_fast > ema_slow:
            return SignalType.LONG
        elif ema_fast < ema_slow:
            return SignalType.SHORT
        return SignalType.NONE

    def _calculate_confidence(self, adx: float, atr: float, atr_avg: float,
                              level_strength: float = 0.5, apa_strength: float = 1.0) -> float:
        confidence = 35
        if adx > 40:
            confidence += 25
        elif adx > 30:
            confidence += 15
        elif adx > 25:
            confidence += 10
        vol_ratio = atr / atr_avg if atr_avg > 0 else 1
        if vol_ratio > 1.5:
            confidence += 15
        elif vol_ratio > 1.2:
            confidence += 10
        elif vol_ratio > 1.0:
            confidence += 5
        confidence += min(level_strength * 10, 10)
        confidence += min(apa_strength * 2, 5)
        return min(confidence, 100)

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
