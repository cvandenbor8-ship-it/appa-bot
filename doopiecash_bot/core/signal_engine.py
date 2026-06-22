"""
Signal Engine - Generates trading signals based on DoopieCash v2 strategy rules.
"""
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict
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
    """Represents a trading signal with all necessary parameters."""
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
    """Generate trading signals based on strategy rules."""

    def __init__(self, config: dict):
        self.config = config
        self.indicators = IndicatorCalculator()
        self.structure = MarketStructureAnalyzer(config)

    def analyze(self, htf_df: pd.DataFrame, mtf_df: pd.DataFrame,
                ltf_df: pd.DataFrame, symbol: str = "") -> TradeSignal:
        """Main analysis function - generates a trade signal.

        Args:
            htf_df: Higher timeframe data (4H)
            mtf_df: Medium timeframe data (1H)
            ltf_df: Lower timeframe data (15M)
            symbol: Trading pair symbol

        Returns:
            TradeSignal with entry/exit parameters or NONE
        """
        # Calculate indicators
        htf_indicators = self.indicators.calculate_all(htf_df, self.config)
        mtf_indicators = self.indicators.calculate_all(mtf_df, self.config)
        ltf_indicators = self.indicators.calculate_all(ltf_df, self.config)

        # Step 1: Determine higher timeframe trend
        trend_bias = self._determine_trend_bias(htf_indicators)

        if trend_bias == SignalType.NONE:
            return self._no_signal(symbol, "No clear HTF trend bias")

        # Step 2: Check trend strength (ADX)
        current_adx = htf_indicators['adx'].iloc[-1]
        if pd.isna(current_adx) or current_adx < self.config['trend_filter']['adx_threshold']:
            return self._no_signal(symbol, f"ADX {current_adx:.1f} below threshold {self.config['trend_filter']['adx_threshold']}")

        # Step 3: Check volatility filter (ATR)
        current_atr = mtf_indicators['atr'].iloc[-1]
        atr_avg = mtf_indicators['atr_sma'].iloc[-1]
        if pd.isna(current_atr) or pd.isna(atr_avg):
            return self._no_signal(symbol, "ATR data insufficient")
        if current_atr < atr_avg * self.config['volatility']['min_atr_multiple']:
            return self._no_signal(symbol, f"ATR {current_atr:.2f} below minimum threshold")

        # Step 4: Find key levels
        levels = self.structure.find_key_levels(mtf_df)
        current_price = ltf_df['close'].iloc[-1]

        # Step 5: Check for entry at key level with price action trigger
        if trend_bias == SignalType.LONG:
            return self._check_long_entry(ltf_indicators, levels, current_price, current_adx, current_atr, atr_avg, symbol)
        else:
            return self._check_short_entry(ltf_indicators, levels, current_price, current_adx, current_atr, atr_avg, symbol)

    def _determine_trend_bias(self, df: pd.DataFrame) -> SignalType:
        """Determine trend direction from EMA alignment."""
        ema_fast = df['ema_fast'].iloc[-1]
        ema_slow = df['ema_slow'].iloc[-1]

        if pd.isna(ema_fast) or pd.isna(ema_slow):
            return SignalType.NONE

        if ema_fast > ema_slow:
            return SignalType.LONG
        elif ema_fast < ema_slow:
            return SignalType.SHORT
        return SignalType.NONE

    def _check_long_entry(self, df: pd.DataFrame, levels: Dict,
                          current_price: float, adx: float, atr: float,
                          atr_avg: float, symbol: str) -> TradeSignal:
        """Check for long entry conditions."""
        # Find nearest support
        support = self.structure.find_nearest_support(current_price, levels)
        if support is None:
            return self._no_signal(symbol, "No nearby support level for long")

        # Check if price is near support (within 1%)
        distance_pct = (current_price - support['price']) / current_price
        if distance_pct > 0.01:
            return self._no_signal(symbol, f"Price {distance_pct:.2%} above support - too far")

        # Check for bullish price action trigger
        trigger = self._check_bullish_trigger(df)
        if not trigger:
            return self._no_signal(symbol, "No bullish trigger at support")

        # Calculate trade parameters
        entry = current_price
        stop = support['price'] - (atr * self.config['volatility']['atr_multiplier_stop'])
        stop = max(stop, support['price'] - atr)  # Maximum stop distance
        risk = entry - stop

        if risk <= 0:
            return self._no_signal(symbol, "Invalid stop placement")

        tp1 = entry + (risk * 1.5)
        tp2 = entry + (risk * 2.5)
        tp3 = entry + (risk * 3.0)
        rr = risk / (entry - stop)

        confidence = self._calculate_confidence(adx, atr, atr_avg, support['strength'])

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
            reasoning=f"LONG at support {support['price']:.2f} (strength: {support['strength']:.1f}), ADX: {adx:.1f}, ATR: {atr:.2f}, Trigger: {trigger}",
            symbol=symbol
        )

    def _check_short_entry(self, df: pd.DataFrame, levels: Dict,
                           current_price: float, adx: float, atr: float,
                           atr_avg: float, symbol: str) -> TradeSignal:
        """Check for short entry conditions."""
        # Find nearest resistance
        resistance = self.structure.find_nearest_resistance(current_price, levels)
        if resistance is None:
            return self._no_signal(symbol, "No nearby resistance level for short")

        # Check if price is near resistance (within 1%)
        distance_pct = (resistance['price'] - current_price) / current_price
        if distance_pct > 0.01:
            return self._no_signal(symbol, f"Price {distance_pct:.2%} below resistance - too far")

        # Check for bearish price action trigger
        trigger = self._check_bearish_trigger(df)
        if not trigger:
            return self._no_signal(symbol, "No bearish trigger at resistance")

        # Calculate trade parameters
        entry = current_price
        stop = resistance['price'] + (atr * self.config['volatility']['atr_multiplier_stop'])
        stop = min(stop, resistance['price'] + atr)
        risk = stop - entry

        if risk <= 0:
            return self._no_signal(symbol, "Invalid stop placement")

        tp1 = entry - (risk * 1.5)
        tp2 = entry - (risk * 2.5)
        tp3 = entry - (risk * 3.0)
        rr = risk / (stop - entry)

        confidence = self._calculate_confidence(adx, atr, atr_avg, resistance['strength'])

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
            reasoning=f"SHORT at resistance {resistance['price']:.2f} (strength: {resistance['strength']:.1f}), ADX: {adx:.1f}, ATR: {atr:.2f}, Trigger: {trigger}",
            symbol=symbol
        )

    def _check_bullish_trigger(self, df: pd.DataFrame) -> Optional[str]:
        """Check for bullish price action trigger. Returns trigger name or None."""
        if len(df) < 3:
            return None

        last = df.iloc[-1]
        prev = df.iloc[-2]

        body = abs(last['close'] - last['open'])
        lower_wick = min(last['open'], last['close']) - last['low']
        upper_wick = last['high'] - max(last['open'], last['close'])

        # Pin bar (long lower wick)
        if body > 0 and lower_wick > body * 2 and lower_wick > upper_wick * 2:
            return "Bullish Pin Bar"

        # Bullish engulfing
        prev_body = abs(prev['close'] - prev['open'])
        if (last['close'] > last['open'] and
                prev['close'] < prev['open'] and
                last['close'] > prev['open'] and
                last['open'] < prev['close'] and
                body > prev_body):
            return "Bullish Engulfing"

        # Hammer
        if body > 0 and lower_wick > body * 2.5 and upper_wick < body * 0.3:
            return "Hammer"

        # Check RSI divergence (simplified)
        if len(df) >= 14:
            rsi_val = df['rsi'].iloc[-1] if 'rsi' in df.columns else None
            if rsi_val and rsi_val < 35:
                return "RSI Oversold Bounce"

        return None

    def _check_bearish_trigger(self, df: pd.DataFrame) -> Optional[str]:
        """Check for bearish price action trigger. Returns trigger name or None."""
        if len(df) < 3:
            return None

        last = df.iloc[-1]
        prev = df.iloc[-2]

        body = abs(last['close'] - last['open'])
        lower_wick = min(last['open'], last['close']) - last['low']
        upper_wick = last['high'] - max(last['open'], last['close'])

        # Pin bar (long upper wick)
        if body > 0 and upper_wick > body * 2 and upper_wick > lower_wick * 2:
            return "Bearish Pin Bar"

        # Bearish engulfing
        prev_body = abs(prev['close'] - prev['open'])
        if (last['close'] < last['open'] and
                prev['close'] > prev['open'] and
                last['close'] < prev['open'] and
                last['open'] > prev['close'] and
                body > prev_body):
            return "Bearish Engulfing"

        # Shooting star
        if body > 0 and upper_wick > body * 2.5 and lower_wick < body * 0.3:
            return "Shooting Star"

        # Check RSI divergence (simplified)
        if len(df) >= 14:
            rsi_val = df['rsi'].iloc[-1] if 'rsi' in df.columns else None
            if rsi_val and rsi_val > 65:
                return "RSI Overbought Rejection"

        return None

    def _calculate_confidence(self, adx: float, atr: float, atr_avg: float,
                              level_strength: float = 0.5) -> float:
        """Calculate signal confidence score (0-100)."""
        confidence = 40  # Base

        # ADX strength (up to +25)
        if adx > 40:
            confidence += 25
        elif adx > 30:
            confidence += 15
        elif adx > 25:
            confidence += 10

        # Volatility (up to +15)
        vol_ratio = atr / atr_avg if atr_avg > 0 else 1
        if vol_ratio > 1.5:
            confidence += 15
        elif vol_ratio > 1.2:
            confidence += 10
        elif vol_ratio > 1.0:
            confidence += 5

        # Level strength (up to +15)
        confidence += level_strength * 15

        # Volume confirmation would add more here
        # (Volume data would be checked in the calling code)

        return min(confidence, 100)

    def _no_signal(self, symbol: str, reason: str) -> TradeSignal:
        """Return a no-signal result."""
        return TradeSignal(
            signal=SignalType.NONE,
            entry_price=0, stop_loss=0,
            take_profit_1=0, take_profit_2=0, take_profit_3=0,
            risk_reward=0, confidence=0,
            style=TradingStyle.DAYTRADING,
            reasoning=reason,
            symbol=symbol
        )
