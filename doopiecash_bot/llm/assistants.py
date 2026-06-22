"""
DoopieCash LLM Trading Assistants
Berry: Senior Market Analyst (macro, trend, risk)
Chris: Trade Executor (entries, exits, position management)

Modeled after DoopieCash live stream dynamic where Berry provides
market context and Chris executes trades with precision.
"""

import json
import logging
from datetime import datetime

logger = logging.getLogger('llm_assistants')


class BerryAnalyst:
    """
    Berry: Senior Market Analyst
    
    Responsibilities:
    - Macro market analysis
    - Trend identification
    - Key level mapping
    - Risk assessment
    - Trade approval/veto
    
    Personality: Cautious, data-driven, focuses on the big picture.
    Think of Berry as the one who says "wait, let's check the higher timeframe"
    before Chris enters a trade.
    """
    
    def __init__(self, config):
        self.config = config
        self.last_analysis = None
        self.analysis_history = []
    
    def analyze_market(self, market_data, current_positions):
        """
        Perform comprehensive market analysis.
        
        Returns Berry's assessment:
        - market_regime: trending/ranging/volatile
        - bias: long/short/neutral
        - key_levels: support/resistance zones
        - confidence: 0-100
        - risk_warnings: list of concerns
        """
        prompt = self._build_analysis_prompt(market_data, current_positions)
        
        # For now, use rule-based analysis (can be replaced with LLM call)
        analysis = self._rule_based_analysis(market_data)
        
        self.last_analysis = analysis
        self.analysis_history.append({
            'time': datetime.now(),
            'analysis': analysis
        })
        
        return analysis
    
    def _build_analysis_prompt(self, market_data, positions):
        """Build prompt for Berry's analysis."""
        
        # Extract key data
        htf = market_data.get('1h', {})
        four_h = market_data.get('4h', {})
        
        prompt = f"""You are Berry, a Senior Market Analyst at DoopieCash.

CURRENT MARKET DATA:
- BTC Price: ${market_data.get('current_price', 0):,.2f}
- 1h Trend: {htf.get('trend', 'unknown')}
- 4h Trend: {four_h.get('trend', 'unknown')}
- ADX (1h): {htf.get('adx', 0):.1f}
- RSI (1h): {htf.get('rsi', 0):.1f}
- ATR (1h): {htf.get('atr', 0):.2f}
- Volume vs avg: {htf.get('vol_ratio', 1.0):.2f}x

KEY LEVELS (1h):
{json.dumps(htf.get('levels', []), indent=2)}

OPEN POSITIONS:
{json.dumps(positions, indent=2, default=str)}

ANALYSIS REQUIRED:
1. Market Regime: trending, ranging, or volatile?
2. Bias: long, short, or neutral?
3. Key levels to watch
4. Risk warnings
5. Confidence level (0-100)

Respond in JSON format:
{{
    "market_regime": "trending|ranging|volatile",
    "bias": "long|short|neutral",
    "key_levels": [...],
    "confidence": 0-100,
    "risk_warnings": [...],
    "summary": "Brief analysis summary"
}}
"""
        return prompt
    
    def _rule_based_analysis(self, market_data):
        """Rule-based analysis (fallback when no LLM available)."""
        htf = market_data.get('1h', {})
        price = market_data.get('current_price', 0)
        
        # Determine trend
        ema_20 = htf.get('ema_20', price)
        ema_50 = htf.get('ema_50', price)
        adx = htf.get('adx', 0)
        rsi = htf.get('rsi', 50)
        
        # Trend determination
        if adx > 25:
            if price > ema_50:
                trend = 'uptrend'
            else:
                trend = 'downtrend'
        else:
            trend = 'ranging'
        
        # Bias
        if trend == 'uptrend' and rsi < 70:
            bias = 'long'
            confidence = min(80, 50 + adx)
        elif trend == 'downtrend' and rsi > 30:
            bias = 'short'
            confidence = min(80, 50 + adx)
        else:
            bias = 'neutral'
            confidence = max(20, 50 - adx)
        
        # Risk warnings
        warnings = []
        if rsi > 75:
            warnings.append("RSI overbought - watch for reversal")
        if rsi < 25:
            warnings.append("RSI oversold - watch for bounce")
        if adx < 15:
            warnings.append("Low ADX - choppy market, reduce size")
        if market_data.get('vol_ratio', 1) < 0.5:
            warnings.append("Low volume - moves may not sustain")
        
        return {
            'market_regime': 'trending' if adx > 25 else 'ranging',
            'bias': bias,
            'key_levels': htf.get('levels', []),
            'confidence': confidence,
            'risk_warnings': warnings,
            'summary': f"Market is {trend}. Bias: {bias}. ADX={adx:.1f}, RSI={rsi:.1f}",
            'timestamp': datetime.now().isoformat()
        }
    
    def approve_trade(self, chris_signal, market_analysis):
        """
        Berry approves or vetoes Chris's trade signal.
        
        Returns:
        - approved: bool
        - reason: str
        - adjustments: dict (modified SL/TP if needed)
        """
        analysis = market_analysis or self.last_analysis
        
        if not analysis:
            return {'approved': False, 'reason': 'No market analysis available'}
        
        # Check if trade aligns with Berry's bias
        if analysis['bias'] == 'neutral':
            return {'approved': False, 'reason': 'Berry: Market is neutral, no clear edge'}
        
        if chris_signal['side'] != analysis['bias']:
            return {
                'approved': False,
                'reason': f"Berry: Trade direction ({chris_signal['side']}) conflicts with market bias ({analysis['bias']})"
            }
        
        # Check confidence
        min_confidence = self.config.get('min_confidence', 50)  # Lowered for 15m
        if analysis['confidence'] < min_confidence:
            return {
                'approved': False,
                'reason': f"Berry: Confidence too low ({analysis['confidence']}% < {min_confidence}%)"
            }
        
        # Check risk warnings
        if len(analysis.get('risk_warnings', [])) > 2:
            return {
                'approved': False,
                'reason': f"Berry: Too many risk warnings ({len(analysis['risk_warnings'])})"
            }
        
        return {
            'approved': True,
            'reason': f"Berry: Trade aligns with {analysis['bias']} bias, confidence {analysis['confidence']}%",
            'adjustments': {}
        }


class ChrisExecutor:
    """
    Chris: Trade Execution Specialist
    
    Responsibilities:
    - Identify precise entry points
    - Calculate exact SL/TP levels
    - Size positions correctly
    - Manage open positions
    - Execute exits
    
    Personality: Precise, focused on entries, manages positions carefully.
    Chris is the one who says "okay, I see the setup, here's exactly where we enter."
    """
    
    def __init__(self, config):
        self.config = config
        self.last_signal = None
        self.signal_history = []
    
    def analyze_entry(self, market_data, berry_analysis):
        """
        Analyze for trade entry.
        
        Returns Chris's signal:
        - side: long/short/none
        - entry_price: where to enter
        - stop_loss: where to place SL
        - take_profit: target price
        - size: position size in BTC
        - confidence: 0-100
        - reasoning: why this trade
        """
        # Check if Berry approves trading
        if berry_analysis and berry_analysis.get('bias') == 'neutral':
            return {'side': 'none', 'reasoning': 'Berry says neutral - no trade'}
        
        # Analyze 15m for entry
        ltf = market_data.get('15m', {})
        htf = market_data.get('1h', {})
        
        signal = self._find_entry(ltf, htf, berry_analysis)
        
        if signal and signal['side'] != 'none':
            # Calculate position size
            balance = market_data.get('balance', 10000)
            risk_pct = self.config.get('risk_per_trade', 0.01)
            
            risk_amount = balance * risk_pct
            entry = signal['entry_price']
            sl = signal['stop_loss']
            
            if signal['side'] == 'long':
                risk_per_unit = entry - sl
            else:
                risk_per_unit = sl - entry
            
            if risk_per_unit > 0:
                size = risk_amount / risk_per_unit
                notional = size * entry
                max_notional = balance * self.config.get('leverage', 3) * 0.9
                
                if notional > max_notional:
                    size = max_notional / entry
                
                signal['size'] = round(size, 6)
                signal['margin_required'] = round(size * entry / self.config.get('leverage', 3), 2)
        
        self.last_signal = signal
        if signal:
            self.signal_history.append({
                'time': datetime.now(),
                'signal': signal
            })
        
        return signal
    
    def _find_entry(self, ltf, htf, berry_analysis):
        """Find entry based on price action and levels."""
        price = ltf.get('current_price', 0)
        atr = ltf.get('atr', 0)
        
        if atr == 0 or price == 0:
            return {'side': 'none', 'reasoning': 'No data available'}
        
        # Optimized APA detection (strict_apa config)
        apa = ltf.get('apa_detected', False)
        apa_direction = ltf.get('apa_direction', None)
        
        # Check trend alignment
        ema_20 = ltf.get('ema_20', price)
        ema_50 = ltf.get('ema_50', price)
        rsi = ltf.get('rsi', 50)
        
        # Find nearest level
        levels = htf.get('levels', [])
        nearest_level = None
        min_dist = float('inf')
        
        for level in levels:
            dist = abs(price - level['price']) / price
            if dist < 0.008 and dist < min_dist:  # Tighter proximity (0.8%)
                min_dist = dist
                nearest_level = level
        
        # Entry logic
        if apa and apa_direction:
            # APA detected - look for entry
            if apa_direction == 'long':
                # Check if at support level AND trending up
                if nearest_level and nearest_level['type'] == 'support':
                    entry = price
                    sl = entry - atr * self.config.get('sl_atr_mult', 1.5)  # Tight SL
                    tp = entry + (entry - sl) * self.config.get('min_rr', 2.5)
                    
                    return {
                        'side': 'long',
                        'entry_price': entry,
                        'stop_loss': round(sl, 2),
                        'take_profit': round(tp, 2),
                        'confidence': 75,
                        'reasoning': f"APA long at support ${nearest_level['price']:,.2f}, "
                                   f"RSI={rsi:.1f}, ATR={atr:.2f}, SL={self.config.get('sl_atr_mult', 1.5)}xATR"
                    }
            
            elif apa_direction == 'short':
                if nearest_level and nearest_level['type'] == 'resistance':
                    entry = price
                    sl = entry + atr * self.config.get('sl_atr_mult', 1.5)  # Tight SL
                    tp = entry - (sl - entry) * self.config.get('min_rr', 2.5)
                    
                    return {
                        'side': 'short',
                        'entry_price': entry,
                        'stop_loss': round(sl, 2),
                        'take_profit': round(tp, 2),
                        'confidence': 75,
                        'reasoning': f"APA short at resistance ${nearest_level['price']:,.2f}, "
                                   f"RSI={rsi:.1f}, ATR={atr:.2f}, SL={self.config.get('sl_atr_mult', 1.5)}xATR"
                    }
        
        # No valid entry
        return {
            'side': 'none',
            'confidence': 0,
            'reasoning': f"No valid entry: APA={apa}, Level={'found' if nearest_level else 'none'}, "
                        f"RSI={rsi:.1f}"
        }
    
    def manage_position(self, position, current_price):
        """
        Manage an open position.
        
        Returns action:
        - hold: do nothing
        - adjust_sl: move stop loss
        - partial_close: take partial profits
        - close: exit full position
        """
        entry = position['entry_price']
        sl = position['stop_loss']
        tp = position['take_profit']
        side = position['side']
        
        if side == 'long':
            pnl_pct = (current_price - entry) / entry
            risk = entry - sl
            current_rr = (current_price - entry) / risk if risk > 0 else 0
        else:
            pnl_pct = (entry - current_price) / entry
            risk = sl - entry
            current_rr = (entry - current_price) / risk if risk > 0 else 0
        
        # Trailing stop logic
        trailing_start = self.config.get('trailing_start_rr', 2.0)
        if current_rr >= trailing_start:
            return {
                'action': 'adjust_sl',
                'reason': f"Trailing stop: {current_rr:.1f}R reached"
            }
        
        # Check if position is deep in profit
        if pnl_pct > 0.02:  # 2% profit
            return {
                'action': 'hold',
                'reason': f"Position profitable at {pnl_pct:.1%}"
            }
        
        # Check if position is losing
        if pnl_pct < -0.01:  # 1% loss
            return {
                'action': 'hold',
                'reason': f"Position in loss at {pnl_pct:.1%}, waiting for reversal"
            }
        
        return {'action': 'hold', 'reason': 'Position within normal range'}
