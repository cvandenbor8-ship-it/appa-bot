"""
Risk Engine - Position sizing, exposure limits, and risk management.
"""
import logging
from typing import Tuple, List, Dict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """Represents an open position."""
    symbol: str
    side: str  # 'long' or 'short'
    entry_price: float
    size: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    take_profit_3: float
    trailing_stop: float = 0.0
    entry_time: float = 0.0
    pnl: float = 0.0
    status: str = "open"
    scale_out_1_done: bool = False
    scale_out_2_done: bool = False
    at_breakeven: bool = False


class RiskEngine:
    """Manage risk, position sizing, and exposure limits."""

    def __init__(self, config: dict):
        self.config = config
        self.daily_pnl: float = 0.0
        self.weekly_pnl: float = 0.0
        self.consecutive_losses: int = 0
        self.open_positions: List[Position] = []
        self.trade_history: List[Dict] = []

    def can_trade(self, signal, account_balance: float,
                  current_drawdown: float) -> Tuple[bool, str]:
        """Check if a new trade is allowed based on risk rules.

        Args:
            signal: TradeSignal object
            account_balance: Current account balance
            current_drawdown: Current drawdown as decimal (e.g. 0.05 = 5%)

        Returns:
            Tuple of (allowed: bool, reason: str)
        """
        # Drawdown circuit breaker
        if current_drawdown >= self.config['max_drawdown_pct']:
            return False, f"Drawdown {current_drawdown:.1%} exceeds limit {self.config['max_drawdown_pct']:.1%}"

        # Daily loss limit
        daily_risk = abs(self.daily_pnl) / account_balance if account_balance > 0 else 0
        if self.daily_pnl < 0 and daily_risk >= self.config['max_risk_per_day']:
            return False, f"Daily loss limit reached ({daily_risk:.1%} >= {self.config['max_risk_per_day']:.1%})"

        # Weekly loss limit
        weekly_risk = abs(self.weekly_pnl) / account_balance if account_balance > 0 else 0
        if self.weekly_pnl < 0 and weekly_risk >= self.config['max_risk_per_week']:
            return False, f"Weekly loss limit reached ({weekly_risk:.1%} >= {self.config['max_risk_per_week']:.1%})"

        # Consecutive losses cool-down
        if self.consecutive_losses >= 3:
            return False, f"3 consecutive losses - cool-down required (currently {self.consecutive_losses})"

        # Maximum open positions
        open_count = len([p for p in self.open_positions if p.status == 'open'])
        if open_count >= self.config['max_open_positions']:
            return False, f"Maximum positions reached ({open_count}/{self.config['max_open_positions']})"

        # Correlated positions check
        correlated = len([p for p in self.open_positions
                         if p.status == 'open' and self._is_correlated(p.symbol, signal.symbol)])
        if correlated >= self.config['max_correlated_positions']:
            return False, f"Maximum correlated positions reached ({correlated}/{self.config['max_correlated_positions']})"

        # Minimum confidence
        if signal.confidence < 60:
            return False, f"Confidence {signal.confidence:.0f}% below minimum 60%"

        # Minimum risk:reward
        if signal.risk_reward < 1.5:
            return False, f"R:R {signal.risk_reward:.1f} below minimum 1.5"

        return True, "Approved"

    def calculate_position_size(self, signal, account_balance: float,
                                 risk_pct: float = None) -> float:
        """Calculate position size based on risk parameters.

        Uses the formula:
            Position Size = (Account × Risk%) / (Entry - Stop)

        Args:
            signal: TradeSignal with entry and stop prices
            account_balance: Current account balance
            risk_pct: Override risk percentage (defaults to config value)

        Returns:
            Position size in base units (e.g. BTC)
        """
        if risk_pct is None:
            risk_pct = self.config['max_risk_per_trade']

        risk_amount = account_balance * risk_pct
        risk_per_unit = abs(signal.entry_price - signal.stop_loss)

        if risk_per_unit <= 0:
            logger.warning("Risk per unit is zero - cannot calculate position size")
            return 0.0

        position_size = risk_amount / risk_per_unit

        # Adjust for confidence (reduce size for lower confidence)
        confidence_factor = signal.confidence / 100.0
        position_size *= confidence_factor

        # Ensure position doesn't exceed max exposure
        max_notional = account_balance * 0.5  # Max 50% of account per position
        max_size = max_notional / signal.entry_price if signal.entry_price > 0 else 0
        position_size = min(position_size, max_size)

        logger.debug(
            f"Position size: {position_size:.6f} "
            f"(risk: ${risk_amount:.2f}, risk/unit: ${risk_per_unit:.2f}, "
            f"confidence adj: {confidence_factor:.2f})"
        )

        return position_size

    def _is_correlated(self, symbol1: str, symbol2: str) -> bool:
        """Check if two symbols are correlated."""
        # Simplified: same base currency = correlated
        base1 = symbol1.replace('/USDT', '').replace('USDT', '').replace('BTC', '').replace('ETH', '')
        base2 = symbol2.replace('/USDT', '').replace('USDT', '').replace('BTC', '').replace('ETH', '')

        # In reality, would use correlation matrix
        # For now, consider BTC and ETH as correlated with each other
        crypto_bases = {'BTC', 'ETH'}
        if base1 in crypto_bases and base2 in crypto_bases:
            return True
        return False

    def create_position(self, signal, size: float, entry_time: float = 0.0) -> Position:
        """Create a new position from a signal."""
        pos = Position(
            symbol=signal.symbol,
            side='long' if signal.signal.value == 'LONG' else 'short',
            entry_price=signal.entry_price,
            size=size,
            stop_loss=signal.stop_loss,
            take_profit_1=signal.take_profit_1,
            take_profit_2=signal.take_profit_2,
            take_profit_3=signal.take_profit_3,
            entry_time=entry_time
        )
        self.open_positions.append(pos)
        logger.info(f"Position created: {pos.side} {pos.size:.6f} {pos.symbol} @ {pos.entry_price:.2f}")
        return pos

    def update_position_pnl(self, position: Position, current_price: float):
        """Update position P&L and trailing stop."""
        if position.status != 'open':
            return

        if position.side == 'long':
            position.pnl = (current_price - position.entry_price) / position.entry_price * position.size * position.entry_price
        else:
            position.pnl = (position.entry_price - current_price) / position.entry_price * position.size * position.entry_price

        # Check for breakeven stop
        risk = abs(position.entry_price - position.stop_loss)
        if not position.at_breakeven:
            if position.side == 'long' and current_price >= position.entry_price + risk:
                position.stop_loss = position.entry_price
                position.at_breakeven = True
                logger.info(f"Stop moved to breakeven for {position.symbol}")
            elif position.side == 'short' and current_price <= position.entry_price - risk:
                position.stop_loss = position.entry_price
                position.at_breakeven = True
                logger.info(f"Stop moved to breakeven for {position.symbol}")

    def record_trade_result(self, pnl: float):
        """Record trade result for risk tracking."""
        self.daily_pnl += pnl
        self.weekly_pnl += pnl

        if pnl < 0:
            self.consecutive_losses += 1
            logger.info(f"Loss recorded: ${pnl:.2f}. Consecutive losses: {self.consecutive_losses}")
        else:
            self.consecutive_losses = 0
            logger.info(f"Win recorded: ${pnl:.2f}")

        self.trade_history.append({
            'pnl': pnl,
            'daily_pnl': self.daily_pnl,
            'weekly_pnl': self.weekly_pnl,
            'consecutive_losses': self.consecutive_losses
        })

    def reset_daily(self):
        """Reset daily tracking (call at start of new day)."""
        logger.info(f"Daily reset. Previous daily P&L: ${self.daily_pnl:.2f}")
        self.daily_pnl = 0.0

    def reset_weekly(self):
        """Reset weekly tracking (call at start of new week)."""
        logger.info(f"Weekly reset. Previous weekly P&L: ${self.weekly_pnl:.2f}")
        self.weekly_pnl = 0.0

    def get_stats(self) -> Dict:
        """Get current risk statistics."""
        open_count = len([p for p in self.open_positions if p.status == 'open'])
        total_pnl = sum(p.pnl for p in self.open_positions if p.status == 'open')
        return {
            'daily_pnl': self.daily_pnl,
            'weekly_pnl': self.weekly_pnl,
            'consecutive_losses': self.consecutive_losses,
            'open_positions': open_count,
            'total_unrealized_pnl': total_pnl,
            'total_trades': len(self.trade_history)
        }
