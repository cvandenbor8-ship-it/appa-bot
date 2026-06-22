"""
Backtester - Validates strategy on historical data.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass

from ..core.indicators import IndicatorCalculator
from ..core.market_structure import MarketStructureAnalyzer
from ..core.signal_engine import SignalEngine, SignalType


@dataclass
class BacktestTrade:
    """Record of a backtested trade."""
    entry_price: float
    exit_price: float
    side: str
    pnl: float
    pnl_pct: float
    r_multiple: float
    bars_held: int
    exit_reason: str


class Backtester:
    """Simple backtester for strategy validation."""

    def __init__(self, config: dict):
        self.config = config
        self.signal_engine = SignalEngine(config['strategy'])

    def run(self, htf_data: pd.DataFrame, mtf_data: pd.DataFrame,
            ltf_data: pd.DataFrame, initial_balance: float = 10000,
            risk_per_trade: float = 0.01) -> Dict:
        """Run backtest on historical data.

        Args:
            htf_data: Higher timeframe OHLCV
            mtf_data: Medium timeframe OHLCV
            ltf_data: Lower timeframe OHLCV
            initial_balance: Starting balance
            risk_per_trade: Risk per trade as decimal

        Returns:
            Dict with backtest results
        """
        balance = initial_balance
        peak_balance = initial_balance
        trades: List[BacktestTrade] = []
        equity_curve = [initial_balance]

        # Calculate indicators on all timeframes
        htf_ind = IndicatorCalculator.calculate_all(htf_data, self.config['strategy'])
        mtf_ind = IndicatorCalculator.calculate_all(mtf_data, self.config['strategy'])
        ltf_ind = IndicatorCalculator.calculate_all(ltf_data, self.config['strategy'])

        # Walk through the lower timeframe
        min_bars = 200
        for i in range(min_bars, len(ltf_ind)):
            # Get rolling windows
            htf_window = htf_ind.iloc[max(0, i - 200):i]
            mtf_window = mtf_ind.iloc[max(0, i - 100):i]
            ltf_window = ltf_ind.iloc[max(0, i - 50):i + 1]

            if len(htf_window) < 50 or len(mtf_window) < 50 or len(ltf_window) < 20:
                equity_curve.append(balance)
                continue

            # Get signal
            signal = self.signal_engine.analyze(htf_window, mtf_window, ltf_window)

            if signal.signal != SignalType.NONE:
                # Simulate trade execution
                trade = self._simulate_trade(
                    signal, ltf_ind.iloc[i + 1:min(i + 50, len(ltf_ind))],
                    balance, risk_per_trade
                )

                if trade:
                    trades.append(trade)
                    balance += trade.pnl
                    peak_balance = max(peak_balance, balance)

            equity_curve.append(balance)

        # Calculate metrics
        return self._calculate_metrics(trades, equity_curve, initial_balance)

    def _simulate_trade(self, signal, future_data: pd.DataFrame,
                        balance: float, risk_pct: float) -> Optional[BacktestTrade]:
        """Simulate a single trade."""
        if future_data.empty:
            return None

        entry = signal.entry_price
        stop = signal.stop_loss
        tp1 = signal.take_profit_1
        risk = abs(entry - stop)

        if risk <= 0:
            return None

        # Calculate position size
        risk_amount = balance * risk_pct
        size = risk_amount / risk

        # Check subsequent candles for outcome
        exit_price = None
        exit_reason = "timeout"
        bars_held = 0

        for idx, candle in future_data.iterrows():
            bars_held += 1

            if signal.signal == SignalType.LONG:
                # Check stop loss first (worst case)
                if candle['low'] <= stop:
                    exit_price = stop
                    exit_reason = "stop_loss"
                    break
                # Check take profit
                if candle['high'] >= tp1:
                    exit_price = tp1
                    exit_reason = "take_profit"
                    break
            else:  # SHORT
                if candle['high'] >= stop:
                    exit_price = stop
                    exit_reason = "stop_loss"
                    break
                if candle['low'] <= tp1:
                    exit_price = tp1
                    exit_reason = "take_profit"
                    break

        if exit_price is None:
            # Exit at last candle's close
            exit_price = future_data['close'].iloc[-1]
            exit_reason = "timeout"

        # Calculate P&L
        if signal.signal == SignalType.LONG:
            pnl_pct = (exit_price - entry) / entry
        else:
            pnl_pct = (entry - exit_price) / entry

        pnl = pnl_pct * size * entry
        r_multiple = pnl_pct * entry / risk if risk > 0 else 0

        return BacktestTrade(
            entry_price=entry,
            exit_price=exit_price,
            side='long' if signal.signal == SignalType.LONG else 'short',
            pnl=pnl,
            pnl_pct=pnl_pct,
            r_multiple=r_multiple,
            bars_held=bars_held,
            exit_reason=exit_reason
        )

    def _calculate_metrics(self, trades: List[BacktestTrade],
                           equity_curve: List[float],
                           initial_balance: float) -> Dict:
        """Calculate comprehensive backtest metrics."""
        if not trades:
            return {
                'error': 'No trades generated',
                'total_trades': 0,
                'final_balance': initial_balance,
                'return_pct': 0
            }

        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl <= 0]

        # Win rate
        win_rate = len(wins) / len(trades)

        # Average R-multiple
        avg_r = np.mean([t.r_multiple for t in trades])

        # Profit factor
        gross_profit = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        # Expectancy
        expectancy = (win_rate * np.mean([t.pnl for t in wins]) +
                     (1 - win_rate) * np.mean([t.pnl for t in losses])) if trades else 0

        # Max drawdown
        peak = initial_balance
        max_dd = 0
        for eq in equity_curve:
            peak = max(peak, eq)
            dd = (peak - eq) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)

        # Sharpe ratio (simplified)
        returns = [t.pnl_pct for t in trades]
        if len(returns) > 1:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
        else:
            sharpe = 0

        # Risk of ruin (simplified formula)
        if win_rate > 0 and avg_r > 0:
            risk_of_ruin = ((1 - win_rate) / win_rate) ** (10 / abs(avg_r)) if avg_r != 0 else 1
        else:
            risk_of_ruin = 1.0

        # Exit reason breakdown
        exit_reasons = {}
        for t in trades:
            exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1

        final_balance = equity_curve[-1] if equity_curve else initial_balance

        return {
            'total_trades': len(trades),
            'wins': len(wins),
            'losses': len(losses),
            'win_rate': win_rate,
            'avg_r': avg_r,
            'profit_factor': profit_factor,
            'expectancy': expectancy,
            'max_drawdown': max_dd,
            'sharpe_ratio': sharpe,
            'risk_of_ruin': risk_of_ruin,
            'final_balance': final_balance,
            'return_pct': (final_balance - initial_balance) / initial_balance * 100,
            'avg_win': np.mean([t.pnl for t in wins]) if wins else 0,
            'avg_loss': np.mean([t.pnl for t in losses]) if losses else 0,
            'best_trade': max(t.pnl for t in trades),
            'worst_trade': min(t.pnl for t in trades),
            'avg_bars_held': np.mean([t.bars_held for t in trades]),
            'exit_reasons': exit_reasons,
            'trades': trades
        }

    def walk_forward(self, data: pd.DataFrame, n_splits: int = 5,
                     train_pct: float = 0.7) -> List[Dict]:
        """Walk-forward analysis to test parameter stability.

        Args:
            data: Full historical dataset
            n_splits: Number of walk-forward splits
            train_pct: Percentage of data for training

        Returns:
            List of results for each split
        """
        results = []
        split_size = len(data) // n_splits

        for i in range(n_splits):
            start = i * split_size
            end = min(start + split_size, len(data))

            split_data = data.iloc[start:end]
            train_end = int(len(split_data) * train_pct)

            train_data = split_data.iloc[:train_end]
            test_data = split_data.iloc[train_end:]

            # Run backtest on test data
            result = self.run(
                train_data, train_data, test_data,
                initial_balance=10000
            )
            result['split'] = i + 1
            results.append(result)

        return results
