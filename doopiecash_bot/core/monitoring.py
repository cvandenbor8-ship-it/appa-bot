"""
Monitoring Engine - Tracks performance, alerts, and system health.
"""
import logging
import csv
import os
from datetime import datetime, date
from typing import Dict, List, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TradeRecord:
    """Record of a completed trade."""
    timestamp: str
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    pnl_pct: float
    r_multiple: float
    duration_minutes: float
    exit_reason: str
    signal_confidence: float


class MonitoringEngine:
    """Monitor performance, generate alerts, and track KPIs."""

    def __init__(self, config: dict):
        self.config = config
        self.trade_log: List[TradeRecord] = []
        self.session_start_balance: float = 0.0
        self.peak_balance: float = 0.0
        self.current_balance: float = 0.0
        self.alerts: List[str] = []

        # Ensure log directory exists
        log_dir = os.path.dirname(config['logging']['trade_log'])
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    def log_trade(self, record: TradeRecord):
        """Log a completed trade."""
        self.trade_log.append(record)

        # Append to CSV
        log_file = self.config['logging']['trade_log']
        write_header = not os.path.exists(log_file)

        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    'timestamp', 'symbol', 'side', 'entry_price', 'exit_price',
                    'size', 'pnl', 'pnl_pct', 'r_multiple', 'duration_minutes',
                    'exit_reason', 'signal_confidence'
                ])
            writer.writerow([
                record.timestamp, record.symbol, record.side,
                f"{record.entry_price:.2f}", f"{record.exit_price:.2f}",
                f"{record.size:.6f}", f"{record.pnl:.2f}", f"{record.pnl_pct:.4f}",
                f"{record.r_multiple:.2f}", f"{record.duration_minutes:.1f}",
                record.exit_reason, f"{record.signal_confidence:.0f}"
            ])

        logger.info(
            f"Trade logged: {record.side} {record.symbol} "
            f"P&L: ${record.pnl:.2f} ({record.pnl_pct:.2%}) "
            f"R: {record.r_multiple:.1f}R"
        )

    def calculate_drawdown(self) -> float:
        """Calculate current drawdown from peak."""
        if self.peak_balance <= 0:
            return 0.0
        return (self.peak_balance - self.current_balance) / self.peak_balance

    def update_balance(self, balance: float):
        """Update current balance and peak."""
        self.current_balance = balance
        self.peak_balance = max(self.peak_balance, balance)

    def get_daily_stats(self, target_date: date = None) -> Dict:
        """Get statistics for a specific day."""
        if target_date is None:
            target_date = date.today()

        day_trades = [t for t in self.trade_log
                      if datetime.fromisoformat(t.timestamp).date() == target_date]

        if not day_trades:
            return {'trades': 0, 'pnl': 0, 'win_rate': 0}

        wins = [t for t in day_trades if t.pnl > 0]
        losses = [t for t in day_trades if t.pnl <= 0]

        return {
            'trades': len(day_trades),
            'wins': len(wins),
            'losses': len(losses),
            'win_rate': len(wins) / len(day_trades) if day_trades else 0,
            'pnl': sum(t.pnl for t in day_trades),
            'pnl_pct': sum(t.pnl_pct for t in day_trades),
            'avg_r': sum(t.r_multiple for t in day_trades) / len(day_trades),
            'best_trade': max(t.pnl for t in day_trades),
            'worst_trade': min(t.pnl for t in day_trades),
            'avg_duration': sum(t.duration_minutes for t in day_trades) / len(day_trades)
        }

    def get_weekly_stats(self) -> Dict:
        """Get statistics for the current week."""
        today = date.today()
        week_start = today.fromordinal(today.toordinal() - today.weekday())

        week_trades = [t for t in self.trade_log
                       if datetime.fromisoformat(t.timestamp).date() >= week_start]

        if not week_trades:
            return {'trades': 0, 'pnl': 0, 'win_rate': 0}

        wins = [t for t in week_trades if t.pnl > 0]
        losses = [t for t in week_trades if t.pnl <= 0]

        return {
            'trades': len(week_trades),
            'wins': len(wins),
            'losses': len(losses),
            'win_rate': len(wins) / len(week_trades),
            'pnl': sum(t.pnl for t in week_trades),
            'pnl_pct': sum(t.pnl_pct for t in week_trades),
            'avg_r': sum(t.r_multiple for t in week_trades) / len(week_trades),
            'profit_factor': (
                sum(t.pnl for t in wins) / abs(sum(t.pnl for t in losses))
                if losses else float('inf')
            ),
            'max_drawdown': self.calculate_drawdown()
        }

    def get_all_time_stats(self) -> Dict:
        """Get all-time statistics."""
        if not self.trade_log:
            return {'trades': 0}

        wins = [t for t in self.trade_log if t.pnl > 0]
        losses = [t for t in self.trade_log if t.pnl <= 0]

        # Calculate max drawdown
        peak = self.session_start_balance or 10000
        max_dd = 0
        running = peak
        for t in self.trade_log:
            running += t.pnl
            peak = max(peak, running)
            dd = (peak - running) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)

        total_pnl = sum(t.pnl for t in self.trade_log)

        return {
            'trades': len(self.trade_log),
            'wins': len(wins),
            'losses': len(losses),
            'win_rate': len(wins) / len(self.trade_log),
            'total_pnl': total_pnl,
            'avg_pnl': total_pnl / len(self.trade_log),
            'avg_r': sum(t.r_multiple for t in self.trade_log) / len(self.trade_log),
            'profit_factor': (
                sum(t.pnl for t in wins) / abs(sum(t.pnl for t in losses))
                if losses else float('inf')
            ),
            'max_drawdown': max_dd,
            'best_trade': max(t.pnl for t in self.trade_log),
            'worst_trade': min(t.pnl for t in self.trade_log),
            'avg_duration': sum(t.duration_minutes for t in self.trade_log) / len(self.trade_log)
        }

    def check_alerts(self, risk_stats: Dict) -> List[str]:
        """Check for conditions that require alerts."""
        alerts = []

        # Drawdown alert
        dd = self.calculate_drawdown()
        if dd > 0.05:
            alerts.append(f"⚠️ Drawdown at {dd:.1%} - approaching limit")
        if dd > 0.08:
            alerts.append(f"🚨 CRITICAL: Drawdown at {dd:.1%} - close to circuit breaker")

        # Consecutive losses
        if risk_stats.get('consecutive_losses', 0) >= 2:
            alerts.append(f"⚠️ {risk_stats['consecutive_losses']} consecutive losses")

        # Daily loss limit
        if risk_stats.get('daily_pnl', 0) < 0:
            daily_pct = abs(risk_stats['daily_pnl']) / self.current_balance if self.current_balance > 0 else 0
            if daily_pct > 0.02:
                alerts.append(f"⚠️ Daily loss at {daily_pct:.1%} - approaching 3% limit")

        self.alerts = alerts
        return alerts

    def generate_daily_report(self) -> str:
        """Generate a human-readable daily report."""
        stats = self.get_daily_stats()

        report = f"\n{'='*50}\n"
        report += f"📊 DAILY TRADING REPORT - {date.today()}\n"
        report += f"{'='*50}\n\n"

        report += f"Trades: {stats['trades']}\n"
        report += f"Wins: {stats.get('wins', 0)} | Losses: {stats.get('losses', 0)}\n"
        report += f"Win Rate: {stats.get('win_rate', 0):.1%}\n"
        report += f"P&L: ${stats.get('pnl', 0):.2f}\n"
        report += f"Avg R: {stats.get('avg_r', 0):.1f}R\n"

        if stats['trades'] > 0:
            report += f"Best: ${stats.get('best_trade', 0):.2f}\n"
            report += f"Worst: ${stats.get('worst_trade', 0):.2f}\n"

        report += f"\nAccount: ${self.current_balance:.2f}\n"
        report += f"Drawdown: {self.calculate_drawdown():.1%}\n"

        if self.alerts:
            report += f"\n🚨 ALERTS:\n"
            for alert in self.alerts:
                report += f"  {alert}\n"

        report += f"{'='*50}\n"
        return report
