"""
Telegram Notification Module
Sends alerts for trades, PnL changes, and position events.
Only sends meaningful updates — no spam.
"""

import requests
import time
from datetime import datetime


class TelegramNotifier:
    def __init__(self, bot_token, chat_id):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.base_url = f"https://api.telegram.org/bot{bot_token}"
        self.last_pnl = 0
        self.last_balance = 0
        self.pnl_threshold = 50  # Send update every $50 PnL change
    
    def send(self, message):
        """Send message to Telegram."""
        try:
            url = f"{self.base_url}/sendMessage"
            payload = {
                "chat_id": self.chat_id,
                "text": message,
                "parse_mode": "HTML"
            }
            r = requests.post(url, data=payload, timeout=10)
            return r.status_code == 200
        except Exception as e:
            print(f"Telegram error: {e}")
            return False
    
    def on_trade_open(self, position):
        """Notify when position opens."""
        emoji = "🟢" if position["side"] == "long" else "🔴"
        name = position.get("name", position.get("symbol", ""))
        msg = (
            f"{emoji} <b>{name} POSITION OPENED</b>\n\n"
            f"Side: {position['side'].upper()}\n"
            f"Entry: ${position['entry_price']:,.2f}\n"
            f"Size: {position['size']:.6f}\n"
            f"Stop Loss: ${position['stop_loss']:,.2f}\n"
            f"Take Profit: ${position['take_profit']:,.2f}\n"
            f"Leverage: 3x\n\n"
            f"💬 {position.get('reasoning', '')}"
        )
        self.send(msg)
    
    def on_trade_close(self, position):
        """Notify when position closes."""
        pnl = position.get("pnl", 0)
        emoji = "💰" if pnl > 0 else "💔"
        name = position.get("name", position.get("symbol", ""))
        reason = position.get("exit_reason", "unknown")
        
        msg = (
            f"{emoji} <b>{name} POSITION CLOSED</b>\n\n"
            f"Side: {position['side'].upper()}\n"
            f"Entry: ${position['entry_price']:,.2f}\n"
            f"Exit: ${position.get('exit_price', 0):,.2f}\n"
            f"P&L: <b>${pnl:+,.2f}</b>\n"
            f"Reason: {reason}\n"
            f"Duration: {self._duration(position)}"
        )
        self.send(msg)
    
    def on_pnl_change(self, current_balance, unrealized_pnl):
        """Notify on significant PnL changes."""
        total_change = current_balance - 10000 + unrealized_pnl
        
        if abs(total_change - self.last_pnl) >= self.pnl_threshold:
            if abs(total_change) > 10:  # Only if meaningful
                emoji = "📈" if total_change > 0 else "📉"
                msg = (
                    f"{emoji} <b>PnL UPDATE</b>\n\n"
                    f"Balance: ${current_balance:,.2f}\n"
                    f"Unrealized: ${unrealized_pnl:+,.2f}\n"
                    f"Total P&L: <b>${total_change:+,.2f}</b>"
                )
                self.send(msg)
                self.last_pnl = total_change
    
    def on_status(self, status):
        """Send daily status summary."""
        msg = (
            f"📊 <b>DAILY STATUS</b>\n\n"
            f"Balance: ${status['balance']:,.2f}\n"
            f"Equity: ${status['equity']:,.2f}\n"
            f"Trades: {status['total_trades']}\n"
            f"Win Rate: {status['win_rate']:.1f}%\n"
            f"Max DD: {status['max_drawdown']:.2f}%\n"
            f"Daily P&L: ${status['daily_pnl']:+,.2f}\n\n"
            f"Analysis: {status['analysis']}"
        )
        self.send(msg)
    
    def on_error(self, error):
        """Notify on errors."""
        msg = f"⚠️ <b>AGENT ERROR</b>\n\n{error}"
        self.send(msg)
    
    def _duration(self, position):
        """Calculate position duration."""
        try:
            entry = position.get("entry_time")
            exit_time = position.get("exit_time")
            if entry and exit_time:
                if isinstance(entry, str):
                    entry = datetime.fromisoformat(entry)
                if isinstance(exit_time, str):
                    exit_time = datetime.fromisoformat(exit_time)
                diff = exit_time - entry
                mins = int(diff.total_seconds() / 60)
                if mins < 60:
                    return f"{mins}m"
                else:
                    return f"{mins // 60}h {mins % 60}m"
        except:
            pass
        return "unknown"
