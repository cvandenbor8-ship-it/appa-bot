"""
DoopieCash Paper Trading Engine
Simulates perpetual futures trading on Bybit testnet.
Handles leverage, funding rates, liquidation, and slippage.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os
import logging

logger = logging.getLogger('paper_trading')


class PaperTradingEngine:
    """
    Simulates perpetual futures trading with:
    - Leverage & margin
    - Funding rate payments
    - Liquidation price tracking
    - Slippage simulation
    - P&L calculation
    """
    
    def __init__(self, config):
        self.config = config
        self.balance = config['start_balance']
        self.initial_balance = config['start_balance']
        self.leverage = config.get('initial_leverage', 3)
        
        # Position tracking
        self.positions = []
        self.closed_trades = []
        
        # Daily tracking
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.last_funding_time = None
        self.funding_payments = []
        
        # Performance tracking
        self.peak_balance = self.balance
        self.max_drawdown = 0.0
        self.equity_curve = [{'time': datetime.now(), 'equity': self.balance}]
        
        logger.info(f"Paper Trading Engine initialized: ${self.balance:,.2f} balance, {self.leverage}x leverage")
    
    def calculate_margin(self, entry_price, size):
        """Calculate margin required for position."""
        notional = entry_price * size
        margin = notional / self.leverage
        return margin
    
    def calculate_liquidation_price(self, entry_price, side):
        """
        Calculate liquidation price for isolated margin.
        Simplified: liq = entry * (1 - 1/leverage + maintenance_margin_rate)
        Maintenance margin rate ~0.5% for BTC on Bybit
        """
        maintenance_margin = 0.005
        
        if side == 'long':
            liq_price = entry_price * (1 - (1 / self.leverage) + maintenance_margin)
        else:
            liq_price = entry_price * (1 + (1 / self.leverage) - maintenance_margin)
        
        return liq_price
    
    def calculate_slippage(self, price, side):
        """Simulate slippage on execution."""
        slippage_bps = self.config.get('slippage_bps', 5) / 10000
        
        if side == 'long':
            return price * (1 + slippage_bps)
        else:
            return price * (1 - slippage_bps)
    
    def open_position(self, signal):
        """
        Open a new paper position.
        
        signal = {
            'side': 'long' or 'short',
            'entry_price': float,
            'stop_loss': float,
            'take_profit': float,
            'size': float,  # in BTC
            'confidence': int,
            'reasoning': str
        }
        """
        side = signal['side']
        entry_price = signal['entry_price']
        size = signal['size']
        
        # Apply slippage
        actual_entry = self.calculate_slippage(entry_price, side)
        
        # Calculate margin
        margin = self.calculate_margin(actual_entry, size)
        
        # Check if enough balance
        if margin > self.balance * 0.95:  # Keep 5% buffer
            logger.warning(f"Insufficient margin: need ${margin:,.2f}, have ${self.balance:,.2f}")
            return None
        
        # Calculate liquidation
        liq_price = self.calculate_liquidation_price(actual_entry, side)
        
        # Create position
        position = {
            'id': len(self.positions) + len(self.closed_trades) + 1,
            'side': side,
            'entry_price': actual_entry,
            'entry_time': datetime.now(),
            'size': size,
            'margin': margin,
            'stop_loss': signal['stop_loss'],
            'take_profit': signal['take_profit'],
            'liquidation_price': liq_price,
            'unrealized_pnl': 0.0,
            'funding_paid': 0.0,
            'status': 'open',
            'confidence': signal.get('confidence', 0),
            'reasoning': signal.get('reasoning', ''),
            'tp1_hit': False,
            'tp2_hit': False,
            'tp3_hit': False,
        }
        
        self.positions.append(position)
        self.balance -= margin  # Lock margin
        
        logger.info(f"Opened {side.upper()} position #{position['id']}: "
                    f"Size={size:.6f} BTC @ ${actual_entry:,.2f}, "
                    f"SL=${signal['stop_loss']:,.2f}, TP=${signal['take_profit']:,.2f}, "
                    f"Liq=${liq_price:,.2f}")
        
        return position
    
    def close_position(self, position_id, exit_price, reason='manual'):
        """Close a position and calculate final P&L."""
        for pos in self.positions:
            if pos['id'] == position_id and pos['status'] == 'open':
                # Apply slippage
                if pos['side'] == 'long':
                    actual_exit = self.calculate_slippage(exit_price, 'short')
                    pnl = (actual_exit - pos['entry_price']) * pos['size']
                else:
                    actual_exit = self.calculate_slippage(exit_price, 'long')
                    pnl = (pos['entry_price'] - actual_exit) * pos['size']
                
                # Subtract funding
                pnl -= pos['funding_paid']
                
                # Update position
                pos['exit_price'] = actual_exit
                pos['exit_time'] = datetime.now()
                pos['pnl'] = pnl
                pos['exit_reason'] = reason
                pos['status'] = 'closed'
                
                # Return margin + P&L
                self.balance += pos['margin'] + pnl
                
                # Track
                self.closed_trades.append(pos)
                self.daily_pnl += pnl
                self.daily_trades += 1
                
                # Update equity curve
                self.equity_curve.append({
                    'time': datetime.now(),
                    'equity': self.balance
                })
                
                # Update drawdown
                if self.balance > self.peak_balance:
                    self.peak_balance = self.balance
                dd = (self.peak_balance - self.balance) / self.peak_balance
                if dd > self.max_drawdown:
                    self.max_drawdown = dd
                
                logger.info(f"Closed position #{position_id}: {reason}, "
                          f"P&L=${pnl:+,.2f}, Balance=${self.balance:,.2f}")
                
                self.positions.remove(pos)
                return pos
        
        logger.warning(f"Position #{position_id} not found or already closed")
        return None
    
    def update_position(self, position_id, current_price):
        """Update unrealized P&L and check stop/take profit."""
        for pos in self.positions:
            if pos['id'] == position_id and pos['status'] == 'open':
                # Calculate unrealized P&L
                if pos['side'] == 'long':
                    pos['unrealized_pnl'] = (current_price - pos['entry_price']) * pos['size']
                else:
                    pos['unrealized_pnl'] = (pos['entry_price'] - current_price) * pos['size']
                
                # Check stop loss
                if pos['side'] == 'long' and current_price <= pos['stop_loss']:
                    self.close_position(pos['id'], pos['stop_loss'], 'stop_loss')
                    return 'closed'
                elif pos['side'] == 'short' and current_price >= pos['stop_loss']:
                    self.close_position(pos['id'], pos['stop_loss'], 'stop_loss')
                    return 'closed'
                
                # Check take profit
                if pos['side'] == 'long' and current_price >= pos['take_profit']:
                    self.close_position(pos['id'], pos['take_profit'], 'take_profit')
                    return 'closed'
                elif pos['side'] == 'short' and current_price <= pos['take_profit']:
                    self.close_position(pos['id'], pos['take_profit'], 'take_profit')
                    return 'closed'
                
                # Check liquidation
                if pos['side'] == 'long' and current_price <= pos['liquidation_price']:
                    self.close_position(pos['id'], pos['liquidation_price'], 'liquidation')
                    return 'liquidated'
                elif pos['side'] == 'short' and current_price >= pos['liquidation_price']:
                    self.close_position(pos['id'], pos['liquidation_price'], 'liquidation')
                    return 'liquidated'
                
                return 'open'
        
        return 'not_found'
    
    def apply_funding(self, current_price, funding_rate):
        """Apply funding rate payment to open positions."""
        now = datetime.now()
        
        # Check if 8 hours have passed
        if self.last_funding_time and (now - self.last_funding_time).total_seconds() < 8 * 3600:
            return
        
        for pos in self.positions:
            if pos['status'] == 'open':
                # Funding = position_value * funding_rate
                position_value = pos['entry_price'] * pos['size']
                funding = position_value * funding_rate
                
                # Longs pay if rate > 0, shorts receive
                if pos['side'] == 'long':
                    pos['funding_paid'] += funding
                    self.balance -= funding
                else:
                    pos['funding_paid'] -= funding
                    self.balance += funding
                
                self.funding_payments.append({
                    'time': now,
                    'position_id': pos['id'],
                    'rate': funding_rate,
                    'amount': funding if pos['side'] == 'long' else -funding
                })
        
        self.last_funding_time = now
        logger.info(f"Applied funding rate: {funding_rate:.6f}")
    
    def check_risk_limits(self):
        """Check if risk limits are breached."""
        max_daily_loss = self.config.get('max_daily_loss', 0.03)
        max_drawdown = self.config.get('max_drawdown', 0.10)
        
        # Daily loss limit
        daily_loss_pct = abs(self.daily_pnl) / self.initial_balance
        if self.daily_pnl < 0 and daily_loss_pct >= max_daily_loss:
            logger.warning(f"DAILY LOSS LIMIT HIT: {daily_loss_pct:.2%} >= {max_daily_loss:.2%}")
            return 'daily_loss_limit'
        
        # Max drawdown
        if self.max_drawdown >= max_drawdown:
            logger.warning(f"MAX DRAWDOWN LIMIT HIT: {self.max_drawdown:.2%} >= {max_drawdown:.2%}")
            return 'max_drawdown_limit'
        
        return 'ok'
    
    def reset_daily(self):
        """Reset daily tracking."""
        self.daily_pnl = 0.0
        self.daily_trades = 0
        logger.info("Daily counters reset")
    
    def get_status(self):
        """Get current portfolio status."""
        total_unrealized = sum(p['unrealized_pnl'] for p in self.positions if p['status'] == 'open')
        equity = self.balance + total_unrealized
        
        return {
            'balance': self.balance,
            'equity': equity,
            'unrealized_pnl': total_unrealized,
            'open_positions': len([p for p in self.positions if p['status'] == 'open']),
            'daily_pnl': self.daily_pnl,
            'daily_trades': self.daily_trades,
            'total_trades': len(self.closed_trades),
            'win_rate': self._calculate_win_rate(),
            'profit_factor': self._calculate_profit_factor(),
            'max_drawdown': self.max_drawdown,
            'peak_balance': self.peak_balance,
            'leverage': self.leverage,
        }
    
    def _calculate_win_rate(self):
        """Calculate win rate from closed trades."""
        if not self.closed_trades:
            return 0.0
        wins = len([t for t in self.closed_trades if t.get('pnl', 0) > 0])
        return wins / len(self.closed_trades) * 100
    
    def _calculate_profit_factor(self):
        """Calculate profit factor."""
        if not self.closed_trades:
            return 0.0
        gross_profit = sum(t['pnl'] for t in self.closed_trades if t.get('pnl', 0) > 0)
        gross_loss = abs(sum(t['pnl'] for t in self.closed_trades if t.get('pnl', 0) < 0))
        return gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    def print_status(self):
        """Print formatted status."""
        status = self.get_status()
        
        print("\n" + "="*60)
        print("PAPER TRADING STATUS")
        print("="*60)
        print(f"  Balance:        ${status['balance']:>12,.2f}")
        print(f"  Equity:         ${status['equity']:>12,.2f}")
        print(f"  Unrealized P&L: ${status['unrealized_pnl']:>12,.2f}")
        print(f"  Open Positions: {status['open_positions']:>12}")
        print(f"  Daily P&L:      ${status['daily_pnl']:>12,.2f}")
        print(f"  Total Trades:   {status['total_trades']:>12}")
        print(f"  Win Rate:       {status['win_rate']:>11.1f}%")
        print(f"  Profit Factor:  {status['profit_factor']:>12.2f}")
        print(f"  Max Drawdown:   {status['max_drawdown']:>11.2%}")
        print(f"  Leverage:       {status['leverage']:>11}x")
        print("="*60)
        
        # Show open positions
        if self.positions:
            print("\nOPEN POSITIONS:")
            print("-"*60)
            for pos in self.positions:
                if pos['status'] == 'open':
                    pnl_emoji = "🟢" if pos['unrealized_pnl'] >= 0 else "🔴"
                    print(f"  #{pos['id']} {pos['side'].upper():5} | "
                          f"Entry=${pos['entry_price']:,.2f} | "
                          f"P&L={pnl_emoji} ${pos['unrealized_pnl']:+,.2f}")
        
        print()
    
    def export_journal(self, filepath):
        """Export trade journal to CSV."""
        if not self.closed_trades:
            logger.info("No trades to export")
            return
        
        records = []
        for t in self.closed_trades:
            records.append({
                'id': t['id'],
                'side': t['side'],
                'entry_price': t['entry_price'],
                'exit_price': t.get('exit_price', 0),
                'size': t['size'],
                'entry_time': t['entry_time'],
                'exit_time': t.get('exit_time', ''),
                'pnl': t.get('pnl', 0),
                'funding_paid': t.get('funding_paid', 0),
                'exit_reason': t.get('exit_reason', ''),
                'confidence': t.get('confidence', 0),
                'reasoning': t.get('reasoning', ''),
            })
        
        df = pd.DataFrame(records)
        df.to_csv(filepath, index=False)
        logger.info(f"Exported {len(records)} trades to {filepath}")
    
    def export_equity_curve(self, filepath):
        """Export equity curve to CSV."""
        df = pd.DataFrame(self.equity_curve)
        df.to_csv(filepath, index=False)
        logger.info(f"Exported equity curve to {filepath}")
