"""
DoopieCash APA System - Proper Backtest Engine
Based on CONFIRMED strategy components from official course content.

Key Components:
1. APA (Abrupte Prijs Actie) - Abrupt price movements
2. Levels (HTF > LTF)
3. Void detection - gaps where price moved abruptly
4. Price action blocks + confirmation
5. Supply/Demand zones
6. 4 Pillars: Risk/trade, R:R, Winrate, Trade count
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')


class DoopieAPABacktester:
    """
    Backtester for DoopieCash APA (Abrupte Prijs Actie) system.
    
    Strategy Logic:
    1. Identify levels on HTF (swing highs/lows, supply/demand zones)
    2. Detect APA (abrupt price action) - large candles with volume
    3. Identify voids - areas where price moved abruptly
    4. Enter when price returns to fill void at a level
    5. Stop loss beyond structure (price action based)
    6. Take profit minimum 1:3 R:R
    """
    
    def __init__(self, config=None):
        # Default configuration
        self.config = config or {
            # Level detection
            'htf_lookback': 50,           # HTF candles for level detection
            'ltf_lookback': 20,           # LTF candles for level detection
            'level_strength': 3,          # Min touches for a valid level
            'level_proximity_pct': 0.005, # 0.5% proximity to level
            
            # APA detection
            'apa_candle_body_ratio': 0.6, # Body/candle ratio for APA
            'apa_volume_mult': 1.5,       # Volume multiplier for APA
            'apa_atr_mult': 1.5,          # ATR multiplier for candle size
            
            # Void detection
            'void_min_size_pct': 0.01,    # 1% minimum void size
            'void_max_age': 20,           # Max candles for void to be valid
            
            # Entry rules
            'entryConfirmation': True,    # Wait for confirmation candle
            'retest_window': 5,           # Candles to wait for retest
            
            # Risk management
            'risk_per_trade': 0.01,       # 1% risk per trade
            'min_rr': 3.0,                # Minimum 1:3 R:R
            'max_rr': 6.0,                # Maximum R:R target
            'max_positions': 3,           # Max concurrent positions
            
            # Stop loss
            'sl_buffer_pct': 0.002,       # 0.2% buffer beyond structure
            'sl_atr_mult': 1.5,           # ATR multiplier for dynamic SL
            
            # Take profit
            'tp1_rr': 1.5,               # TP1 at 1.5R
            'tp1_close_pct': 0.5,        # Close 50% at TP1
            'tp2_rr': 3.0,               # TP2 at 3R
            'tp2_close_pct': 0.3,        # Close 30% at TP2
            'tp3_rr': 5.0,               # TP3 at 5R (runner)
            'trailing_start_rr': 2.0,    # Start trailing after 2R
            'trailing_step_rr': 0.5,     # Trail by 0.5R
            
            # Filters
            'adx_filter': True,           # Use ADX filter
            'adx_min': 20,               # Minimum ADX for trending
            'volume_filter': True,        # Use volume filter
            'vol_ma_period': 20,          # Volume MA period
        }
        
        self.trades = []
        self.equity_curve = []
        self.open_positions = []
        
    def load_data(self, filepath):
        """Load OHLCV data from CSV."""
        df = pd.read_csv(filepath)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna().sort_values('timestamp').reset_index(drop=True)
        return df
    
    def calculate_indicators(self, df):
        """Calculate all required indicators."""
        # ATR for dynamic stops
        df['tr'] = np.maximum(
            df['high'] - df['low'],
            np.maximum(
                abs(df['high'] - df['close'].shift(1)),
                abs(df['low'] - df['close'].shift(1))
            )
        )
        df['atr'] = df['tr'].rolling(14).mean()
        
        # EMAs
        df['ema_20'] = df['close'].ewm(span=20, adjust=False).mean()
        df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
        df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()
        
        # ADX
        plus_dm = df['high'].diff()
        minus_dm = -df['low'].diff()
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0
        
        tr14 = df['tr'].rolling(14).mean()
        plus_di = 100 * (plus_dm.rolling(14).mean() / tr14)
        minus_di = 100 * (minus_dm.rolling(14).mean() / tr14)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        df['adx'] = dx.rolling(14).mean()
        
        # Volume MA
        df['vol_ma'] = df['volume'].rolling(self.config['vol_ma_period']).mean()
        df['vol_ratio'] = df['volume'] / df['vol_ma']
        
        # Candle body ratio (for APA detection)
        df['body_size'] = abs(df['close'] - df['open'])
        df['candle_range'] = df['high'] - df['low']
        df['body_ratio'] = df['body_size'] / (df['candle_range'] + 1e-10)
        
        # Swing highs/lows for level detection
        df['swing_high'] = df['high'].rolling(5, center=True).max()
        df['swing_low'] = df['low'].rolling(5, center=True).min()
        
        # Price change for void detection
        df['pct_change'] = df['close'].pct_change()
        df['abs_pct_change'] = abs(df['pct_change'])
        
        return df
    
    def detect_levels(self, df, idx, timeframe='htf'):
        """
        Detect key levels (support/resistance, supply/demand).
        HTF levels are prioritized over LTF levels.
        """
        lookback = self.config['htf_lookback'] if timeframe == 'htf' else self.config['ltf_lookback']
        start = max(0, idx - lookback)
        window = df.iloc[start:idx+1]
        
        levels = []
        
        # Find swing highs (resistance/supply)
        for i in range(2, len(window) - 2):
            if (window.iloc[i]['high'] > window.iloc[i-1]['high'] and 
                window.iloc[i]['high'] > window.iloc[i-2]['high'] and
                window.iloc[i]['high'] > window.iloc[i+1]['high'] and
                window.iloc[i]['high'] > window.iloc[i+2]['high']):
                level_price = window.iloc[i]['high']
                # Count touches
                touches = sum(1 for j in range(len(window)) 
                            if abs(window.iloc[j]['high'] - level_price) / level_price < self.config['level_proximity_pct'])
                if touches >= self.config['level_strength']:
                    levels.append({
                        'price': level_price,
                        'type': 'resistance',
                        'strength': touches,
                        'timeframe': timeframe
                    })
        
        # Find swing lows (support/demand)
        for i in range(2, len(window) - 2):
            if (window.iloc[i]['low'] < window.iloc[i-1]['low'] and 
                window.iloc[i]['low'] < window.iloc[i-2]['low'] and
                window.iloc[i]['low'] < window.iloc[i+1]['low'] and
                window.iloc[i]['low'] < window.iloc[i+2]['low']):
                level_price = window.iloc[i]['low']
                touches = sum(1 for j in range(len(window)) 
                            if abs(window.iloc[j]['low'] - level_price) / level_price < self.config['level_proximity_pct'])
                if touches >= self.config['level_strength']:
                    levels.append({
                        'price': level_price,
                        'type': 'support',
                        'strength': touches,
                        'timeframe': timeframe
                    })
        
        # Sort by strength (HTF levels first due to higher timeframe parameter)
        levels.sort(key=lambda x: x['strength'], reverse=True)
        return levels
    
    def detect_apa(self, df, idx):
        """
        Detect APA (Abrupte Prijs Actie) - Abrupt Price Action.
        Large body candles with high volume.
        """
        row = df.iloc[idx]
        
        # Check body ratio
        if row['body_ratio'] < self.config['apa_candle_body_ratio']:
            return None
        
        # Check volume
        if row['vol_ratio'] < self.config['apa_volume_mult']:
            return None
        
        # Check candle size vs ATR
        if row['candle_range'] < row['atr'] * self.config['apa_atr_mult']:
            return None
        
        # Determine direction
        direction = 'long' if row['close'] > row['open'] else 'short'
        
        return {
            'direction': direction,
            'strength': row['body_ratio'] * row['vol_ratio'],
            'price': row['close'],
            'idx': idx
        }
    
    def detect_void(self, df, idx, apa):
        """
        Detect void - area where price moved abruptly.
        Void is the range of the APA candle.
        """
        row = df.iloc[idx]
        
        if apa['direction'] == 'long':
            void_low = row['open']
            void_high = row['close']
        else:
            void_low = row['close']
            void_high = row['open']
        
        void_size = (void_high - void_low) / row['close']
        
        if void_size < self.config['void_min_size_pct']:
            return None
        
        return {
            'low': void_low,
            'high': void_high,
            'size_pct': void_size,
            'direction': apa['direction'],
            'created_at': idx
        }
    
    def check_price_at_level(self, df, idx, levels, apa_direction):
        """
        Check if price is at a valid level.
        Returns the best level for entry.
        """
        row = df.iloc[idx]
        proximity = self.config['level_proximity_pct']
        
        best_level = None
        best_score = 0
        
        for level in levels:
            price = row['close']
            level_price = level['price']
            
            # Check if price is near level
            dist_pct = abs(price - level_price) / level_price
            if dist_pct > proximity:
                continue
            
            # Score based on level type and direction
            score = level['strength']
            if apa_direction == 'long' and level['type'] == 'support':
                score *= 2  # Support for longs
            elif apa_direction == 'short' and level['type'] == 'resistance':
                score *= 2  # Resistance for shorts
            
            # HTF levels score higher
            if level['timeframe'] == 'htf':
                score *= 1.5
            
            if score > best_score:
                best_score = score
                best_level = level
        
        return best_level
    
    def calculate_entry(self, df, idx, apa, level):
        """
        Calculate entry price and stop loss.
        Stop loss is based on price action (beyond structure).
        """
        row = df.iloc[idx]
        atr = row['atr']
        
        if apa['direction'] == 'long':
            # Entry at current price or slightly below
            entry = row['close']
            # Stop loss below the level/structure
            sl = min(level['price'] - atr * self.config['sl_atr_mult'], 
                     row['low'] - row['atr'] * self.config['sl_buffer_pct'])
            # Risk
            risk = entry - sl
        else:
            entry = row['close']
            # Stop loss above the level/structure
            sl = max(level['price'] + atr * self.config['sl_atr_mult'],
                     row['high'] + row['atr'] * self.config['sl_buffer_pct'])
            risk = sl - entry
        
        if risk <= 0:
            return None
        
        return {
            'entry': entry,
            'stop_loss': sl,
            'risk': risk,
            'direction': apa['direction']
        }
    
    def calculate_targets(self, entry_info):
        """
        Calculate take profit targets based on 4 pillars (R:R).
        Minimum 1:3 R:R as per DoopieCash rules.
        """
        risk = entry_info['risk']
        entry = entry_info['entry']
        direction = entry_info['direction']
        
        targets = []
        
        if direction == 'long':
            targets.append({
                'price': entry + risk * self.config['tp1_rr'],
                'close_pct': self.config['tp1_close_pct'],
                'rr': self.config['tp1_rr']
            })
            targets.append({
                'price': entry + risk * self.config['tp2_rr'],
                'close_pct': self.config['tp2_close_pct'],
                'rr': self.config['tp2_rr']
            })
            targets.append({
                'price': entry + risk * self.config['tp3_rr'],
                'close_pct': 0.2,  # Close remaining at TP3
                'rr': self.config['tp3_rr']
            })
        else:
            targets.append({
                'price': entry - risk * self.config['tp1_rr'],
                'close_pct': self.config['tp1_close_pct'],
                'rr': self.config['tp1_rr']
            })
            targets.append({
                'price': entry - risk * self.config['tp2_rr'],
                'close_pct': self.config['tp2_close_pct'],
                'rr': self.config['tp2_rr']
            })
            targets.append({
                'price': entry - risk * self.config['tp3_rr'],
                'close_pct': 0.2,
                'rr': self.config['tp3_rr']
            })
        
        return targets
    
    def hasConfirmation(self, df, idx, apa):
        """
        Check for confirmation candle after APA.
        Confirmation = rejection or continuation pattern.
        """
        if idx + 1 >= len(df):
            return False
        
        next_row = df.iloc[idx + 1]
        current_row = df.iloc[idx]
        
        if apa['direction'] == 'long':
            # Confirmation: price holds above APA low and closes bullish
            return (next_row['low'] > current_row['low'] and 
                    next_row['close'] > next_row['open'])
        else:
            # Confirmation: price holds below APA high and closes bearish
            return (next_row['high'] < current_row['high'] and 
                    next_row['close'] < next_row['open'])
    
    def run_backtest(self, df, start_balance=10000):
        """
        Run the complete backtest.
        """
        df = self.calculate_indicators(df)
        
        balance = start_balance
        equity = start_balance
        trades = []
        open_positions = []
        equity_curve = []
        
        # Track voids for retest
        active_voids = []
        
        for idx in range(max(50, self.config['htf_lookback']), len(df)):
            row = df.iloc[idx]
            
            # Skip if not enough data
            if pd.isna(row['atr']) or row['atr'] == 0:
                continue
            
            # 1. Detect APA
            apa = self.detect_apa(df, idx)
            
            # 2. If APA detected, create void and look for levels
            if apa:
                void = self.detect_void(df, idx, apa)
                if void:
                    active_voids.append(void)
                    
                    # Detect levels
                    htf_levels = self.detect_levels(df, idx, 'htf')
                    ltf_levels = self.detect_levels(df, idx, 'ltf')
                    all_levels = htf_levels + ltf_levels
                    
                    # Check if price is at a level
                    level = self.check_price_at_level(df, idx, all_levels, apa['direction'])
                    
                    if level:
                        # Check confirmation
                        if self.config['entryConfirmation']:
                            if not self.hasConfirmation(df, idx, apa):
                                continue
                        
                        # Check ADX filter
                        if self.config['adx_filter'] and not pd.isna(row['adx']):
                            if row['adx'] < self.config['adx_min']:
                                continue
                        
                        # Check volume filter
                        if self.config['volume_filter']:
                            if row['vol_ratio'] < 1.0:
                                continue
                        
                        # Check if already at max positions
                        if len(open_positions) >= self.config['max_positions']:
                            continue
                        
                        # Calculate entry
                        entry_info = self.calculate_entry(df, idx, apa, level)
                        if not entry_info:
                            continue
                        
                        # Calculate targets
                        targets = self.calculate_targets(entry_info)
                        
                        # Check minimum R:R
                        if targets[-1]['rr'] < self.config['min_rr']:
                            continue
                        
                        # Calculate position size
                        risk_amount = balance * self.config['risk_per_trade']
                        position_size = risk_amount / entry_info['risk']
                        
                        # Create trade
                        trade = {
                            'entry_idx': idx,
                            'entry_time': row['timestamp'],
                            'entry_price': entry_info['entry'],
                            'stop_loss': entry_info['stop_loss'],
                            'direction': entry_info['direction'],
                            'size': position_size,
                            'risk': risk_amount,
                            'targets': targets,
                            'current_target_idx': 0,
                            'partial_closed': False,
                            'remaining_size': position_size,
                            'pnl': 0,
                            'status': 'open'
                        }
                        
                        open_positions.append(trade)
            
            # 3. Manage open positions
            closed_positions = []
            for pos in open_positions:
                if pos['status'] != 'open':
                    continue
                
                # Check stop loss
                if pos['direction'] == 'long':
                    if row['low'] <= pos['stop_loss']:
                        # Hit stop loss
                        pnl = (pos['stop_loss'] - pos['entry_price']) * pos['remaining_size']
                        pos['pnl'] += pnl
                        pos['status'] = 'closed'
                        pos['exit_idx'] = idx
                        pos['exit_time'] = row['timestamp']
                        pos['exit_price'] = pos['stop_loss']
                        pos['exit_reason'] = 'stop_loss'
                        balance += pos['pnl']
                        trades.append(pos)
                        closed_positions.append(pos)
                        continue
                    
                    # Check take profit levels
                    while pos['current_target_idx'] < len(pos['targets']):
                        target = pos['targets'][pos['current_target_idx']]
                        if row['high'] >= target['price']:
                            # Hit TP
                            close_size = pos['remaining_size'] * target['close_pct']
                            pnl = (target['price'] - pos['entry_price']) * close_size
                            pos['pnl'] += pnl
                            pos['remaining_size'] -= close_size
                            balance += pnl
                            pos['current_target_idx'] += 1
                            
                            # Move stop to breakeven after TP1
                            if pos['current_target_idx'] == 1:
                                pos['stop_loss'] = pos['entry_price']
                        else:
                            break
                    
                    # Trailing stop
                    if pos['current_target_idx'] >= 1:
                        current_rr = (row['high'] - pos['entry_price']) / (pos['entry_price'] - pos['stop_loss'])
                        if current_rr >= self.config['trailing_start_rr']:
                            new_sl = row['high'] - pos['risk'] * self.config['trailing_step_rr']
                            pos['stop_loss'] = max(pos['stop_loss'], new_sl)
                    
                    # Check if fully closed
                    if pos['remaining_size'] <= 0:
                        pos['status'] = 'closed'
                        pos['exit_idx'] = idx
                        pos['exit_time'] = row['timestamp']
                        pos['exit_price'] = row['close']
                        pos['exit_reason'] = 'target_hit'
                        trades.append(pos)
                        closed_positions.append(pos)
                
                else:  # Short
                    if row['high'] >= pos['stop_loss']:
                        pnl = (pos['entry_price'] - pos['stop_loss']) * pos['remaining_size']
                        pos['pnl'] += pnl
                        pos['status'] = 'closed'
                        pos['exit_idx'] = idx
                        pos['exit_time'] = row['timestamp']
                        pos['exit_price'] = pos['stop_loss']
                        pos['exit_reason'] = 'stop_loss'
                        balance += pos['pnl']
                        trades.append(pos)
                        closed_positions.append(pos)
                        continue
                    
                    while pos['current_target_idx'] < len(pos['targets']):
                        target = pos['targets'][pos['current_target_idx']]
                        if row['low'] <= target['price']:
                            close_size = pos['remaining_size'] * target['close_pct']
                            pnl = (pos['entry_price'] - target['price']) * close_size
                            pos['pnl'] += pnl
                            pos['remaining_size'] -= close_size
                            balance += pnl
                            pos['current_target_idx'] += 1
                            
                            if pos['current_target_idx'] == 1:
                                pos['stop_loss'] = pos['entry_price']
                        else:
                            break
                    
                    if pos['current_target_idx'] >= 1:
                        current_rr = (pos['entry_price'] - row['low']) / (pos['stop_loss'] - pos['entry_price'])
                        if current_rr >= self.config['trailing_start_rr']:
                            new_sl = row['low'] + pos['risk'] * self.config['trailing_step_rr']
                            pos['stop_loss'] = min(pos['stop_loss'], new_sl)
                    
                    if pos['remaining_size'] <= 0:
                        pos['status'] = 'closed'
                        pos['exit_idx'] = idx
                        pos['exit_time'] = row['timestamp']
                        pos['exit_price'] = row['close']
                        pos['exit_reason'] = 'target_hit'
                        trades.append(pos)
                        closed_positions.append(pos)
            
            # Remove closed positions
            open_positions = [p for p in open_positions if p['status'] == 'open']
            
            # Clean old voids
            active_voids = [v for v in active_voids if idx - v['created_at'] < self.config['void_max_age']]
            
            # Record equity
            unrealized_pnl = sum(
                (row['close'] - p['entry_price']) * p['remaining_size'] if p['direction'] == 'long'
                else (p['entry_price'] - row['close']) * p['remaining_size']
                for p in open_positions
            )
            equity = balance + unrealized_pnl
            equity_curve.append({
                'idx': idx,
                'timestamp': row['timestamp'],
                'equity': equity,
                'balance': balance
            })
        
        self.trades = trades
        self.equity_curve = equity_curve
        return trades, equity_curve
    
    def calculate_metrics(self):
        """Calculate comprehensive performance metrics."""
        if not self.trades:
            return {}
        
        trades_df = pd.DataFrame(self.trades)
        
        # Basic metrics
        total_trades = len(trades_df)
        winning_trades = len(trades_df[trades_df['pnl'] > 0])
        losing_trades = len(trades_df[trades_df['pnl'] < 0])
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # Profit metrics
        total_pnl = trades_df['pnl'].sum()
        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if losing_trades > 0 else 0
        
        # Profit factor
        gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
        gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        # R multiple
        trades_df['r_multiple'] = trades_df['pnl'] / trades_df['risk']
        avg_r_multiple = trades_df['r_multiple'].mean()
        
        # Risk of ruin (simplified)
        if win_rate > 0 and avg_loss < 0:
            rr = (1 - win_rate) / win_rate
            risk_of_ruin = rr ** (100 / abs(avg_r_multiple)) if avg_r_multiple != 0 else 1
        else:
            risk_of_ruin = 0
        
        # Drawdown
        if self.equity_curve:
            equity_values = [e['equity'] for e in self.equity_curve]
            peak = equity_values[0]
            max_dd = 0
            for eq in equity_values:
                if eq > peak:
                    peak = eq
                dd = (peak - eq) / peak
                if dd > max_dd:
                    max_dd = dd
        else:
            max_dd = 0
        
        # Sharpe ratio (simplified)
        if len(trades_df) > 1:
            returns = trades_df['pnl'] / trades_df['risk']
            sharpe = returns.mean() / returns.std() if returns.std() > 0 else 0
        else:
            sharpe = 0
        
        # Trade frequency
        if len(trades_df) > 1:
            time_span = (trades_df['entry_time'].max() - trades_df['entry_time'].min()).days
            trades_per_day = total_trades / max(time_span, 1)
        else:
            trades_per_day = 0
        
        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': round(win_rate * 100, 2),
            'total_pnl': round(total_pnl, 2),
            'avg_pnl': round(total_pnl / total_trades, 2),
            'avg_win': round(avg_win, 2),
            'avg_loss': round(avg_loss, 2),
            'profit_factor': round(profit_factor, 2),
            'avg_r_multiple': round(avg_r_multiple, 2),
            'risk_of_ruin': round(risk_of_ruin * 100, 2),
            'max_drawdown': round(max_dd * 100, 2),
            'sharpe_ratio': round(sharpe, 2),
            'trades_per_day': round(trades_per_day, 2),
            'start_balance': 10000,
            'end_balance': round(10000 + total_pnl, 2),
            'return_pct': round((total_pnl / 10000) * 100, 2)
        }
    
    def print_report(self):
        """Print comprehensive backtest report."""
        metrics = self.calculate_metrics()
        
        if not metrics:
            print("No trades to report.")
            return
        
        print("\n" + "="*60)
        print("DOOPIECASH APA SYSTEM - BACKTEST REPORT")
        print("="*60)
        
        print(f"\n{'METRICS':^60}")
        print("-"*60)
        print(f"{'Total Trades:':<30} {metrics['total_trades']}")
        print(f"{'Winning Trades:':<30} {metrics['winning_trades']}")
        print(f"{'Losing Trades:':<30} {metrics['losing_trades']}")
        print(f"{'Win Rate:':<30} {metrics['win_rate']}%")
        
        print(f"\n{'PROFIT METRICS':^60}")
        print("-"*60)
        print(f"{'Starting Balance:':<30} ${metrics['start_balance']:,.2f}")
        print(f"{'Ending Balance:':<30} ${metrics['end_balance']:,.2f}")
        print(f"{'Total P&L:':<30} ${metrics['total_pnl']:,.2f}")
        print(f"{'Return:':<30} {metrics['return_pct']}%")
        print(f"{'Average P&L per Trade:':<30} ${metrics['avg_pnl']:,.2f}")
        print(f"{'Average Win:':<30} ${metrics['avg_win']:,.2f}")
        print(f"{'Average Loss:':<30} ${metrics['avg_loss']:,.2f}")
        
        print(f"\n{'RISK METRICS':^60}")
        print("-"*60)
        print(f"{'Profit Factor:':<30} {metrics['profit_factor']}")
        print(f"{'Average R Multiple:':<30} {metrics['avg_r_multiple']}R")
        print(f"{'Risk of Ruin:':<30} {metrics['risk_of_ruin']}%")
        print(f"{'Max Drawdown:':<30} {metrics['max_drawdown']}%")
        print(f"{'Sharpe Ratio:':<30} {metrics['sharpe_ratio']}")
        
        print(f"\n{'ACTIVITY':^60}")
        print("-"*60)
        print(f"{'Trades per Day:':<30} {metrics['trades_per_day']}")
        
        # Exit reasons
        if self.trades:
            exit_reasons = {}
            for t in self.trades:
                reason = t.get('exit_reason', 'unknown')
                exit_reasons[reason] = exit_reasons.get(reason, 0) + 1
            
            print(f"\n{'EXIT REASONS':^60}")
            print("-"*60)
            for reason, count in exit_reasons.items():
                print(f"  {reason:<28} {count} ({count/metrics['total_trades']*100:.1f}%)")
        
        print("\n" + "="*60)
        
        return metrics


def run_parameter_sweep(data_path, output_path='/tmp/doopie_sweep_results.json'):
    """
    Run parameter sweep to find optimal settings.
    Tests different combinations of key parameters.
    """
    base_config = {
        'htf_lookback': 50,
        'ltf_lookback': 20,
        'level_strength': 3,
        'level_proximity_pct': 0.005,
        'apa_candle_body_ratio': 0.6,
        'apa_volume_mult': 1.5,
        'apa_atr_mult': 1.5,
        'void_min_size_pct': 0.01,
        'void_max_age': 20,
        'entryConfirmation': True,
        'retest_window': 5,
        'risk_per_trade': 0.01,
        'min_rr': 3.0,
        'max_rr': 6.0,
        'max_positions': 3,
        'sl_buffer_pct': 0.002,
        'sl_atr_mult': 1.5,
        'tp1_rr': 1.5,
        'tp1_close_pct': 0.5,
        'tp2_rr': 3.0,
        'tp2_close_pct': 0.3,
        'tp3_rr': 5.0,
        'trailing_start_rr': 2.0,
        'trailing_step_rr': 0.5,
        'adx_filter': True,
        'adx_min': 20,
        'volume_filter': True,
        'vol_ma_period': 20,
    }
    
    # Parameters to sweep
    sweep_params = {
        'risk_per_trade': [0.005, 0.01, 0.015, 0.02],
        'min_rr': [2.0, 2.5, 3.0, 3.5],
        'apa_candle_body_ratio': [0.5, 0.6, 0.7],
        'adx_min': [15, 20, 25],
        'tp1_rr': [1.0, 1.5, 2.0],
        'tp2_rr': [2.5, 3.0, 3.5],
    }
    
    results = []
    total_combos = 1
    for v in sweep_params.values():
        total_combos *= len(v)
    
    print(f"\nRunning parameter sweep: {total_combos} combinations...")
    
    count = 0
    for risk in sweep_params['risk_per_trade']:
        for min_rr in sweep_params['min_rr']:
            for body_ratio in sweep_params['apa_candle_body_ratio']:
                for adx_min in sweep_params['adx_min']:
                    for tp1 in sweep_params['tp1_rr']:
                        for tp2 in sweep_params['tp2_rr']:
                            count += 1
                            if count % 100 == 0:
                                print(f"  Progress: {count}/{total_combos} ({count/total_combos*100:.1f}%)")
                            
                            config = base_config.copy()
                            config['risk_per_trade'] = risk
                            config['min_rr'] = min_rr
                            config['apa_candle_body_ratio'] = body_ratio
                            config['adx_min'] = adx_min
                            config['tp1_rr'] = tp1
                            config['tp2_rr'] = tp2
                            
                            bt = DoopieAPABacktester(config)
                            df = bt.load_data(data_path)
                            trades, equity = bt.run_backtest(df)
                            metrics = bt.calculate_metrics()
                            
                            if metrics and metrics['total_trades'] >= 10:
                                result = {
                                    'config': {
                                        'risk_per_trade': risk,
                                        'min_rr': min_rr,
                                        'apa_candle_body_ratio': body_ratio,
                                        'adx_min': adx_min,
                                        'tp1_rr': tp1,
                                        'tp2_rr': tp2,
                                    },
                                    'metrics': metrics
                                }
                                results.append(result)
    
    # Sort by Sharpe ratio
    results.sort(key=lambda x: x['metrics'].get('sharpe_ratio', 0), reverse=True)
    
    # Save results
    with open(output_path, 'w') as f:
        json.dump(results[:50], f, indent=2, default=str)
    
    print(f"\nSweep complete! {len(results)} valid configurations found.")
    print(f"Top 5 configurations:")
    print("-" * 80)
    for i, r in enumerate(results[:5]):
        m = r['metrics']
        c = r['config']
        print(f"\n#{i+1}: Sharpe={m['sharpe_ratio']}, WR={m['win_rate']}%, PF={m['profit_factor']}, "
              f"DD={m['max_drawdown']}%, Trades={m['total_trades']}, Return={m['return_pct']}%")
        print(f"   Config: risk={c['risk_per_trade']}, min_rr={c['min_rr']}, "
              f"body={c['apa_candle_body_ratio']}, adx={c['adx_min']}, "
              f"tp1={c['tp1_rr']}, tp2={c['tp2_rr']}")
    
    return results


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        data_path = sys.argv[1]
    else:
        data_path = '/home/runner/workspace/doopiecash_trading_bot/data/btc_5m.csv'
    
    print(f"Loading data from: {data_path}")
    
    bt = DoopieAPABacktester()
    df = bt.load_data(data_path)
    print(f"Loaded {len(df)} candles")
    
    trades, equity = bt.run_backtest(df)
    metrics = bt.print_report()
    
    # Run parameter sweep
    print("\n\n" + "="*60)
    print("PARAMETER SWEEP")
    print("="*60)
    sweep_results = run_parameter_sweep(data_path)
