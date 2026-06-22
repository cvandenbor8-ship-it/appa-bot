"""
Simplified DoopieCash APA Backtester - Optimized for reliability.
Focuses on core strategy: Level-based entries with APA confirmation.
"""

import pandas as pd
import numpy as np
import sys
import os

def load_data(filepath):
    """Load OHLCV data."""
    df = pd.read_csv(filepath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna().sort_values('timestamp').reset_index(drop=True)
    return df

def calculate_indicators(df):
    """Calculate indicators."""
    # ATR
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
    
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Volume MA
    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / df['vol_ma']
    
    # Candle body ratio
    df['body_size'] = abs(df['close'] - df['open'])
    df['candle_range'] = df['high'] - df['low']
    df['body_ratio'] = df['body_size'] / (df['candle_range'] + 1e-10)
    
    # FIX Bug #4: Use backward-only rolling (no future data)
    df['swing_high'] = df['high'].rolling(5).max()
    df['swing_low'] = df['low'].rolling(5).min()
    
    return df

def detect_swing_levels(df, idx, lookback=50):
    """Detect swing high/low levels."""
    start = max(0, idx - lookback)
    window = df.iloc[start:idx+1]
    
    levels = []
    
    # Swing highs
    for i in range(2, len(window) - 2):
        h = window.iloc[i]['high']
        if (h > window.iloc[i-1]['high'] and h > window.iloc[i-2]['high'] and
            h > window.iloc[i+1]['high'] and h > window.iloc[i+2]['high']):
            levels.append({'price': h, 'type': 'resistance'})
    
    # Swing lows
    for i in range(2, len(window) - 2):
        l = window.iloc[i]['low']
        if (l < window.iloc[i-1]['low'] and l < window.iloc[i-2]['low'] and
            l < window.iloc[i+1]['low'] and l < window.iloc[i+2]['low']):
            levels.append({'price': l, 'type': 'support'})
    
    return levels

def detect_apa(df, idx):
    """Detect APA (Abrupt Price Action)."""
    row = df.iloc[idx]
    
    # APA criteria: large body, high volume, big move
    if row['body_ratio'] < 0.5:
        return None
    if row['vol_ratio'] < 1.3:
        return None
    if row['candle_range'] < row['atr'] * 1.2:
        return None
    
    direction = 'long' if row['close'] > row['open'] else 'short'
    return {'direction': direction, 'strength': row['body_ratio'] * row['vol_ratio']}

def run_backtest(df, config):
    """Run simplified backtest."""
    df = calculate_indicators(df)
    
    balance = config['start_balance']
    risk_per_trade = config['risk_per_trade']
    min_rr = config['min_rr']
    trades = []
    equity_curve = []
    
    for idx in range(50, len(df)):
        row = df.iloc[idx]
        
        if pd.isna(row['atr']) or row['atr'] == 0:
            continue
        
        # Detect APA
        apa = detect_apa(df, idx)
        if not apa:
            continue
        
        # Detect levels
        levels = detect_swing_levels(df, idx, config['lookback'])
        if not levels:
            continue
        
        # Find nearest level
        price = row['close']
        best_level = None
        min_dist = float('inf')
        
        for level in levels:
            dist = abs(price - level['price']) / price
            if dist < config['level_proximity'] and dist < min_dist:
                min_dist = dist
                best_level = level
        
        if not best_level:
            continue
        
        # Check if level aligns with APA direction
        if apa['direction'] == 'long' and best_level['type'] != 'support':
            continue
        if apa['direction'] == 'short' and best_level['type'] != 'resistance':
            continue
        
        # Check trend filter
        if config['trend_filter']:
            if apa['direction'] == 'long' and row['close'] < row['ema_50']:
                continue
            if apa['direction'] == 'short' and row['close'] > row['ema_50']:
                continue
        
        # Check RSI filter
        if config['rsi_filter']:
            if apa['direction'] == 'long' and row['rsi'] > 70:
                continue
            if apa['direction'] == 'short' and row['rsi'] < 30:
                continue
        
        # Calculate entry and stop
        entry = row['close']
        atr = row['atr']
        
        if apa['direction'] == 'long':
            sl = entry - atr * config['sl_atr_mult']
            risk = entry - sl
            tp = entry + risk * min_rr
        else:
            sl = entry + atr * config['sl_atr_mult']
            risk = sl - entry
            tp = entry - risk * min_rr
        
        if risk <= 0:
            continue
        
        # Simulate trade (simplified: check next N candles)
        trade_pnl = 0
        exit_price = sl
        exit_reason = 'stop_loss'
        
        for future_idx in range(idx + 1, min(idx + config['max_hold'], len(df))):
            future_row = df.iloc[future_idx]
            
            if apa['direction'] == 'long':
                # Check stop loss
                if future_row['low'] <= sl:
                    exit_price = sl
                    exit_reason = 'stop_loss'
                    break
                # Check take profit
                if future_row['high'] >= tp:
                    exit_price = tp
                    exit_reason = 'take_profit'
                    break
            else:
                # Check stop loss
                if future_row['high'] >= sl:
                    exit_price = sl
                    exit_reason = 'stop_loss'
                    break
                # Check take profit
                if future_row['low'] <= tp:
                    exit_price = tp
                    exit_reason = 'take_profit'
                    break
        
        # Calculate P&L
        if apa['direction'] == 'long':
            trade_pnl = (exit_price - entry) / risk  # R-multiple
        else:
            trade_pnl = (entry - exit_price) / risk  # R-multiple
        
        # Convert R-multiple to dollar P&L
        risk_amount = balance * risk_per_trade
        dollar_pnl = trade_pnl * risk_amount
        
        balance += dollar_pnl
        
        trades.append({
            'entry_idx': idx,
            'entry_time': row['timestamp'],
            'entry_price': entry,
            'stop_loss': sl,
            'take_profit': tp,
            'direction': apa['direction'],
            'r_multiple': trade_pnl,
            'pnl': dollar_pnl,
            'exit_reason': exit_reason,
            'exit_price': exit_price
        })
        
        equity_curve.append({
            'idx': idx,
            'timestamp': row['timestamp'],
            'equity': balance
        })
    
    return trades, equity_curve, balance

def calculate_metrics(trades, equity_curve, start_balance):
    """Calculate performance metrics."""
    if not trades:
        return None
    
    trades_df = pd.DataFrame(trades)
    
    total = len(trades)
    winners = len(trades_df[trades_df['r_multiple'] > 0])
    losers = len(trades_df[trades_df['r_multiple'] < 0])
    win_rate = winners / total * 100
    
    total_pnl = trades_df['pnl'].sum()
    avg_r = trades_df['r_multiple'].mean()
    
    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    # Max drawdown
    equity_values = [e['equity'] for e in equity_curve]
    peak = equity_values[0]
    max_dd = 0
    for eq in equity_values:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak
        if dd > max_dd:
            max_dd = dd
    
    # Sharpe
    if len(trades_df) > 1:
        returns = trades_df['r_multiple']
        sharpe = returns.mean() / returns.std() if returns.std() > 0 else 0
    else:
        sharpe = 0
    
    # Exit reasons
    exit_reasons = trades_df['exit_reason'].value_counts().to_dict()
    
    return {
        'total_trades': total,
        'winners': winners,
        'losers': losers,
        'win_rate': round(win_rate, 2),
        'total_pnl': round(total_pnl, 2),
        'return_pct': round((total_pnl / start_balance) * 100, 2),
        'avg_r': round(avg_r, 2),
        'profit_factor': round(profit_factor, 2),
        'max_drawdown': round(max_dd * 100, 2),
        'sharpe': round(sharpe, 2),
        'exit_reasons': exit_reasons,
        'end_balance': round(start_balance + total_pnl, 2)
    }

def run_parameter_sweep(data_path):
    """Run parameter sweep to find optimal settings."""
    df = load_data(data_path)
    
    # Parameter grid
    param_grid = {
        'lookback': [30, 50, 75],
        'level_proximity': [0.003, 0.005, 0.008],
        'sl_atr_mult': [1.0, 1.5, 2.0],
        'min_rr': [2.0, 2.5, 3.0],
        'risk_per_trade': [0.01, 0.015, 0.02],
    }
    
    results = []
    total = 1
    for v in param_grid.values():
        total *= len(v)
    
    print(f"Running {total} parameter combinations...")
    
    count = 0
    for lookback in param_grid['lookback']:
        for proximity in param_grid['level_proximity']:
            for sl_mult in param_grid['sl_atr_mult']:
                for min_rr in param_grid['min_rr']:
                    for risk in param_grid['risk_per_trade']:
                        count += 1
                        if count % 50 == 0:
                            print(f"  Progress: {count}/{total}")
                        
                        config = {
                            'start_balance': 10000,
                            'risk_per_trade': risk,
                            'min_rr': min_rr,
                            'lookback': lookback,
                            'level_proximity': proximity,
                            'sl_atr_mult': sl_mult,
                            'max_hold': 100,
                            'trend_filter': True,
                            'rsi_filter': True,
                        }
                        
                        trades, equity, final_balance = run_backtest(df, config)
                        metrics = calculate_metrics(trades, equity, config['start_balance'])
                        
                        if metrics and metrics['total_trades'] >= 10:
                            results.append({
                                'params': config,
                                'metrics': metrics
                            })
    
    # Sort by Sharpe
    results.sort(key=lambda x: x['metrics']['sharpe'], reverse=True)
    
    print(f"\nSweep complete! {len(results)} valid configurations.")
    print("\nTop 10 Configurations:")
    print("-" * 80)
    for i, r in enumerate(results[:10]):
        m = r['metrics']
        p = r['params']
        print(f"\n#{i+1}: Sharpe={m['sharpe']}, WR={m['win_rate']}%, PF={m['profit_factor']}, "
              f"DD={m['max_drawdown']}%, Trades={m['total_trades']}, Return={m['return_pct']}%")
        print(f"   Params: lookback={p['lookback']}, prox={p['level_proximity']}, "
              f"sl={p['sl_atr_mult']}, rr={p['min_rr']}, risk={p['risk_per_trade']}")
    
    return results

if __name__ == '__main__':
    # Test configurations
    configs = [
        {
            'name': 'Conservative',
            'start_balance': 10000,
            'risk_per_trade': 0.01,
            'min_rr': 3.0,
            'lookback': 50,
            'level_proximity': 0.005,
            'sl_atr_mult': 1.5,
            'max_hold': 100,
            'trend_filter': True,
            'rsi_filter': True,
        },
        {
            'name': 'Moderate',
            'start_balance': 10000,
            'risk_per_trade': 0.015,
            'min_rr': 2.5,
            'lookback': 50,
            'level_proximity': 0.005,
            'sl_atr_mult': 1.5,
            'max_hold': 100,
            'trend_filter': True,
            'rsi_filter': True,
        },
        {
            'name': 'Aggressive',
            'start_balance': 10000,
            'risk_per_trade': 0.02,
            'min_rr': 2.0,
            'lookback': 30,
            'level_proximity': 0.003,
            'sl_atr_mult': 1.0,
            'max_hold': 100,
            'trend_filter': False,
            'rsi_filter': False,
        },
    ]
    
    # Test on different timeframes
    timeframes = ['5m', '15m', '1h', '4h']
    
    for tf in timeframes:
        data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', f'btcusdt_{tf}.csv')
        if not os.path.exists(data_path):
            continue
        
        print(f"\n{'='*60}")
        print(f"TIMEFRAME: {tf}")
        print(f"{'='*60}")
        
        df = load_data(data_path)
        
        # Use last N candles for speed
        if tf == '5m':
            df = df.tail(3000).reset_index(drop=True)
        elif tf == '15m':
            df = df.tail(2000).reset_index(drop=True)
        elif tf == '1h':
            df = df.tail(1000).reset_index(drop=True)
        else:
            df = df.tail(500).reset_index(drop=True)
        
        print(f"Using {len(df)} candles")
        
        for config in configs:
            print(f"\n--- {config['name']} ---")
            trades, equity, final_balance = run_backtest(df, config)
            metrics = calculate_metrics(trades, equity, config['start_balance'])
            
            if metrics:
                print(f"Trades: {metrics['total_trades']}, WR: {metrics['win_rate']}%, "
                      f"PF: {metrics['profit_factor']}, DD: {metrics['max_drawdown']}%")
                print(f"Return: {metrics['return_pct']}%, Sharpe: {metrics['sharpe']}")
                print(f"Exit reasons: {metrics['exit_reasons']}")
            else:
                print("No trades")
    
    # Run parameter sweep on 1h data
    print(f"\n{'='*60}")
    print("PARAMETER SWEEP (1H)")
    print(f"{'='*60}")
    sweep_results = run_parameter_sweep(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'btcusdt_1h.csv'))
