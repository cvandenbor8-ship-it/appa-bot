"""
Ultra-simplified DoopieCash backtest - vectorized for speed.
"""

import pandas as pd
import numpy as np
import os

def load_data(filepath):
    df = pd.read_csv(filepath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df.dropna().sort_values('timestamp').reset_index(drop=True)

def calculate_indicators(df):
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
    df['rsi'] = 100 - (100 / (1 + gain / loss))
    
    # Volume
    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / df['vol_ma']
    
    # Body ratio
    df['body_size'] = abs(df['close'] - df['open'])
    df['candle_range'] = df['high'] - df['low']
    df['body_ratio'] = df['body_size'] / (df['candle_range'] + 1e-10)
    
    return df

def detect_signals(df, config):
    """Detect all signals at once (vectorized)."""
    # APA conditions — use config params (optimized: body=0.65, vol=1.5, atr=1.2)
    apa_body = config.get('apa_body_ratio', 0.65)
    apa_vol = config.get('apa_volume_mult', 1.5)
    apa_atr = config.get('apa_atr_mult', 1.2)
    apa_mask = (
        (df['body_ratio'] > apa_body) &
        (df['vol_ratio'] > apa_vol) &
        (df['candle_range'] > df['atr'] * apa_atr) &
        (~df['atr'].isna())
    )
    
    # Direction
    df['apa_direction'] = np.where(df['close'] > df['open'], 'long', 'short')
    
    # Trend filter
    if config['trend_filter']:
        long_trend = df['close'] > df['ema_50']
        short_trend = df['close'] < df['ema_50']
        apa_mask = apa_mask & (long_trend | short_trend)
    
    # RSI filter
    if config['rsi_filter']:
        rsi_ok = (df['rsi'] > 30) & (df['rsi'] < 70)
        apa_mask = apa_mask & rsi_ok
    
    df['signal'] = apa_mask
    return df

def backtest_simple(df, config):
    """Ultra-fast backtest with fixed exit."""
    df = calculate_indicators(df)
    df = detect_signals(df, config)
    
    balance = config['start_balance']
    risk_pct = config['risk_per_trade']
    min_rr = config['min_rr']
    sl_mult = config['sl_atr_mult']
    max_hold = config['max_hold']
    
    trades = []
    equity = [balance]
    
    # Get signal indices
    signal_indices = df.index[df['signal']].tolist()
    
    # Remove signals too close together (min 10 candles apart)
    filtered_signals = []
    last_signal = -20
    for idx in signal_indices:
        if idx - last_signal >= 10:
            filtered_signals.append(idx)
            last_signal = idx
    
    for idx in filtered_signals:
        row = df.iloc[idx]
        entry = row['close']
        atr = row['atr']
        direction = row['apa_direction']
        
        # Calculate SL and TP
        if direction == 'long':
            sl = entry - atr * sl_mult
            risk = entry - sl
            tp = entry + risk * min_rr
        else:
            sl = entry + atr * sl_mult
            risk = sl - entry
            tp = entry - risk * min_rr
        
        if risk <= 0:
            continue
        
        # Simulate trade
        exit_price = sl
        exit_reason = 'stop_loss'
        
        for i in range(idx + 1, min(idx + max_hold + 1, len(df))):
            future = df.iloc[i]
            
            if direction == 'long':
                if future['low'] <= sl:
                    break
                if future['high'] >= tp:
                    exit_price = tp
                    exit_reason = 'take_profit'
                    break
            else:
                if future['high'] >= sl:
                    break
                if future['low'] <= tp:
                    exit_price = tp
                    exit_reason = 'take_profit'
                    break
        else:
            # Max hold reached - close at last candle
            exit_price = df.iloc[min(idx + max_hold, len(df) - 1)]['close']
            exit_reason = 'max_hold'
        
        # Calculate P&L
        if direction == 'long':
            r_mult = (exit_price - entry) / risk
        else:
            r_mult = (entry - exit_price) / risk
        
        risk_amount = balance * risk_pct
        pnl = r_mult * risk_amount
        balance += pnl
        
        trades.append({
            'entry_idx': idx,
            'entry_time': row['timestamp'],
            'entry_price': entry,
            'stop_loss': sl,
            'take_profit': tp,
            'exit_price': exit_price,
            'direction': direction,
            'r_multiple': r_mult,
            'pnl': pnl,
            'exit_reason': exit_reason
        })
        
        equity.append(balance)
    
    return trades, equity, balance

def calculate_metrics(trades, equity, start_balance):
    if not trades:
        return None
    
    df = pd.DataFrame(trades)
    
    total = len(df)
    winners = len(df[df['r_multiple'] > 0])
    losers = len(df[df['r_multiple'] < 0])
    win_rate = winners / total * 100
    
    total_pnl = df['pnl'].sum()
    avg_r = df['r_multiple'].mean()
    
    gross_profit = df[df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(df[df['pnl'] < 0]['pnl'].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    # Max drawdown
    peak = start_balance
    max_dd = 0
    for eq in equity:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak
        if dd > max_dd:
            max_dd = dd
    
    # Sharpe
    if len(df) > 1:
        sharpe = df['r_multiple'].mean() / df['r_multiple'].std() if df['r_multiple'].std() > 0 else 0
    else:
        sharpe = 0
    
    return {
        'total': total,
        'winners': winners,
        'losers': losers,
        'win_rate': round(win_rate, 2),
        'total_pnl': round(total_pnl, 2),
        'return_pct': round((total_pnl / start_balance) * 100, 2),
        'avg_r': round(avg_r, 2),
        'pf': round(pf, 2),
        'max_dd': round(max_dd * 100, 2),
        'sharpe': round(sharpe, 2),
        'exit_reasons': df['exit_reason'].value_counts().to_dict(),
        'end_balance': round(start_balance + total_pnl, 2)
    }

def sweep(data_path):
    """Parameter sweep."""
    df = load_data(data_path)
    
    configs = []
    for lookback in [30, 50]:
        for prox in [0.003, 0.005, 0.008]:
            for sl in [1.0, 1.5, 2.0]:
                for rr in [2.0, 2.5, 3.0]:
                    for risk in [0.01, 0.015, 0.02]:
                        configs.append({
                            'start_balance': 10000,
                            'risk_per_trade': risk,
                            'min_rr': rr,
                            'lookback': lookback,
                            'level_proximity': prox,
                            'sl_atr_mult': sl,
                            'max_hold': 100,
                            'trend_filter': True,
                            'rsi_filter': True,
                        })
    
    print(f"Testing {len(configs)} configurations...")
    
    results = []
    for i, config in enumerate(configs):
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(configs)}")
        
        trades, equity, final = backtest_simple(df, config)
        metrics = calculate_metrics(trades, equity, config['start_balance'])
        
        if metrics and metrics['total'] >= 5:
            results.append({'params': config, 'metrics': metrics})
    
    # Sort by Sharpe
    results.sort(key=lambda x: x['metrics']['sharpe'], reverse=True)
    
    print(f"\n{len(results)} valid configs found.")
    print("\nTop 5:")
    for i, r in enumerate(results[:5]):
        m = r['metrics']
        p = r['params']
        print(f"#{i+1}: Sharpe={m['sharpe']}, WR={m['win_rate']}%, PF={m['pf']}, "
              f"DD={m['max_dd']}%, Trades={m['total']}, Return={m['return_pct']}%")
        print(f"   sl={p['sl_atr_mult']}, rr={p['min_rr']}, risk={p['risk_per_trade']}")
    
    return results

if __name__ == '__main__':
    # Test on 1h data (most balanced)
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'btcusdt_1h.csv')
    
    if os.path.exists(data_path):
        print("Loading 1h data...")
        df = load_data(data_path)
        print(f"Loaded {len(df)} candles")
        
        # Test with default config
        config = {
            'start_balance': 10000,
            'risk_per_trade': 0.01,
            'min_rr': 3.0,
            'lookback': 50,
            'level_proximity': 0.005,
            'sl_atr_mult': 1.5,
            'max_hold': 100,
            'trend_filter': True,
            'rsi_filter': True,
        }
        
        print("\nRunning default config...")
        trades, equity, final = backtest_simple(df, config)
        metrics = calculate_metrics(trades, equity, config['start_balance'])
        
        if metrics:
            print(f"\nResults:")
            print(f"  Trades: {metrics['total']}")
            print(f"  Win Rate: {metrics['win_rate']}%")
            print(f"  Profit Factor: {metrics['pf']}")
            print(f"  Max Drawdown: {metrics['max_dd']}%")
            print(f"  Sharpe: {metrics['sharpe']}")
            print(f"  Return: {metrics['return_pct']}%")
            print(f"  Exit Reasons: {metrics['exit_reasons']}")
        
        # Run sweep
        print("\n\nRunning parameter sweep...")
        sweep_results = sweep(data_path)
