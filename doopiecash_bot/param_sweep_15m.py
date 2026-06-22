"""
Parameter Sweep for 15m timeframe.
Tests multiple configurations to find optimal settings.
"""
import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def load_data(csv_path):
    """Load and prepare data."""
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

def calculate_indicators(df):
    """Calculate indicators."""
    df = df.copy()
    # ATR
    df['tr'] = np.maximum(df['high'] - df['low'],
        np.maximum(abs(df['high'] - df['close'].shift(1)),
                   abs(df['low'] - df['close'].shift(1))))
    df['atr'] = df['tr'].rolling(14).mean()
    
    # EMAs
    df['ema20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    
    # RSI
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['rsi'] = 100 - (100 / (1 + gain / loss))
    
    # ADX
    plus_dm = df['high'].diff().clip(lower=0)
    minus_dm = (-df['low'].diff()).clip(lower=0)
    tr14 = df['tr'].rolling(14).mean()
    plus_di = 100 * (plus_dm.rolling(14).mean() / tr14)
    minus_di = 100 * (minus_dm.rolling(14).mean() / tr14)
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
    df['adx'] = dx.rolling(14).mean()
    
    # Volume
    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / (df['vol_ma'] + 1e-10)
    
    # Body ratio
    df['body_ratio'] = abs(df['close'] - df['open']) / (df['high'] - df['low'] + 1e-10)
    
    # Bollinger Bands
    df['bb_mid'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2 * df['bb_std']
    df['bb_lower'] = df['bb_mid'] - 2 * df['bb_std']
    
    df = df.dropna()
    return df

def detect_levels(df, lookback=20):
    """Detect S/R levels."""
    levels = []
    for i in range(lookback, len(df)):
        window = df.iloc[i-lookback:i+1]
        # Swing high
        h = df.iloc[i]['high']
        if h == window['high'].max() and list(window['high']).count(h) <= 2:
            levels.append({'price': h, 'type': 'resistance'})
        # Swing low
        l = df.iloc[i]['low']
        if l == window['low'].min() and list(window['low']).count(l) <= 2:
            levels.append({'price': l, 'type': 'support'})
    return levels

def backtest(df, config):
    """Run backtest with given config."""
    balance = 10000
    trades = []
    position = None
    
    lookback = config.get('level_lookback', 20)
    min_rr = config.get('min_rr', 2.5)
    sl_mult = config.get('sl_mult', 2.0)
    tp1_mult = config.get('tp1_mult', 1.5)
    tp2_mult = config.get('tp2_mult', 2.5)
    body_ratio = config.get('body_ratio', 0.55)
    vol_mult = config.get('vol_mult', 1.3)
    trend_filter = config.get('trend_filter', True)
    rsi_filter = config.get('rsi_filter', True)
    risk_pct = config.get('risk_pct', 0.01)
    
    levels = detect_levels(df, lookback)
    
    for i in range(50, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i-1]
        
        # Update position
        if position:
            price = row['close']
            if position['side'] == 'long':
                pnl_pct = (price - position['entry']) / position['entry']
            else:
                pnl_pct = (position['entry'] - price) / position['entry']
            
            # Check SL
            if pnl_pct <= -config.get('sl_pct', 0.02):
                trades.append({'pnl': -position['risk_amount'], 'reason': 'sl'})
                balance -= position['risk_amount']
                position = None
                continue
            
            # Check TP
            risk = abs(position['entry'] - position['sl'])
            if risk > 0:
                rr = ((price - position['entry']) if position['side'] == 'long' 
                      else (position['entry'] - price)) / risk
            else:
                rr = 0
            
            if rr >= tp2_mult:
                tp_pnl = position['risk_amount'] * tp2_mult * 0.7
                trades.append({'pnl': tp_pnl, 'reason': 'tp2'})
                balance += tp_pnl
                position = None
                continue
            
            if rr >= tp1_mult and not position.get('tp1_hit'):
                position['tp1_hit'] = True
                tp_pnl = position['risk_amount'] * tp1_mult * 0.5
                trades.append({'pnl': tp_pnl, 'reason': 'tp1'})
                balance += tp_pnl
                continue
        
        # Look for entry
        if not position:
            # APA detection
            apa = (row['body_ratio'] > body_ratio and
                   row['vol_ratio'] > vol_mult and
                   row['candle_range'] if 'candle_range' in df.columns else row['high'] - row['low'] > row['atr'] * 1.2)
            
            # Actually check candle range
            candle_range = row['high'] - row['low']
            apa = (row['body_ratio'] > body_ratio and
                   row['vol_ratio'] > vol_mult and
                   candle_range > row['atr'] * 1.2)
            
            if not apa:
                continue
            
            # Find nearest level
            price = row['close']
            nearest = None
            min_dist = float('inf')
            for lev in levels:
                dist = abs(price - lev['price']) / price
                if dist < 0.008 and dist < min_dist:
                    min_dist = dist
                    nearest = lev
            
            if not nearest:
                continue
            
            # Trend filter
            if trend_filter:
                if row['adx'] > 25:
                    if row['close'] > row['ema50']:
                        trend_ok = nearest['type'] == 'support'
                    else:
                        trend_ok = nearest['type'] == 'resistance'
                else:
                    trend_ok = True  # Allow in ranging
            else:
                trend_ok = True
            
            if not trend_ok:
                continue
            
            # RSI filter
            if rsi_filter:
                if row['rsi'] > 70 or row['rsi'] < 30:
                    continue
            
            # Entry
            atr = row['atr']
            if nearest['type'] == 'support' and row['close'] > row['ema20']:
                # Long
                entry = price
                sl = entry - atr * sl_mult
                tp = entry + (entry - sl) * min_rr
                risk_per_unit = entry - sl
                risk_amount = balance * risk_pct
                size = risk_amount / risk_per_unit if risk_per_unit > 0 else 0
                notional = size * entry
                max_notional = balance * 3 * 0.9
                if notional > max_notional:
                    size = max_notional / entry
                
                position = {
                    'side': 'long', 'entry': entry, 'sl': sl, 'tp': tp,
                    'size': size, 'risk_amount': risk_amount, 'tp1_hit': False
                }
            
            elif nearest['type'] == 'resistance' and row['close'] < row['ema20']:
                # Short
                entry = price
                sl = entry + atr * sl_mult
                tp = entry - (sl - entry) * min_rr
                risk_per_unit = sl - entry
                risk_amount = balance * risk_pct
                size = risk_amount / risk_per_unit if risk_per_unit > 0 else 0
                notional = size * entry
                max_notional = balance * 3 * 0.9
                if notional > max_notional:
                    size = max_notional / entry
                
                position = {
                    'side': 'short', 'entry': entry, 'sl': sl, 'tp': tp,
                    'size': size, 'risk_amount': risk_amount, 'tp1_hit': False
                }
    
    # Close any open position at end
    if position:
        final_price = df.iloc[-1]['close']
        if position['side'] == 'long':
            pnl = (final_price - position['entry']) * position['size']
        else:
            pnl = (position['entry'] - final_price) * position['size']
        trades.append({'pnl': pnl, 'reason': 'eod'})
        balance += pnl
    
    return trades, balance

# ============================================================
# RUN SWEEP
# ============================================================
csv_path = 'data/btcusdt_15m.csv'
if not os.path.exists(csv_path):
    print(f"Data file not found: {csv_path}")
    sys.exit(1)

print("Loading data...")
df = load_data(csv_path)
df = calculate_indicators(df)
print(f"Loaded {len(df)} candles")

# Parameter grid
configs = [
    # Name, min_rr, sl_mult, body_ratio, vol_mult, trend_filter, rsi_filter
    ('default_2.5rr', {'min_rr': 2.5, 'sl_mult': 2.0, 'body_ratio': 0.55, 'vol_mult': 1.3, 'trend_filter': True, 'rsi_filter': True}),
    ('wide_sl_3.0rr', {'min_rr': 3.0, 'sl_mult': 2.5, 'body_ratio': 0.55, 'vol_mult': 1.3, 'trend_filter': True, 'rsi_filter': True}),
    ('tight_sl_2.0rr', {'min_rr': 2.0, 'sl_mult': 1.5, 'body_ratio': 0.55, 'vol_mult': 1.3, 'trend_filter': True, 'rsi_filter': True}),
    ('no_trend', {'min_rr': 2.5, 'sl_mult': 2.0, 'body_ratio': 0.55, 'vol_mult': 1.3, 'trend_filter': False, 'rsi_filter': True}),
    ('no_rsi', {'min_rr': 2.5, 'sl_mult': 2.0, 'body_ratio': 0.55, 'vol_mult': 1.3, 'trend_filter': True, 'rsi_filter': False}),
    ('strict_apa', {'min_rr': 2.5, 'sl_mult': 2.0, 'body_ratio': 0.65, 'vol_mult': 1.5, 'trend_filter': True, 'rsi_filter': True}),
    ('loose_apa', {'min_rr': 2.5, 'sl_mult': 2.0, 'body_ratio': 0.45, 'vol_mult': 1.1, 'trend_filter': True, 'rsi_filter': True}),
    ('conservative', {'min_rr': 3.5, 'sl_mult': 2.0, 'body_ratio': 0.60, 'vol_mult': 1.4, 'trend_filter': True, 'rsi_filter': True}),
    ('aggressive', {'min_rr': 2.0, 'sl_mult': 1.8, 'body_ratio': 0.50, 'vol_mult': 1.2, 'trend_filter': True, 'rsi_filter': True}),
    ('high_rr', {'min_rr': 4.0, 'sl_mult': 2.0, 'body_ratio': 0.55, 'vol_mult': 1.3, 'trend_filter': True, 'rsi_filter': True}),
]

print(f"\n{'='*80}")
print(f"PARAMETER SWEEP: 15m BTC/USDT ({len(df)} candles)")
print(f"{'='*80}\n")

results = []
for name, cfg in configs:
    trades, final_balance = backtest(df, cfg)
    
    if trades:
        pnls = [t['pnl'] for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        win_rate = len(wins) / len(pnls) * 100
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        pf = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        total_return = (final_balance - 10000) / 10000 * 100
        
        # Max drawdown
        equity = [10000]
        for p in pnls:
            equity.append(equity[-1] + p)
        peak = equity[0]
        max_dd = 0
        for e in equity:
            if e > peak:
                peak = e
            dd = (peak - e) / peak
            if dd > max_dd:
                max_dd = dd
        
        # Sharpe (approximate)
        avg_pnl = np.mean(pnls)
        std_pnl = np.std(pnls)
        sharpe = (avg_pnl / std_pnl * np.sqrt(252)) if std_pnl > 0 else 0
        
        results.append({
            'name': name,
            'trades': len(pnls),
            'win_rate': win_rate,
            'pf': pf,
            'total_return': total_return,
            'max_dd': max_dd * 100,
            'sharpe': sharpe,
        })
    else:
        results.append({
            'name': name,
            'trades': 0,
            'win_rate': 0,
            'pf': 0,
            'total_return': 0,
            'max_dd': 0,
            'sharpe': 0,
        })

# Print results sorted by Sharpe
results.sort(key=lambda x: x['sharpe'], reverse=True)

print(f"{'Config':<18} {'Trades':>7} {'Win%':>6} {'PF':>6} {'Return':>8} {'MaxDD':>7} {'Sharpe':>7}")
print("-" * 65)
for r in results:
    emoji = "BEST" if r == results[0] else "    "
    print(f"{r['name']:<18} {r['trades']:>7} {r['win_rate']:>5.1f}% {r['pf']:>6.2f} {r['total_return']:>7.2f}% {r['max_dd']:>6.2f}% {r['sharpe']:>7.2f} {emoji}")

print(f"\n{'='*80}")
best = results[0]
print(f"BEST CONFIG: {best['name']}")
print(f"  Trades: {best['trades']}")
print(f"  Win Rate: {best['win_rate']:.1f}%")
print(f"  Profit Factor: {best['pf']:.2f}")
print(f"  Total Return: {best['total_return']:.2f}%")
print(f"  Max Drawdown: {best['max_dd']:.2f}%")
print(f"  Sharpe Ratio: {best['sharpe']:.2f}")
print(f"{'='*80}")
