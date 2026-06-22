"""
Final comprehensive backtest across all timeframes.
Uses README-optimized params: body_ratio=0.65, vol_mult=1.5, sl_atr=1.5, min_rr=2.5
"""

import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest_ultra import load_data, backtest_simple, calculate_metrics

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

def run_all_timeframes():
    """Run backtest on all timeframes with optimized config from README."""
    
    # Optimized config — matches README exactly
    config = {
        'start_balance': 10000,
        'risk_per_trade': 0.01,
        'min_rr': 2.5,
        'lookback': 50,
        'level_proximity': 0.005,
        'sl_atr_mult': 1.5,
        'max_hold': 100,
        'trend_filter': True,
        'rsi_filter': True,
        'apa_body_ratio': 0.65,
        'apa_volume_mult': 1.5,
        'apa_atr_mult': 1.2,
    }
    
    timeframes = ['15m', '1h', '4h']
    results = {}
    
    for tf in timeframes:
        data_path = os.path.join(DATA_DIR, f'btcusdt_{tf}.csv')
        if not os.path.exists(data_path):
            print(f"  Skipping {tf} — file not found")
            continue
        
        print(f"\n{'='*60}")
        print(f"TIMEFRAME: {tf}")
        print(f"{'='*60}")
        
        df = load_data(data_path)
        
        # Use all available data
        print(f"Using {len(df)} candles ({df['timestamp'].min()} to {df['timestamp'].max()})")
        
        trades, equity, final = backtest_simple(df, config)
        metrics = calculate_metrics(trades, equity, config['start_balance'])
        
        if metrics:
            print(f"\nResults:")
            print(f"  Total Trades: {metrics['total']}")
            print(f"  Winners: {metrics['winners']}")
            print(f"  Losers: {metrics['losers']}")
            print(f"  Win Rate: {metrics['win_rate']}%")
            print(f"  Profit Factor: {metrics['pf']}")
            print(f"  Max Drawdown: {metrics['max_dd']}%")
            print(f"  Sharpe Ratio: {metrics['sharpe']}")
            print(f"  Avg R Multiple: {metrics['avg_r']}R")
            print(f"  Total Return: {metrics['return_pct']}%")
            print(f"  Ending Balance: ${metrics['end_balance']:,.2f}")
            print(f"  Exit Reasons: {metrics['exit_reasons']}")
            
            results[tf] = metrics
        else:
            print("No trades generated")
    
    # Summary
    print(f"\n\n{'='*60}")
    print("SUMMARY ACROSS ALL TIMEFRAMES")
    print(f"{'='*60}")
    print(f"{'TF':<6} {'Trades':<8} {'WR%':<8} {'PF':<8} {'DD%':<8} {'Sharpe':<8} {'Return%':<10}")
    print("-" * 60)
    for tf, m in results.items():
        print(f"{tf:<6} {m['total']:<8} {m['win_rate']:<8} {m['pf']:<8} {m['max_dd']:<8} {m['sharpe']:<8} {m['return_pct']:<10}")
    
    return results

def run_monthly_breakdown(data_path, tf_name):
    """Break down performance by month."""
    df = load_data(data_path)
    
    config = {
        'start_balance': 10000,
        'risk_per_trade': 0.01,
        'min_rr': 2.5,
        'lookback': 50,
        'level_proximity': 0.005,
        'sl_atr_mult': 1.5,
        'max_hold': 100,
        'trend_filter': True,
        'rsi_filter': True,
        'apa_body_ratio': 0.65,
        'apa_volume_mult': 1.5,
        'apa_atr_mult': 1.2,
    }
    
    trades, equity, final = backtest_simple(df, config)
    
    if not trades:
        print("No trades to analyze")
        return
    
    # Group by month
    trades_df = pd.DataFrame(trades)
    trades_df['month'] = pd.to_datetime(trades_df['entry_time']).dt.to_period('M')
    
    print(f"\nMonthly Breakdown ({tf_name}):")
    print("-" * 80)
    print(f"{'Month':<12} {'Trades':<8} {'WR%':<8} {'P&L':<12} {'Avg R':<8}")
    print("-" * 80)
    
    for month, group in trades_df.groupby('month'):
        wins = len(group[group['r_multiple'] > 0])
        total = len(group)
        wr = wins / total * 100 if total > 0 else 0
        pnl = group['pnl'].sum()
        avg_r = group['r_multiple'].mean()
        print(f"{str(month):<12} {total:<8} {wr:<8.1f} ${pnl:<11.2f} {avg_r:<8.2f}")

if __name__ == '__main__':
    results = run_all_timeframes()
    
    # Monthly breakdown for 15m (primary timeframe)
    if '15m' in results:
        run_monthly_breakdown(
            os.path.join(DATA_DIR, 'btcusdt_15m.csv'),
            '15m'
        )
