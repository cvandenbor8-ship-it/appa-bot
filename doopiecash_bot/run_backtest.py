"""
Quick backtest runner - optimized for speed.
"""

import pandas as pd
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from doopiecash_bot.backtest.apa_backtester import DoopieAPABacktester

def quick_backtest(data_path, n_candles=5000):
    """Run quick backtest on subset of data."""
    print(f"Loading data from: {data_path}")
    
    bt = DoopieAPABacktester()
    df = bt.load_data(data_path)
    
    # Use last N candles for speed
    if len(df) > n_candles:
        df = df.tail(n_candles).reset_index(drop=True)
        print(f"Using last {n_candles} candles for speed")
    
    print(f"Running backtest on {len(df)} candles...")
    trades, equity = bt.run_backtest(df)
    metrics = bt.print_report()
    
    return metrics

if __name__ == '__main__':
    # Run on 5m data
    print("\n" + "="*60)
    print("5-MINUTE TIMEFRAME BACKTEST")
    print("="*60)
    metrics_5m = quick_backtest('/home/runner/workspace/doopiecash_bot/data/btcusdt_5m.csv', n_candles=5000)
    
    # Run on 15m data
    print("\n" + "="*60)
    print("15-MINUTE TIMEFRAME BACKTEST")
    print("="*60)
    metrics_15m = quick_backtest('/home/runner/workspace/doopiecash_bot/data/btcusdt_15m.csv', n_candles=5000)
    
    # Run on 1h data
    print("\n" + "="*60)
    print("1-HOUR TIMEFRAME BACKTEST")
    print("="*60)
    metrics_1h = quick_backtest('/home/runner/workspace/doopiecash_bot/data/btcusdt_1h.csv', n_candles=2000)
    
    # Run on 4h data
    print("\n" + "="*60)
    print("4-HOUR TIMEFRAME BACKTEST")
    print("="*60)
    metrics_4h = quick_backtest('/home/runner/workspace/doopiecash_bot/data/btcusdt_4h.csv', n_candles=1000)
    
    # Compare timeframes
    print("\n" + "="*60)
    print("TIMEFRAME COMPARISON")
    print("="*60)
    
    if metrics_5m:
        print(f"5m:  WR={metrics_5m['win_rate']}%, PF={metrics_5m['profit_factor']}, "
              f"DD={metrics_5m['max_drawdown']}%, Trades={metrics_5m['total_trades']}")
    if metrics_15m:
        print(f"15m: WR={metrics_15m['win_rate']}%, PF={metrics_15m['profit_factor']}, "
              f"DD={metrics_15m['max_drawdown']}%, Trades={metrics_15m['total_trades']}")
    if metrics_1h:
        print(f"1h:  WR={metrics_1h['win_rate']}%, PF={metrics_1h['profit_factor']}, "
              f"DD={metrics_1h['max_drawdown']}%, Trades={metrics_1h['total_trades']}")
    if metrics_4h:
        print(f"4h:  WR={metrics_4h['win_rate']}%, PF={metrics_4h['profit_factor']}, "
              f"DD={metrics_4h['max_drawdown']}%, Trades={metrics_4h['total_trades']}")
