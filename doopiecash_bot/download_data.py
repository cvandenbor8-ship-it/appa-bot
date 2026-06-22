"""
Download historical OHLCV data from Binance for backtesting.
Uses only stdlib + requests (no pandas needed).
"""
import requests
import csv
import os
import time
from datetime import datetime, timedelta


def download_klines(symbol: str, interval: str, start_date: str, end_date: str,
                    output_dir: str = 'data') -> str:
    """
    Download klines from Binance API.
    
    Args:
        symbol: e.g. 'BTCUSDT'
        interval: e.g. '15m', '1h', '4h'
        start_date: 'YYYY-MM-DD'
        end_date: 'YYYY-MM-DD'
        output_dir: where to save CSV
    
    Returns:
        Path to saved CSV file
    """
    os.makedirs(output_dir, exist_ok=True)
    
    start_ms = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp() * 1000)
    end_ms = int(datetime.strptime(end_date, '%Y-%m-%d').timestamp() * 1000)
    
    all_klines = []
    current_ms = start_ms
    
    print(f"Downloading {symbol} {interval} from {start_date} to {end_date}...")
    
    while current_ms < end_ms:
        try:
            url = 'https://api.binance.com/api/v3/klines'
            params = {
                'symbol': symbol,
                'interval': interval,
                'startTime': current_ms,
                'endTime': end_ms,
                'limit': 1000
            }
            
            r = requests.get(url, params=params, timeout=30)
            if r.status_code != 200:
                print(f"  HTTP {r.status_code}, retrying...")
                time.sleep(2)
                continue
            
            data = r.json()
            if not data:
                break
            
            all_klines.extend(data)
            current_ms = data[-1][0] + 1  # next candle after last
            
            print(f"  Fetched {len(all_klines)} candles so far...")
            time.sleep(0.1)  # rate limit
            
        except Exception as e:
            print(f"  Error: {e}, retrying...")
            time.sleep(2)
    
    # Save to CSV
    filename = f"{symbol.lower()}_{interval}.csv"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        
        for k in all_klines:
            ts = datetime.utcfromtimestamp(k[0] / 1000).strftime('%Y-%m-%d %H:%M:%S')
            writer.writerow([
                ts,
                float(k[1]),  # open
                float(k[2]),  # high
                float(k[3]),  # low
                float(k[4]),  # close
                float(k[5]),  # volume
            ])
    
    print(f"  Saved {len(all_klines)} candles to {filepath}")
    return filepath


if __name__ == '__main__':
    # Download 6 months of data across all timeframes
    symbol = 'BTCUSDT'
    start = '2025-01-01'
    end = '2025-06-20'
    output = '/home/runner/workspace/doopiecash-bot/doopiecash_bot/data'
    
    for tf in ['15m', '1h', '4h']:
        download_klines(symbol, tf, start, end, output)
    
    print("\nAll data downloaded!")
