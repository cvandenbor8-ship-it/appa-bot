"""
DoopieCash Paper Trading Bot - Main Runner
Perpetual Futures on Bybit | 15m Timeframe | LLM-Assisted (Berry & Chris)

Usage:
    python3 paper_run.py                  # Run paper trading
    python3 paper_run.py --status         # Show current status
    python3 paper_run.py --backtest       # Run backtest only
"""

import sys
import os
import time
import json
import logging
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paper_trading.engine import PaperTradingEngine
from llm.assistants import BerryAnalyst, ChrisExecutor

# ============================================================
# LOGGING SETUP
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler('paper_trading.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('paper_runner')


# ============================================================
# DATA FEED (Simulated for paper trading)
# ============================================================
class DataFeed:
    """
    Fetches real-time market data from Binance.
    For paper trading, we use Binance public API (no auth needed).
    """
    
    def __init__(self, symbol='BTCUSDT'):
        self.symbol = symbol
        self.cache = {}
        self.cache_time = {}
    
    def get_klines(self, interval='15m', limit=100):
        """Fetch klines from Binance."""
        import requests
        
        cache_key = f"{self.symbol}_{interval}_{limit}"
        now = datetime.now()
        
        # Cache for 30 seconds
        if cache_key in self.cache and (now - self.cache_time.get(cache_key, now)).seconds < 30:
            return self.cache[cache_key]
        
        try:
            url = f'https://api.binance.com/api/v3/klines'
            params = {
                'symbol': self.symbol,
                'interval': interval,
                'limit': limit
            }
            
            response = requests.get(url, params=params, timeout=10)
            data = response.json()
            
            df = pd.DataFrame(data, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_volume', 'trades', 'taker_buy_base',
                'taker_buy_quote', 'ignore'
            ])
            
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
            
            self.cache[cache_key] = df
            self.cache_time[cache_key] = now
            
            return df
            
        except Exception as e:
            logger.error(f"Error fetching klines: {e}")
            return self.cache.get(cache_key, pd.DataFrame())
    
    def get_current_price(self):
        """Get current price."""
        df = self.get_klines('1m', 1)
        if not df.empty:
            return df.iloc[-1]['close']
        return None
    
    def get_market_data(self, balance=10000):
        """Get comprehensive market data for all timeframes."""
        data = {}
        
        for tf in ['5m', '15m', '1h', '4h']:
            df = self.get_klines(tf, 100)
            if not df.empty:
                data[tf] = self._calculate_indicators(df)
                data[tf]['current_price'] = df.iloc[-1]['close']
        
        # Add balance
        data['balance'] = balance
        
        return data
    
    def _calculate_indicators(self, df):
        """Calculate technical indicators."""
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
        df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        df['rsi'] = 100 - (100 / (1 + gain / loss))
        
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
        
        # Volume
        df['vol_ma'] = df['volume'].rolling(20).mean()
        df['vol_ratio'] = df['volume'] / df['vol_ma']
        
        # Body ratio
        df['body_size'] = abs(df['close'] - df['open'])
        df['candle_range'] = df['high'] - df['low']
        df['body_ratio'] = df['body_size'] / (df['candle_range'] + 1e-10)
        
        # FIX Bug #4: Use backward-only rolling (no future data)
        df['swing_high'] = df['high'].rolling(5).max()
        df['swing_low'] = df['low'].rolling(5).min()
        
        # Detect levels
        levels = self._detect_levels(df)
        
        # Detect APA
        last = df.iloc[-1]
        apa_detected = (
            last['body_ratio'] > 0.55 and
            last['vol_ratio'] > 1.3 and
            last['candle_range'] > last['atr'] * 1.2
        )
        apa_direction = 'long' if last['close'] > last['open'] else 'short' if apa_detected else None
        
        # Determine trend
        if last['adx'] > 25:
            trend = 'uptrend' if last['close'] > last['ema_50'] else 'downtrend'
        else:
            trend = 'ranging'
        
        return {
            'current_price': last['close'],
            'ema_20': last['ema_20'],
            'ema_50': last['ema_50'],
            'ema_200': last['ema_200'],
            'atr': last['atr'],
            'rsi': last['rsi'],
            'adx': last['adx'],
            'vol_ratio': last['vol_ratio'],
            'trend': trend,
            'apa_detected': apa_detected,
            'apa_direction': apa_direction,
            'levels': levels,
        }
    
    def _detect_levels(self, df):
        """Detect support/resistance levels."""
        levels = []
        
        # Find swing highs (resistance)
        for i in range(2, len(df) - 2):
            h = df.iloc[i]['high']
            if (h > df.iloc[i-1]['high'] and h > df.iloc[i-2]['high'] and
                h > df.iloc[i+1]['high'] and h > df.iloc[i+2]['high']):
                levels.append({'price': h, 'type': 'resistance', 'strength': 1})
        
        # Find swing lows (support)
        for i in range(2, len(df) - 2):
            l = df.iloc[i]['low']
            if (l < df.iloc[i-1]['low'] and l < df.iloc[i-2]['low'] and
                l < df.iloc[i+1]['low'] and l < df.iloc[i+2]['low']):
                levels.append({'price': l, 'type': 'support', 'strength': 1})
        
        return levels


# ============================================================
# MAIN PAPER TRADING LOOP
# ============================================================
class PaperTradingBot:
    """
    Main bot that orchestrates:
    1. Data feed → Market analysis
    2. Berry → Macro analysis & approval
    3. Chris → Entry/exit signals
    4. Paper Engine → Simulated execution
    """
    
    def __init__(self, config_path='config/paper_trading_config.yaml'):
        # Load config
        self.config = self._load_config(config_path)
        
        # Initialize components
        self.data_feed = DataFeed(self.config['exchange']['market'])
        self.paper_engine = PaperTradingEngine(self.config['paper_trading'])
        self.berry = BerryAnalyst(self.config['llm'])
        self.chris = ChrisExecutor(self.config['strategy'])
        
        # State
        self.running = False
        self.last_candle_time = None
        
        logger.info("Paper Trading Bot initialized")
        logger.info(f"Market: {self.config['exchange']['market']}")
        logger.info(f"Timeframe: {self.config['exchange']['timeframe']}")
        logger.info(f"Balance: ${self.config['paper_trading']['start_balance']:,.2f}")
    
    def _load_config(self, path):
        """Load YAML config."""
        import yaml
        
        config_path = Path(__file__).parent / path
        with open(config_path) as f:
            return yaml.safe_load(f)
    
    def run_once(self):
        """Run one iteration of the trading loop."""
        try:
            # 1. Get market data
            market_data = self.data_feed.get_market_data(
                self.paper_engine.balance
            )
            
            if not market_data:
                logger.warning("No market data available")
                return
            
            current_price = market_data.get('15m', {}).get('current_price')
            if not current_price:
                logger.warning("No current price")
                return
            
            # 2. Update existing positions
            for pos in list(self.paper_engine.positions):
                if pos['status'] == 'open':
                    result = self.paper_engine.update_position(pos['id'], current_price)
                    if result in ['closed', 'liquidated']:
                        logger.info(f"Position #{pos['id']} {result}")
            
            # 3. Apply funding rate (every 8 hours simulated)
            self.paper_engine.apply_funding(current_price, 0.0001)
            
            # 4. Check risk limits
            risk_status = self.paper_engine.check_risk_limits()
            if risk_status != 'ok':
                logger.warning(f"Risk limit breached: {risk_status}")
                # Could close all positions here
            
            # 5. Berry analyzes market
            berry_analysis = self.berry.analyze_market(
                market_data,
                [{'id': p['id'], 'side': p['side'], 'pnl': p['unrealized_pnl']} 
                 for p in self.paper_engine.positions if p['status'] == 'open']
            )
            
            # 6. Chris looks for entries (if not at max positions)
            open_count = len([p for p in self.paper_engine.positions if p['status'] == 'open'])
            max_positions = self.config['strategy'].get('max_positions', 2)
            
            if open_count < max_positions:
                chris_signal = self.chris.analyze_entry(market_data, berry_analysis)
                
                if chris_signal and chris_signal.get('side') != 'none':
                    # 7. Berry approves trade
                    approval = self.berry.approve_trade(chris_signal, berry_analysis)
                    
                    if approval['approved']:
                        # 8. Execute paper trade
                        position = self.paper_engine.open_position(chris_signal)
                        
                        if position:
                            logger.info(f"NEW TRADE: {chris_signal['side'].upper()} "
                                       f"@ ${chris_signal['entry_price']:,.2f}")
                            logger.info(f"  SL: ${chris_signal['stop_loss']:,.2f}")
                            logger.info(f"  TP: ${chris_signal['take_profit']:,.2f}")
                            logger.info(f"  Size: {chris_signal['size']:.6f} BTC")
                            logger.info(f"  Berry: {approval['reason']}")
                            logger.info(f"  Chris: {chris_signal['reasoning']}")
                    else:
                        logger.info(f"Trade vetoed: {approval['reason']}")
            
            # 9. Print status periodically
            if datetime.now().minute % 15 == 0:  # Every 15 minutes
                self.paper_engine.print_status()
            
        except Exception as e:
            logger.error(f"Error in trading loop: {e}", exc_info=True)
    
    def run(self, interval_seconds=60):
        """Run the bot continuously."""
        self.running = True
        logger.info(f"Starting paper trading loop (interval: {interval_seconds}s)")
        
        # Print initial status
        self.paper_engine.print_status()
        
        # Print Berry's first analysis
        market_data = self.data_feed.get_market_data(self.paper_engine.balance)
        berry_analysis = self.berry.analyze_market(market_data, [])
        print(f"\nBerry's Analysis: {berry_analysis['summary']}")
        print(f"  Bias: {berry_analysis['bias']}")
        print(f"  Confidence: {berry_analysis['confidence']}%")
        if berry_analysis.get('risk_warnings'):
            for w in berry_analysis['risk_warnings']:
                print(f"  ⚠️  {w}")
        print()
        
        try:
            while self.running:
                self.run_once()
                time.sleep(interval_seconds)
        except KeyboardInterrupt:
            logger.info("Bot stopped by user")
            self.running = False
        
        # Final status
        self.paper_engine.print_status()
        
        # Export results
        self.paper_engine.export_journal('paper_trades.csv')
        self.paper_engine.export_equity_curve('paper_equity_curve.csv')
        
        logger.info("Paper trading session complete")
    
    def status(self):
        """Show current status."""
        self.paper_engine.print_status()
        
        # Show Berry's latest analysis
        if self.berry.last_analysis:
            print("\nBerry's Latest Analysis:")
            print(f"  {self.berry.last_analysis['summary']}")
            print(f"  Bias: {self.berry.last_analysis['bias']}")
            print(f"  Confidence: {self.berry.last_analysis['confidence']}%")
        
        # Show Chris's latest signal
        if self.chris.last_signal:
            print("\nChris's Latest Signal:")
            print(f"  {json.dumps(self.chris.last_signal, indent=2, default=str)}")


# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='DoopieCash Paper Trading Bot')
    parser.add_argument('--status', action='store_true', help='Show current status')
    parser.add_argument('--backtest', action='store_true', help='Run backtest only')
    parser.add_argument('--interval', type=int, default=60, help='Update interval (seconds)')
    parser.add_argument('--config', type=str, default='config/paper_trading_config.yaml',
                       help='Config file path')
    
    args = parser.parse_args()
    
    bot = PaperTradingBot(args.config)
    
    if args.status:
        bot.status()
    elif args.backtest:
        print("Running backtest...")
        # Import and run backtest
        from run_simple_backtest import quick_backtest
        quick_backtest('data/btcusdt_15m.csv')
    else:
        bot.run(args.interval)


if __name__ == '__main__':
    main()
