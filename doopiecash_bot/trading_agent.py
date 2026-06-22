#!/usr/bin/env python3
"""
DoopieCash Autonomous Paper Trading Agent
Runs Berry (analyst) + Chris (executor) as a continuous background process.
No external LLM API needed — uses rule-based logic from backtest optimization.
Logs all activity to paper_agent.log and trades to trades.csv.
"""

import time
import json
import csv
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import requests
import pandas as pd
import numpy as np

# Telegram config
TG_BOT_TOKEN = "8955648594:***"
TG_CHAT_ID = 459016763

from notifications import TelegramNotifier

# ============================================================
# LOGGING
# ============================================================
LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / "paper_agent.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("agent")

TRADES_CSV = LOG_DIR / "trades.csv"
STATUS_FILE = LOG_DIR / "status.json"
SIGNAL_LOG = LOG_DIR / "signals.json"


# ============================================================
# MARKET DATA FEED
# ============================================================
class MarketDataFeed:
    """Fetches real-time BTC/USDT data from Binance."""
    
    BASE_URL = "https://api.binance.com/api/v3"
    
    def __init__(self, symbol="BTCUSDT"):
        self.symbol = symbol
        self.cache = {}
        self.cache_time = {}
    
    def get_klines(self, interval="15m", limit=100):
        """Fetch klines with 30s cache."""
        cache_key = f"{interval}_{limit}"
        now = datetime.now()
        
        if cache_key in self.cache and (now - self.cache_time.get(cache_key, now)).seconds < 30:
            return self.cache[cache_key]
        
        try:
            r = requests.get(f"{self.BASE_URL}/klines", params={
                "symbol": self.symbol,
                "interval": interval,
                "limit": limit
            }, timeout=10)
            r.raise_for_status()
            data = r.json()
            
            df = pd.DataFrame(data, columns=[
                "timestamp", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades", "taker_buy_base",
                "taker_buy_quote", "ignore"
            ])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df[["timestamp", "open", "high", "low", "close", "volume"]]
            
            self.cache[cache_key] = df
            self.cache_time[cache_key] = now
            return df
            
        except Exception as e:
            logger.error(f"Klines fetch error: {e}")
            return self.cache.get(cache_key, pd.DataFrame())
    
    def get_price(self):
        """Get current price."""
        try:
            r = requests.get(f"{self.BASE_URL}/ticker/price", params={"symbol": self.symbol}, timeout=5)
            return float(r.json()["price"])
        except:
            return None
    
    def get_funding_rate(self):
        """Get current funding rate from Bybit-style API."""
        try:
            r = requests.get("https://fapi.binance.com/fapi/v1/fundingRate", 
                           params={"symbol": self.symbol, "limit": 1}, timeout=5)
            data = r.json()
            if data:
                return float(data[0]["fundingRate"])
        except:
            pass
        return 0.0001  # Default


# ============================================================
# TECHNICAL ANALYSIS
# ============================================================
class TechnicalAnalysis:
    """Calculate indicators and detect patterns."""
    
    @staticmethod
    def calculate(df):
        """Add all indicators to dataframe."""
        df = df.copy()
        
        # ATR
        df["tr"] = np.maximum(
            df["high"] - df["low"],
            np.maximum(
                abs(df["high"] - df["close"].shift(1)),
                abs(df["low"] - df["close"].shift(1))
            )
        )
        df["atr"] = df["tr"].rolling(14).mean()
        
        # EMAs
        df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
        df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
        df["ema_200"] = df["close"].ewm(span=200, adjust=False).mean()
        
        # RSI
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        df["rsi"] = 100 - (100 / (1 + gain / loss))
        
        # ADX
        plus_dm = df["high"].diff().clip(lower=0)
        minus_dm = (-df["low"].diff()).clip(lower=0)
        tr14 = df["tr"].rolling(14).mean()
        plus_di = 100 * (plus_dm.rolling(14).mean() / tr14)
        minus_di = 100 * (minus_dm.rolling(14).mean() / tr14)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        df["adx"] = dx.rolling(14).mean()
        
        # Volume
        df["vol_ma"] = df["volume"].rolling(20).mean()
        df["vol_ratio"] = df["volume"] / (df["vol_ma"] + 1e-10)
        
        # Body ratio
        df["body_ratio"] = abs(df["close"] - df["open"]) / (df["high"] - df["low"] + 1e-10)
        
        # Candle range
        df["candle_range"] = df["high"] - df["low"]
        
        return df.dropna()
    
    @staticmethod
    def detect_levels(df, lookback=20):
        """Detect support/resistance levels."""
        levels = []
        for i in range(lookback, len(df)):
            window = df.iloc[i-lookback:i+1]
            h = df.iloc[i]["high"]
            if h == window["high"].max():
                levels.append({"price": h, "type": "resistance"})
            l = df.iloc[i]["low"]
            if l == window["low"].min():
                levels.append({"price": l, "type": "support"})
        return levels
    
    @staticmethod
    def detect_apa(row):
        """Detect Abrupt Price Action."""
        return (
            row["body_ratio"] > 0.65 and
            row["vol_ratio"] > 1.5 and
            row["candle_range"] > row["atr"] * 1.2
        )


# ============================================================
# BERRY — MARKET ANALYST
# ============================================================
class BerryAnalyst:
    """
    Berry: Senior Market Analyst
    Analyzes macro trend, bias, key levels, risk warnings.
    """
    
    def analyze(self, price, htf_data, ltf_data):
        """Full market analysis."""
        # HTF trend (1h)
        htf_trend = "ranging"
        if htf_data["adx"].iloc[-1] > 25:
            if price > htf_data["ema_50"].iloc[-1]:
                htf_trend = "uptrend"
            else:
                htf_trend = "downtrend"
        
        # LTF trend (15m)
        ltf_trend = "ranging"
        if ltf_data["adx"].iloc[-1] > 25:
            if price > ltf_data["ema_50"].iloc[-1]:
                ltf_trend = "uptrend"
            else:
                ltf_trend = "downtrend"
        
        # Bias
        rsi = ltf_data["rsi"].iloc[-1]
        adx = ltf_data["adx"].iloc[-1]
        
        if htf_trend == "uptrend" and rsi < 70:
            bias = "long"
            confidence = min(85, 50 + adx)
        elif htf_trend == "downtrend" and rsi > 30:
            bias = "short"
            confidence = min(85, 50 + adx)
        else:
            bias = "neutral"
            confidence = max(20, 50 - adx)
        
        # Key levels
        levels = TechnicalAnalysis.detect_levels(htf_data, 20)
        nearest_support = None
        nearest_resistance = None
        min_dist_s = float("inf")
        min_dist_r = float("inf")
        
        for lev in levels:
            dist = abs(price - lev["price"]) / price
            if lev["type"] == "support" and dist < min_dist_s:
                min_dist_s = dist
                nearest_support = lev["price"]
            elif lev["type"] == "resistance" and dist < min_dist_r:
                min_dist_r = dist
                nearest_resistance = lev["price"]
        
        # Risk warnings
        warnings = []
        if rsi > 75:
            warnings.append("RSI overbought")
        if rsi < 25:
            warnings.append("RSI oversold")
        if adx < 15:
            warnings.append("Low ADX - choppy market")
        if ltf_data["vol_ratio"].iloc[-1] < 0.5:
            warnings.append("Low volume")
        
        return {
            "htf_trend": htf_trend,
            "ltf_trend": ltf_trend,
            "bias": bias,
            "confidence": confidence,
            "rsi": rsi,
            "adx": adx,
            "atr": ltf_data["atr"].iloc[-1],
            "ema_20": ltf_data["ema_20"].iloc[-1],
            "ema_50": ltf_data["ema_50"].iloc[-1],
            "nearest_support": nearest_support,
            "nearest_resistance": nearest_resistance,
            "warnings": warnings,
            "summary": f"HTF: {htf_trend}, LTF: {ltf_trend}, Bias: {bias}, RSI: {rsi:.1f}, ADX: {adx:.1f}"
        }
    
    def approve_trade(self, signal, analysis):
        """Approve or veto Chris's trade."""
        if analysis["bias"] == "neutral":
            return False, "Berry: Neutral bias - no trade"
        
        if signal["side"] != analysis["bias"]:
            return False, f"Berry: {signal['side']} conflicts with {analysis['bias']} bias"
        
        if analysis["confidence"] < 50:
            return False, f"Berry: Confidence too low ({analysis['confidence']:.0f}%)"
        
        if len(analysis["warnings"]) > 2:
            return False, f"Berry: Too many warnings ({len(analysis['warnings'])})"
        
        return True, f"Berry: Approved - {analysis['bias']} bias, {analysis['confidence']:.0f}% confidence"


# ============================================================
# CHRIS — TRADE EXECUTOR
# ============================================================
class ChrisExecutor:
    """
    Chris: Trade Execution Specialist
    Finds APA entries, calculates SL/TP, sizes positions.
    """
    
    def find_entry(self, ltf_data, analysis, balance, leverage=3):
        """Find trade entry."""
        price = ltf_data["close"].iloc[-1]
        atr = ltf_data["atr"].iloc[-1]
        rsi = ltf_data["rsi"].iloc[-1]
        
        # Check for APA
        last = ltf_data.iloc[-1]
        apa = TechnicalAnalysis.detect_apa(last)
        
        if not apa:
            return None
        
        apa_direction = "long" if last["close"] > last["open"] else "short"
        
        # Find nearest level
        levels = TechnicalAnalysis.detect_levels(ltf_data, 20)
        nearest = None
        min_dist = float("inf")
        for lev in levels:
            dist = abs(price - lev["price"]) / price
            if dist < 0.008 and dist < min_dist:
                min_dist = dist
                nearest = lev
        
        if not nearest:
            return None
        
        # Check alignment
        sl_mult = 1.5
        min_rr = 2.5
        
        if apa_direction == "long" and nearest["type"] == "support":
            entry = price
            sl = entry - atr * sl_mult
            tp = entry + (entry - sl) * min_rr
            risk_per_unit = entry - sl
        elif apa_direction == "short" and nearest["type"] == "resistance":
            entry = price
            sl = entry + atr * sl_mult
            tp = entry - (sl - entry) * min_rr
            risk_per_unit = sl - entry
        else:
            return None
        
        if risk_per_unit <= 0:
            return None
        
        # Position sizing
        risk_amount = balance * 0.01  # 1% risk
        size = risk_amount / risk_per_unit
        notional = size * entry
        max_notional = balance * leverage * 0.9
        
        if notional > max_notional:
            size = max_notional / entry
        
        return {
            "side": apa_direction,
            "entry_price": round(entry, 2),
            "stop_loss": round(sl, 2),
            "take_profit": round(tp, 2),
            "size": round(size, 6),
            "risk_amount": round(risk_amount, 2),
            "confidence": 75,
            "reasoning": f"APA {apa_direction} at {nearest['type']} ${nearest['price']:,.2f}, RSI={rsi:.1f}, ATR={atr:.2f}"
        }


# ============================================================
# PAPER TRADING ENGINE
# ============================================================
class PaperTradingEngine:
    """Simulates perpetual futures trading."""
    
    def __init__(self, balance=10000, leverage=3):
        self.balance = balance
        self.initial_balance = balance
        self.leverage = leverage
        self.positions = []
        self.trades = []
        self.peak_balance = balance
        self.max_drawdown = 0
        self.daily_pnl = 0
    
    def open_position(self, signal):
        """Open paper position."""
        margin = signal["size"] * signal["entry_price"] / self.leverage
        
        if margin > self.balance * 0.95:
            return None
        
        position = {
            "id": len(self.trades) + 1,
            "symbol": signal.get("symbol", "BTCUSDT"),
            "side": signal["side"],
            "entry_price": signal["entry_price"],
            "entry_time": datetime.now(),
            "size": signal["size"],
            "margin": margin,
            "stop_loss": signal["stop_loss"],
            "take_profit": signal["take_profit"],
            "unrealized_pnl": 0,
            "status": "open",
            "confidence": signal.get("confidence", 0),
            "reasoning": signal.get("reasoning", ""),
        }
        
        self.positions.append(position)
        self.balance -= margin
        return position
    
    def update_positions(self, current_price, symbol=None):
        """Update positions for a specific symbol, check SL/TP."""
        closed = []
        for pos in list(self.positions):
            if pos["status"] != "open":
                continue
            if symbol and pos.get("symbol") != symbol:
                continue
            
            # Calculate P&L
            if pos["side"] == "long":
                pos["unrealized_pnl"] = (current_price - pos["entry_price"]) * pos["size"]
            else:
                pos["unrealized_pnl"] = (pos["entry_price"] - current_price) * pos["size"]
            
            # Check SL
            if pos["side"] == "long" and current_price <= pos["stop_loss"]:
                self._close_position(pos, pos["stop_loss"], "stop_loss")
                closed.append(pos)
            elif pos["side"] == "short" and current_price >= pos["stop_loss"]:
                self._close_position(pos, pos["stop_loss"], "stop_loss")
                closed.append(pos)
            
            # Check TP
            elif pos["side"] == "long" and current_price >= pos["take_profit"]:
                self._close_position(pos, pos["take_profit"], "take_profit")
                closed.append(pos)
            elif pos["side"] == "short" and current_price <= pos["take_profit"]:
                self._close_position(pos, pos["take_profit"], "take_profit")
                closed.append(pos)
        
        return closed
    
    def _close_position(self, pos, exit_price, reason):
        """Close position and record trade."""
        if pos["side"] == "long":
            pnl = (exit_price - pos["entry_price"]) * pos["size"]
        else:
            pnl = (pos["entry_price"] - exit_price) * pos["size"]
        
        self.balance += pos["margin"] + pnl
        self.daily_pnl += pnl
        pos["status"] = "closed"
        pos["exit_price"] = exit_price
        pos["exit_time"] = datetime.now()
        pos["pnl"] = pnl
        pos["exit_reason"] = reason
        
        self.trades.append(pos)
        self.positions.remove(pos)
        
        if self.balance > self.peak_balance:
            self.peak_balance = self.balance
        dd = (self.peak_balance - self.balance) / self.peak_balance
        if dd > self.max_drawdown:
            self.max_drawdown = dd
    
    def get_status(self):
        """Get current status."""
        unrealized = sum(p["unrealized_pnl"] for p in self.positions if p["status"] == "open")
        wins = len([t for t in self.trades if t.get("pnl", 0) > 0])
        total = len(self.trades)
        
        return {
            "balance": self.balance,
            "equity": self.balance + unrealized,
            "unrealized_pnl": unrealized,
            "open_positions": len([p for p in self.positions if p["status"] == "open"]),
            "total_trades": total,
            "win_rate": (wins / total * 100) if total > 0 else 0,
            "daily_pnl": self.daily_pnl,
            "max_drawdown": self.max_drawdown * 100,
            "peak_balance": self.peak_balance,
        }


# ============================================================
# MAIN AGENT LOOP
# ============================================================

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SYMBOL_NAMES = {"BTCUSDT": "BTC", "ETHUSDT": "ETH", "SOLUSDT": "SOL"}

class PaperTradingAgent:
    """Autonomous paper trading agent with Berry & Chris. Multi-asset."""
    
    def __init__(self):
        self.feeds = {s: MarketDataFeed(s) for s in SYMBOLS}
        self.berry = BerryAnalyst()
        self.chris = ChrisExecutor()
        self.engine = PaperTradingEngine(balance=10000, leverage=3)
        self.ta = TechnicalAnalysis()
        self.notifier = TelegramNotifier(TG_BOT_TOKEN, TG_CHAT_ID)
        self.last_candle_times = {s: None for s in SYMBOLS}
        self.status = "starting"
        
        # Send startup message
        self.notifier.send(
            f"🤖 <b>DoopieCash Agent Started</b>\n\n"
            f"Balance: $10,000 | Leverage: 3x\n"
            f"Timeframe: 15m\n\n"
            f"📊 Monitoring:\n"
            + "\n".join([f"• {SYMBOL_NAMES[s]}/USDT" for s in SYMBOLS]) +
            f"\n\nBerry & Chris are watching the market..."
        )
    
    def run_cycle(self):
        """Run one complete trading cycle across all symbols."""
        try:
            # 1. Update existing positions with each symbol's price
            for symbol in SYMBOLS:
                price = self.feeds[symbol].get_price()
                if price:
                    closed = self.engine.update_positions(price, symbol)
                    for pos in closed:
                        name = SYMBOL_NAMES.get(pos["symbol"], pos["symbol"])
                        logger.info(f"CLOSED {name} #{pos['id']}: {pos['exit_reason']}, P&L=${pos['pnl']:+.2f}")
                        self._log_trade(pos)
                        self.notifier.on_trade_close(pos)
            
            # 2. Scan each symbol for new entries
            total_open = len([p for p in self.engine.positions if p["status"] == "open"])
            
            for symbol in SYMBOLS:
                if total_open >= 3:  # Max 3 positions total
                    break
                
                name = SYMBOL_NAMES.get(symbol, symbol)
                feed = self.feeds[symbol]
                
                price = feed.get_price()
                if not price:
                    continue
                
                htf_df = feed.get_klines("1h", 100)
                ltf_df = feed.get_klines("15m", 100)
                
                if htf_df.empty or ltf_df.empty:
                    continue
                
                htf = self.ta.calculate(htf_df)
                ltf = self.ta.calculate(ltf_df)
                
                if htf.empty or ltf.empty:
                    continue
                
                # Check if new 15m candle
                current_candle_time = ltf.iloc[-1]["timestamp"]
                new_candle = current_candle_time != self.last_candle_times.get(symbol)
                self.last_candle_times[symbol] = current_candle_time
                
                # Berry analyzes
                analysis = self.berry.analyze(price, htf, ltf)
                
                # Chris looks for entries on new candle
                if new_candle:
                    # Check if we already have a position on this symbol
                    has_position = any(
                        p["symbol"] == symbol and p["status"] == "open" 
                        for p in self.engine.positions
                    )
                    
                    if not has_position and total_open < 3:
                        signal = self.chris.find_entry(ltf, analysis, self.engine.balance)
                        
                        if signal:
                            signal["symbol"] = symbol
                            signal["name"] = name
                            
                            approved, reason = self.berry.approve_trade(signal, analysis)
                            logger.info(f"{name} Chris: {signal['side'].upper()} @ ${signal['entry_price']:,.2f}")
                            logger.info(f"  {reason}")
                            
                            if approved:
                                pos = self.engine.open_position(signal)
                                if pos:
                                    logger.info(f"OPENED {name} #{pos['id']}: {pos['side'].upper()} @ ${pos['entry_price']:,.2f}")
                                    self._log_trade_open(pos)
                                    self.notifier.on_trade_open(pos)
                                    total_open += 1
                            else:
                                self._log_signal(signal, "vetoed", reason)
            
            # 3. Build combined status
            prices = {}
            analyses = {}
            for symbol in SYMBOLS:
                p = self.feeds[symbol].get_price()
                if p:
                    prices[SYMBOL_NAMES[symbol]] = p
                    htf_df = self.feeds[symbol].get_klines("1h", 100)
                    ltf_df = self.feeds[symbol].get_klines("15m", 100)
                    if not htf_df.empty and not ltf_df.empty:
                        htf = self.ta.calculate(htf_df)
                        ltf = self.ta.calculate(ltf_df)
                        if not htf.empty and not ltf.empty:
                            a = self.berry.analyze(p, htf, ltf)
                            analyses[SYMBOL_NAMES[symbol]] = a.get("bias", "?")
            
            status = self.engine.get_status()
            status["prices"] = prices
            status["biases"] = analyses
            status["symbols"] = SYMBOLS
            status["timestamp"] = datetime.now().isoformat()
            status["status"] = "running"
            self.status = status
            
            self.notifier.on_pnl_change(status["balance"], status["unrealized_pnl"])
            self._save_status(status)
            
            return status
            
        except Exception as e:
            logger.error(f"Cycle error: {e}", exc_info=True)
            return None
    
    def _log_trade(self, pos):
        """Log closed trade to CSV."""
        file_exists = TRADES_CSV.exists()
        with open(TRADES_CSV, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["id", "side", "entry", "exit", "size", "pnl", "reason", "time"])
            writer.writerow([
                pos["id"], pos["side"], pos["entry_price"], 
                pos.get("exit_price", ""), pos["size"],
                round(pos.get("pnl", 0), 2), pos.get("exit_reason", ""),
                datetime.now().isoformat()
            ])
    
    def _log_trade_open(self, pos):
        """Log trade open."""
        file_exists = TRADES_CSV.exists()
        with open(TRADES_CSV, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["id", "side", "entry", "exit", "size", "pnl", "reason", "time"])
            writer.writerow([
                pos["id"], pos["side"], pos["entry_price"],
                "OPEN", pos["size"], 0, "entry",
                datetime.now().isoformat()
            ])
    
    def _log_signal(self, signal, action, reason):
        """Log signal to JSON."""
        signals = []
        if SIGNAL_LOG.exists():
            with open(SIGNAL_LOG) as f:
                signals = json.load(f)
        
        signals.append({
            "time": datetime.now().isoformat(),
            "signal": signal,
            "action": action,
            "reason": reason
        })
        
        # Keep last 100 signals
        signals = signals[-100:]
        with open(SIGNAL_LOG, "w") as f:
            json.dump(signals, f, indent=2, default=str)
    
    def _save_status(self, status):
        """Save status to JSON."""
        with open(STATUS_FILE, "w") as f:
            json.dump(status, f, indent=2, default=str)
    
    def print_status(self):
        """Print formatted status."""
        s = self.engine.get_status()
        print("\n" + "="*50)
        print("PAPER TRADING AGENT STATUS")
        print("="*50)
        print(f"  Balance:      ${s['balance']:>12,.2f}")
        print(f"  Equity:       ${s['equity']:>12,.2f}")
        print(f"  Unrealized:   ${s['unrealized_pnl']:>12,.2f}")
        print(f"  Positions:    {s['open_positions']:>12}")
        print(f"  Trades:       {s['total_trades']:>12}")
        print(f"  Win Rate:     {s['win_rate']:>11.1f}%")
        print(f"  Max DD:       {s['max_drawdown']:>11.2f}%")
        print(f"  Daily P&L:    ${s['daily_pnl']:>12,.2f}")
        print("-"*50)
        prices = s.get("prices", {})
        biases = s.get("biases", {})
        for name in ["BTC", "ETH", "SOL"]:
            p = prices.get(name, 0)
            b = biases.get(name, "?")
            print(f"  {name}: ${p:>10,.2f}  Bias: {b}")
        print("="*50)


def main():
    """Main entry point."""
    agent = PaperTradingAgent()
    
    print("\n" + "="*50)
    print("DOOPIECASH PAPER TRADING AGENT")
    print("Berry (Analyst) + Chris (Executor)")
    print("="*50)
    print(f"Started: {datetime.now()}")
    print(f"Balance: $10,000 | Leverage: 3x")
    print(f"Timeframe: 15m")
    print(f"Assets: BTC, ETH, SOL")
    print("="*50 + "\n")
    
    # Run first cycle immediately
    status = agent.run_cycle()
    if status:
        agent.print_status()
    
    # Continuous loop - check every 60 seconds
    logger.info("Starting continuous trading loop (60s interval)")
    
    while True:
        try:
            time.sleep(60)
            status = agent.run_cycle()
            
            # Print status every 15 minutes
            if datetime.now().minute % 15 == 0:
                agent.print_status()
                
        except KeyboardInterrupt:
            logger.info("Agent stopped by user")
            agent.print_status()
            break
        except Exception as e:
            logger.error(f"Loop error: {e}")
            time.sleep(30)


if __name__ == "__main__":
    main()
