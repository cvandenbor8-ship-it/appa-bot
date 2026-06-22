"""
DoopieCash Strategy v2 - Main Entry Point

A price action based trading bot with systematic risk management.
Based on DoopieCash methodology with quantitative improvements.

Usage:
    python main.py --mode paper              # Paper trading (default)
    python main.py --mode backtest           # Run backtest
    python main.py --mode live --config config/config.yaml  # Live trading
"""
import os
import sys
import time
import yaml
import logging
import argparse
from datetime import datetime, date

from doopiecash_bot.core.data_feed import DataFeed
from doopiecash_bot.core.signal_engine import SignalEngine, SignalType
from doopiecash_bot.core.risk_engine import RiskEngine
from doopiecash_bot.core.execution_engine import ExecutionEngine
from doopiecash_bot.core.monitoring import MonitoringEngine, TradeRecord
from doopiecash_bot.backtest.backtester import Backtester


def setup_logging(config: dict) -> logging.Logger:
    """Setup application logging."""
    log_dir = os.path.dirname(config['logging']['file'])
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, config['logging']['level']),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(config['logging']['file']),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger('DoopieBot')


class DoopieBot:
    """Main trading bot orchestrator."""

    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.logger = setup_logging(self.config)

        # Initialize components
        self.data_feed = DataFeed(self.config)
        self.signal_engine = SignalEngine(self.config['strategy'])
        self.risk_engine = RiskEngine(self.config['risk'])
        self.monitoring = MonitoringEngine(self.config['logging'])

        # Execution engine (only initialized for live/paper trading)
        if self.config['exchange'].get('testnet', True):
            self.execution = ExecutionEngine(self.data_feed.exchange)
        else:
            self.execution = None

        # State
        self.account_balance = 10000.0
        self.peak_balance = 10000.0
        self.is_running = False
        self.last_daily_reset = date.today()

    def update_balance(self):
        """Update account balance from exchange."""
        try:
            balance_data = self.data_feed.get_balance()
            if balance_data and 'total' in balance_data:
                usdt_balance = balance_data['total'].get('USDT', 0)
                if usdt_balance:
                    self.account_balance = float(usdt_balance)
                    self.peak_balance = max(self.peak_balance, self.account_balance)
                    self.monitoring.update_balance(self.account_balance)
        except Exception as e:
            self.logger.warning(f"Could not fetch balance: {e}")

    def calculate_drawdown(self) -> float:
        """Calculate current drawdown."""
        if self.peak_balance <= 0:
            return 0.0
        return (self.peak_balance - self.account_balance) / self.peak_balance

    def run_cycle(self):
        """Run one analysis cycle for all configured pairs."""
        # Check for daily reset
        today = date.today()
        if today != self.last_daily_reset:
            self.risk_engine.reset_daily()
            self.last_daily_reset = today
            self.logger.info("Daily risk counters reset")

        # Update balance
        self.update_balance()
        drawdown = self.calculate_drawdown()

        self.logger.info(
            f"Cycle | Balance: ${self.account_balance:.2f} | "
            f"Drawdown: {drawdown:.1%} | "
            f"Open positions: {len([p for p in self.risk_engine.open_positions if p.status == 'open'])}"
        )

        # Analyze each configured pair
        for symbol in self.config['trading']['pairs']:
            try:
                self._analyze_pair(symbol, drawdown)
            except Exception as e:
                self.logger.error(f"Error analyzing {symbol}: {e}", exc_info=True)

        # Check alerts
        risk_stats = self.risk_engine.get_stats()
        alerts = self.monitoring.check_alerts(risk_stats)
        for alert in alerts:
            self.logger.warning(alert)

    def _analyze_pair(self, symbol: str, drawdown: float):
        """Analyze a single trading pair."""
        # Format symbol for CCXT
        ccxt_symbol = symbol.replace('USDT', '/USDT') if '/' not in symbol else symbol

        # Fetch multi-timeframe data
        timeframes = self.config['trading']['timeframes']
        data = self.data_feed.fetch_multi_timeframe(ccxt_symbol, timeframes)

        if any(df.empty for df in data.values()):
            self.logger.debug(f"Insufficient data for {symbol}")
            return

        # Generate signal
        signal = self.signal_engine.analyze(
            data['htf'], data['mtf'], data['ltf'],
            symbol=symbol
        )

        if signal.signal == SignalType.NONE:
            self.logger.debug(f"{symbol}: {signal.reasoning}")
            return

        self.logger.info(f"\n{signal}")

        # Check risk
        can_trade, reason = self.risk_engine.can_trade(
            signal, self.account_balance, drawdown
        )

        if not can_trade:
            self.logger.info(f"  Trade rejected: {reason}")
            return

        # Calculate position size
        size = self.risk_engine.calculate_position_size(signal, self.account_balance)

        if size <= 0:
            self.logger.warning("  Position size is zero")
            return

        self.logger.info(f"  Position size: {size:.6f}")

        # Execute trade (paper or live)
        if self.execution:
            self._execute_trade(ccxt_symbol, signal, size)
        else:
            self.logger.info("  [PAPER] Trade would be executed here")

    def _execute_trade(self, symbol: str, signal, size: float):
        """Execute a trade on the exchange."""
        side = 'buy' if signal.signal == SignalType.LONG else 'sell'

        # Place entry order
        order = self.execution.place_limit_order(symbol, side, size, signal.entry_price)
        if not order:
            self.logger.error("  Failed to place entry order")
            return

        # Place stop-loss
        sl_side = 'sell' if side == 'buy' else 'buy'
        self.execution.place_stop_loss(symbol, sl_side, size, signal.stop_loss)

        # Place take-profit
        self.execution.place_take_profit(symbol, sl_side, size, signal.take_profit_1)

        # Create position in risk engine
        position = self.risk_engine.create_position(signal, size, time.time())

        self.logger.info(f"  Trade executed: {side} {size} {symbol}")

    def run(self, interval_seconds: int = 60):
        """Run the bot in a loop."""
        self.logger.info("="*50)
        self.logger.info("DoopieCash Strategy v2 Bot Starting")
        self.logger.info(f"Mode: {'LIVE' if self.execution else 'PAPER'}")
        self.logger.info(f"Pairs: {self.config['trading']['pairs']}")
        self.logger.info(f"Timeframes: {self.config['trading']['timeframes']}")
        self.logger.info(f"Risk per trade: {self.config['risk']['max_risk_per_trade']:.1%}")
        self.logger.info("="*50)

        self.is_running = True

        while self.is_running:
            try:
                self.run_cycle()
            except KeyboardInterrupt:
                self.logger.info("Bot stopped by user")
                self.is_running = False
                break
            except Exception as e:
                self.logger.error(f"Cycle error: {e}", exc_info=True)

            time.sleep(interval_seconds)

        # Print final report
        print(self.monitoring.generate_daily_report())


def run_backtest(config_path: str, initial_balance: float = 10000):
    """Run backtest mode."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    logger = setup_logger(config)
    logger.info("Running backtest...")

    backtester = Backtester(config)

    # In production, would fetch historical data from exchange
    # For now, generate synthetic data for demonstration
    logger.info("Generating synthetic data for demonstration...")

    np.random.seed(42)
    n = 1000
    dates = pd.date_range(start='2024-01-01', periods=n, freq='15min')
    price = 40000
    prices = [price]

    for _ in range(n - 1):
        change = np.random.normal(0, 0.002) * price
        price += change
        prices.append(max(price, 30000))

    df = pd.DataFrame({
        'open': prices,
        'high': [p * (1 + abs(np.random.normal(0, 0.001))) for p in prices],
        'low': [p * (1 - abs(np.random.normal(0, 0.001))) for p in prices],
        'close': prices,
        'volume': np.random.uniform(100, 1000, n)
    }, index=dates)

    # Run backtest (using same data for all timeframes for demo)
    result = backtester.run(df, df, df, initial_balance)

    # Print results
    print("\n" + "="*50)
    print("BACKTEST RESULTS")
    print("="*50)
    print(f"Total Trades: {result['total_trades']}")
    print(f"Win Rate: {result['win_rate']:.1%}")
    print(f"Profit Factor: {result['profit_factor']:.2f}")
    print(f"Average R: {result['avg_r']:.2f}")
    print(f"Max Drawdown: {result['max_drawdown']:.1%}")
    print(f"Sharpe Ratio: {result['sharpe_ratio']:.2f}")
    print(f"Risk of Ruin: {result['risk_of_ruin']:.2%}")
    print(f"Final Balance: ${result['final_balance']:.2f}")
    print(f"Return: {result['return_pct']:.1f}%")
    print(f"Exit Reasons: {result.get('exit_reasons', {})}")
    print("="*50)


def main():
    parser = argparse.ArgumentParser(description='DoopieCash Strategy v2 Bot')
    parser.add_argument('--config', default='config/config.yaml',
                        help='Path to config file')
    parser.add_argument('--mode', choices=['live', 'paper', 'backtest'],
                        default='paper', help='Trading mode')
    parser.add_argument('--interval', type=int, default=60,
                        help='Analysis interval in seconds')
    parser.add_argument('--balance', type=float, default=10000,
                        help='Starting balance for backtest')
    args = parser.parse_args()

    if args.mode == 'backtest':
        run_backtest(args.config, args.balance)
    else:
        bot = DoopieBot(args.config)
        bot.run(args.interval)


if __name__ == '__main__':
    main()
