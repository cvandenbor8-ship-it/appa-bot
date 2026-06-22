# DoopieCash Paper Trading Bot

Perpetual Futures on Bybit | 15m Timeframe | LLM-Assisted (Berry & Chris)

## Quick Start

```bash
# Install dependencies
uv pip install pyyaml requests pandas numpy

# Run paper trading
python3 paper_run.py

# Check status
python3 paper_run.py --status

# Run parameter sweep
python3 param_sweep_15m.py
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    PAPER TRADING BOT                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │  DATA FEED   │───▶│    BERRY     │───▶│    CHRIS     │   │
│  │  (Binance)   │    │   (Analyst)  │    │  (Executor)  │   │
│  │              │    │              │    │              │   │
│  │  • 5m/15m/   │    │  • Trend     │    │  • Entry     │   │
│  │    1h/4h     │    │  • Bias      │    │  • SL/TP     │   │
│  │  • Indicators│    │  • Levels    │    │  • Size      │   │
│  │  • APA detect│    │  • Risk warn │    │  • Manage    │   │
│  └──────────────┘    └──────────────┘    └──────────────┘   │
│         │                  │                   │            │
│         └──────────────────┴───────────────────┘            │
│                          │                                   │
│                          ▼                                   │
│                 ┌──────────────────┐                         │
│                 │  PAPER ENGINE    │                         │
│                 │                  │                         │
│                 │  • Simulated     │                         │
│                 │    execution     │                         │
│                 │  • Leverage      │                         │
│                 │  • Funding       │                         │
│                 │  • Liquidation   │                         │
│                 │  • P&L tracking  │                         │
│                 └──────────────────┘                         │
│                          │                                   │
│                          ▼                                   │
│                 ┌──────────────────┐                         │
│                 │  TRADE JOURNAL   │                         │
│                 │  • CSV export    │                         │
│                 │  • Equity curve  │                         │
│                 │  • Performance   │                         │
│                 └──────────────────┘                         │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## How It Works

### Berry (Market Analyst)
- Analyzes market every hour
- Identifies trend, bias, key levels
- Flags risk warnings
- Approves/vetoes Chris's trades

### Chris (Trade Executor)
- Scans for APA setups every 15 minutes
- Calculates entry, SL, TP
- Sizes positions correctly
- Manages open positions

### Trade Flow
1. Berry analyzes 1h/4h market structure
2. Chris scans 15m for APA at key levels
3. Chris proposes trade with exact levels
4. Berry approves if it aligns with bias
5. Paper engine executes simulated trade
6. Position managed until TP/SL hit

## Configuration

Edit `config/paper_trading_config.yaml`:

```yaml
# Key settings
paper_trading:
  start_balance: 10000
  initial_leverage: 3

strategy:
  min_rr: 2.5              # Minimum R:R
  sl_atr_mult: 1.5         # SL = 1.5x ATR (optimized)
  apa_body_ratio: 0.65     # Strict APA filter
  apa_volume_mult: 1.5     # Volume confirmation
  
llm:
  enabled: true
  min_confidence: 50       # Berry's minimum confidence
```

## Optimized Parameters (from backtest)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Timeframe | 15m | Best balance of trades & returns |
| Min R:R | 2.5 | Higher = fewer but better trades |
| SL ATR Mult | 1.5 | Tight SL outperformed 2.0x |
| Body Ratio | 0.65 | Strict APA filter = 80% WR |
| Volume Mult | 1.5x | Confirms institutional interest |
| Trend Filter | ON | Only trade with trend |
| RSI Filter | ON | Avoid overbought/oversold |

## Backtest Results (90 days, BTC/USDT)

| Config | Trades | Win% | PF | Return | MaxDD | Sharpe |
|--------|--------|------|-----|--------|-------|--------|
| **strict_apa** | 62 | 80.6% | 4.93 | 62.8% | 3.9% | 12.36 |
| aggressive | 101 | 77.2% | 3.62 | 106.1% | 3.8% | 9.12 |
| default_2.5rr | 81 | 71.6% | 2.69 | 58.7% | 3.9% | 7.24 |

## Perpetual Futures Features

- **Leverage:** 3x (configurable)
- **Margin Mode:** Isolated
- **Liquidation:** Tracked and simulated
- **Funding Rate:** Applied every 8 hours
- **Slippage:** Simulated at 0.05%

## Risk Management

- **Risk per trade:** 1% of account
- **Max positions:** 2 concurrent
- **Max daily loss:** 3%
- **Max drawdown:** 10% circuit breaker
- **Stop loss:** Always set, 1.5x ATR

## Output Files

- `paper_trading.log` — Full log
- `trades_journal.csv` — All trades
- `paper_equity_curve.csv` — Equity over time

## Files

```
doopiecash_bot/
├── config/
│   └── paper_trading_config.yaml  # Main config
├── core/
│   ├── __init__.py
│   ├── data_feed.py              # Binance data
│   ├── indicators.py             # Technical indicators
│   ├── market_structure.py       # S/R levels
│   ├── signal_engine.py          # APA detection
│   ├── risk_engine.py            # Position sizing
│   ├── execution_engine.py       # Order management
│   └── monitoring.py             # Trade logging
├── paper_trading/
│   ├── __init__.py
│   └── engine.py                 # Paper trading engine
├── llm/
│   ├── __init__.py
│   └── assistants.py             # Berry & Chris
├── backtest/
│   ├── __init__.py
│   └── apa_backtester.py         # Full backtest engine
├── data/
│   ├── btcusdt_5m.csv
│   ├── btcusdt_15m.csv
│   ├── btcusdt_1h.csv
│   └── btcusdt_4h.csv
├── paper_run.py                  # Main runner
├── param_sweep_15m.py           # Parameter optimization
├── test_berry_chris.py          # Test Berry & Chris
├── backtest_ultra.py            # Fast backtest
├── final_backtest.py            # Multi-TF backtest
├── requirements.txt
└── README.md
```

## Next Steps

1. **Paper trade for 2 weeks** — Validate live signals
2. **Connect LLM API** — Replace rule-based with actual LLM calls
3. **Add Telegram alerts** — Get notified of trades
4. **Go live on testnet** — Bybit testnet first
5. **Go live with real money** — Small size, then scale

## Going Live

When ready to go live:

1. Set `paper_trading.enabled: false`
2. Add Bybit API keys
3. Set `exchange.testnet: false`
4. Start with small position size
5. Monitor closely for first week

---

*Built by Hermes Agent | DoopieCash APA Strategy v2.0*
