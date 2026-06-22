"""
DoopieCash Live Paper Trader
- Fetches real-time BTC/USDT data from Binance (no auth needed)
- Runs APA strategy with optimized config (no look-ahead)
- Logs all signals and trades to JSON
- Run: python3 live_paper_trader.py [--once] [--interval 300]
"""
import sys, os, json, time, logging, argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest.apa_backtester import DoopieAPABacktester

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler('live_paper_trader.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('paper')

TRADES_FILE = Path(__file__).parent.parent / 'paper_trades.json'
EQUITY_FILE = Path(__file__).parent.parent / 'paper_equity.json'

# Telegram config
TG_BOT_TOKEN = '8955648594:AAGv2ByvFAkuwEgecRNSlPOAt0kXv6h0BW8'
TG_CHAT_ID = '459016763'


def send_telegram(text):
    """Send a Telegram message."""
    import requests
    try:
        url = f'https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage'
        requests.post(url, json={'chat_id': TG_CHAT_ID, 'text': text,
                                 'parse_mode': 'HTML'}, timeout=10)
    except Exception as e:
        logger.error(f"Telegram send failed: {e}")


# Optimized config from backtest
OPTIMIZED_CONFIG = {
    "apa_candle_body_ratio": 0.5,
    "apa_volume_mult": 1.2,
    "apa_atr_mult": 1.0,
    "level_proximity_pct": 0.008,
    "level_proximity_htf": 0.012,
    "htf_lookback": 50,
    "ltf_lookback": 20,
    "sl_atr_mult": 1.0,
    "sl_buffer_pct": 0.002,
    "min_rr": 1.5,
    "adx_min": 20,
    "void_enabled": True,
    "void_lookback": 20,
    "liquidity_sweep_enabled": True,
    "compression_enabled": True,
    "bos_enabled": True,
    "bos_require_trend_align": False,
    "entryConfirmation": False,
    "risk_per_trade": 0.01,
    "max_positions": 2,
    "max_daily_loss_pct": 0.03,
    "max_drawdown_pct": 0.05,
    "cooldown_after_loss": 2,
    "tp1_rr": 1.5,
    "tp2_rr": 3.0,
    "tp3_rr": 5.0,
    "tp1_close_pct": 0.5,
    "tp2_close_pct": 0.3,
    "tp3_close_pct": 0.2,
    "trailing_enabled": True,
    "trailing_start_rr": 1.5,
    "trailing_step_rr": 0.5,
    "adx_filter": True,
    "volume_filter": True,
    "vol_ma_period": 20,
    "supply_demand_enabled": True,
}


def fetch_binance_klines(symbol='BTCUSDT', interval='15m', limit=200):
    """Fetch klines from Binance public API (no auth needed)."""
    import requests
    url = 'https://api.binance.com/api/v3/klines'
    params = {'symbol': symbol, 'interval': interval, 'limit': limit}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    df = pd.DataFrame(data, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_volume', 'trades', 'taker_buy_base',
        'taker_buy_quote', 'ignore'
    ])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]


def load_state():
    """Load persistent state (positions, equity)."""
    state_file = Path(__file__).parent.parent / 'paper_state.json'
    if state_file.exists():
        with open(state_file) as f:
            return json.load(f)
    return {
        'balance': 10000.0,
        'positions': [],
        'closed_trades': [],
        'equity_curve': [],
        'daily_pnl': 0.0,
        'last_date': None,
        'cooldown_until': 0,
    }


def save_state(state):
    state_file = Path(__file__).parent.parent / 'paper_state.json'
    with open(state_file, 'w') as f:
        json.dump(state, f, indent=2, default=str)


def fetch_multi_tf(symbol='BTCUSDT'):
    """Fetch 15m, 1h, 4h data for HTF level detection."""
    data = {}
    for tf in ['15m', '1h', '4h']:
        data[tf] = fetch_binance_klines(symbol, tf, 200)
    return data


def detect_apa_signal(df_15m, config):
    """
    Run APA strategy on live data.
    Returns: dict with signal info or None.
    This is a simplified version that uses the backtester's logic
    on the latest bar to check for a live signal.
    """
    bt = DoopieAPABacktester(config)

    # We need HTF data for level detection
    data = fetch_multi_tf()

    # Detect levels from HTF
    levels = []
    for tf in ['1h', '4h']:
        htf_df = data[tf]
        highs = htf_df['high'].values
        lows = htf_df['low'].values
        closes = htf_df['close'].values
        lookback = config['htf_lookback']

        for i in range(2, min(lookback, len(highs) - 2)):
            idx = len(highs) - 1 - i  # count backwards
            if idx < 2:
                break
            h = highs[idx]
            if (h > highs[idx-1] and h > highs[idx-2] and
                h > highs[idx+1] and h > highs[idx+2]):
                levels.append({
                    'price': h, 'type': 'resistance',
                    'strength': 1, 'htf': tf,
                    'age_bars': i
                })
            l = lows[idx]
            if (l < lows[idx-1] and l < lows[idx-2] and
                l < lows[idx+1] and l < lows[idx+2]):
                levels.append({
                    'price': l, 'type': 'support',
                    'strength': 1, 'htf': tf,
                    'age_bars': i
                })

    # Check last bar on 15m for APA
    df = df_15m.copy()
    closes = df['close'].values
    opens = df['open'].values
    highs = df['high'].values
    lows = df['low'].values
    volumes = df['volume'].values

    # Calculate ATR
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(
            np.abs(highs[1:] - closes[:-1]),
            np.abs(lows[1:] - closes[:-1])
        )
    )
    atr = np.append([np.nan], pd.Series(tr).rolling(14).mean().values)

    # Volume MA
    vol_ma = pd.Series(volumes).rolling(20).mean().values

    # Check last bar (most recent closed candle)
    idx = len(closes) - 1
    if idx < 20:
        return None

    body = abs(closes[idx] - opens[idx])
    bar_range = highs[idx] - lows[idx]
    if bar_range == 0:
        return None

    body_ratio = body / bar_range
    vol_ratio = volumes[idx] / vol_ma[idx] if vol_ma[idx] > 0 else 0
    cur_atr = atr[idx] if not np.isnan(atr[idx]) else bar_range

    # APA criteria
    is_apa = (
        body_ratio > config['apa_candle_body_ratio'] and
        vol_ratio > config['apa_volume_mult'] and
        bar_range > cur_atr * config['apa_atr_mult']
    )

    if not is_apa:
        return None

    # Determine direction
    direction = 'long' if closes[idx] > opens[idx] else 'short'
    price = closes[idx]

    # Find nearest level
    nearest_level = None
    min_dist = float('inf')
    proximity_pct = config['level_proximity_pct']

    for level in levels:
        dist = abs(price - level['price']) / price
        if dist < proximity_pct and dist < min_dist:
            min_dist = dist
            nearest_level = level

    if nearest_level is None:
        return None

    # Calculate SL/TP
    if direction == 'long':
        sl = price - cur_atr * config['sl_atr_mult']
        tp1 = price + cur_atr * config['tp1_rr'] * config['sl_atr_mult']
        tp2 = price + cur_atr * config['tp2_rr'] * config['sl_atr_mult']
    else:
        sl = price + cur_atr * config['sl_atr_mult']
        tp1 = price - cur_atr * config['tp1_rr'] * config['sl_atr_mult']
        tp2 = price - cur_atr * config['tp2_rr'] * config['sl_atr_mult']

    risk = abs(price - sl)
    reward = abs(tp1 - price)
    rr = reward / risk if risk > 0 else 0

    if rr < config['min_rr']:
        return None

    return {
        'timestamp': str(df['timestamp'].iloc[idx]),
        'direction': direction,
        'entry_price': price,
        'stop_loss': sl,
        'tp1': tp1,
        'tp2': tp2,
        'rr_ratio': rr,
        'level': nearest_level['price'],
        'level_type': nearest_level['type'],
        'body_ratio': body_ratio,
        'vol_ratio': vol_ratio,
        'atr': cur_atr,
    }


def run_once(state, config):
    """Run one iteration: check for signals, manage positions."""
    now = datetime.utcnow()
    today = now.strftime('%Y-%m-%d')

    # Reset daily PnL
    if state['last_date'] != today:
        state['daily_pnl'] = 0.0
        state['last_date'] = today

    # Fetch latest data
    try:
        df = fetch_binance_klines('BTCUSDT', '15m', 200)
        current_price = df['close'].iloc[-1]
    except Exception as e:
        logger.error(f"Failed to fetch data: {e}")
        return state

    # Check daily loss limit
    if state['daily_pnl'] < -config['max_daily_loss_pct'] * state['balance']:
        logger.warning(f"Daily loss limit hit: ${state['daily_pnl']:.2f}")
        return state

    # Check cooldown
    if now.timestamp() < state['cooldown_until']:
        logger.info("In cooldown period, skipping signals")
        return state

    # Manage existing positions
    closed_any = False
    for pos in list(state['positions']):
        if pos['status'] == 'open':
            hit_sl = False
            hit_tp = False

            if pos['direction'] == 'long':
                if current_price <= pos['stop_loss']:
                    hit_sl = True
                elif current_price >= pos['tp1']:
                    hit_tp = True
            else:
                if current_price >= pos['stop_loss']:
                    hit_sl = True
                elif current_price <= pos['tp1']:
                    hit_tp = True

            if hit_sl or hit_tp:
                pnl = 0
                if hit_sl:
                    pnl = -(abs(pos['entry'] - pos['stop_loss']) / pos['entry'] * 100)
                    logger.info(f"❌ SL HIT: {pos['direction'].upper()} "
                              f"entry={pos['entry']:.2f} sl={pos['stop_loss']:.2f} "
                              f"exit={current_price:.2f} pnl={pnl:.2f}%")
                    send_telegram(f"❌ <b>SL HIT</b> {pos['direction'].upper()}\n"
                                 f"Entry: ${pos['entry']:,.2f}\n"
                                 f"SL: ${pos['stop_loss']:,.2f}\n"
                                 f"Exit: ${current_price:,.2f}\n"
                                 f"PnL: <b>{pnl:.2f}%</b>")
                else:
                    pnl = (abs(pos['tp1'] - pos['entry']) / pos['entry'] * 100)
                    logger.info(f"✅ TP HIT: {pos['direction'].upper()} "
                              f"entry={pos['entry']:.2f} tp={pos['tp1']:.2f} "
                              f"exit={current_price:.2f} pnl={pnl:.2f}%")
                    send_telegram(f"✅ <b>TP HIT</b> {pos['direction'].upper()}\n"
                                 f"Entry: ${pos['entry']:,.2f}\n"
                                 f"TP: ${pos['tp1']:,.2f}\n"
                                 f"Exit: ${current_price:,.2f}\n"
                                 f"PnL: <b>+{pnl:.2f}%</b>")

                pos['status'] = 'closed'
                pos['exit_price'] = current_price
                pos['exit_time'] = str(now)
                pos['pnl_pct'] = pnl
                state['closed_trades'].append(pos)
                state['balance'] *= (1 + pnl / 100)
                state['daily_pnl'] += pnl / 100 * state['balance']
                closed_any = True

                if pnl < 0:
                    state['cooldown_until'] = now.timestamp() + config['cooldown_after_loss'] * 900

    state['positions'] = [p for p in state['positions'] if p['status'] == 'open']

    # Check for new signals
    open_count = len(state['positions'])
    if open_count < config['max_positions']:
        signal = detect_apa_signal(df, config)
        if signal:
            # Calculate position size
            risk_amount = state['balance'] * config['risk_per_trade']
            sl_distance = abs(signal['entry_price'] - signal['stop_loss'])
            size = risk_amount / sl_distance if sl_distance > 0 else 0

            position = {
                'id': len(state['closed_trades']) + open_count + 1,
                'status': 'open',
                'direction': signal['direction'],
                'entry': signal['entry_price'],
                'stop_loss': signal['stop_loss'],
                'tp1': signal['tp1'],
                'tp2': signal['tp2'],
                'size': size,
                'entry_time': str(now),
                'signal': signal,
            }
            state['positions'].append(position)

            logger.info(f"🟢 NEW SIGNAL: {signal['direction'].upper()} "
                       f"@ ${signal['entry_price']:,.2f}")
            logger.info(f"   SL: ${signal['stop_loss']:,.2f} | "
                       f"TP1: ${signal['tp1']:,.2f} | "
                       f"RR: {signal['rr_ratio']:.1f}")
            logger.info(f"   Level: {signal['level_type']} @ ${signal['level']:,.2f}")
            send_telegram(f"🟢 <b>NEW SIGNAL</b> {signal['direction'].upper()}\n"
                         f"Entry: ${signal['entry_price']:,.2f}\n"
                         f"SL: ${signal['stop_loss']:,.2f}\n"
                         f"TP1: ${signal['tp1']:,.2f}\n"
                         f"RR: {signal['rr_ratio']:.1f}\n"
                         f"Level: {signal['level_type']} @ ${signal['level']:,.2f}")

    # Record equity
    total_equity = state['balance']
    for pos in state['positions']:
        if pos['direction'] == 'long':
            unrealized = (current_price - pos['entry']) / pos['entry'] * 100
        else:
            unrealized = (pos['entry'] - current_price) / pos['entry'] * 100
        total_equity *= (1 + unrealized / 100)

    state['equity_curve'].append({
        'time': str(now),
        'equity': total_equity,
        'balance': state['balance'],
        'price': current_price,
        'open_positions': len(state['positions']),
    })

    return state


def print_summary(state):
    """Print current status."""
    n_trades = len(state['closed_trades'])
    wins = sum(1 for t in state['closed_trades'] if t.get('pnl_pct', 0) > 0)
    losses = n_trades - wins
    wr = (wins / n_trades * 100) if n_trades > 0 else 0

    print(f"\n{'='*60}")
    print(f"  PAPER TRADING STATUS")
    print(f"{'='*60}")
    print(f"  Balance:    ${state['balance']:,.2f}")
    print(f"  Trades:     {n_trades} (W:{wins} L:{losses})")
    print(f"  Win Rate:   {wr:.1f}%")
    print(f"  Open Pos:   {len(state['positions'])}")
    for pos in state['positions']:
        print(f"    {pos['direction'].upper()} @ {pos['entry']:.2f} "
              f"SL={pos['stop_loss']:.2f} TP1={pos['tp1']:.2f}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='DoopieCash Live Paper Trader')
    parser.add_argument('--once', action='store_true', help='Run once and exit')
    parser.add_argument('--interval', type=int, default=300,
                       help='Check interval in seconds (default: 300 = 5min)')
    parser.add_argument('--status', action='store_true', help='Show status only')
    args = parser.parse_args()

    state = load_state()
    config = OPTIMIZED_CONFIG

    if args.status:
        print_summary(state)
        return

    logger.info(f"Starting Live Paper Trader | Balance: ${state['balance']:,.2f}")
    logger.info(f"Config: body={config['apa_candle_body_ratio']} vol={config['apa_volume_mult']} "
               f"prox={config['level_proximity_pct']} sl_atr={config['sl_atr_mult']} adx={config['adx_min']}")

    if args.once:
        state = run_once(state, config)
        save_state(state)
        print_summary(state)
        return

    try:
        while True:
            state = run_once(state, config)
            save_state(state)
            print_summary(state)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        logger.info("Stopped by user")
        save_state(state)
        print_summary(state)


if __name__ == '__main__':
    main()
