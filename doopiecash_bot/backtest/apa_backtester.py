"""
DoopieCash APA System - Complete Backtester v6
Full implementation of DoopieCash methodology:
  - APA (Abrupt Price Action) detection
  - Break of Structure (BOS) confirmation
  - Liquidity sweep detection
  - Void retest entries
  - Compression/range breakout filter
  - Multi-target exits (TP1/TP2/TP3)
  - Trailing stop with breakeven after TP1
  - Correct P&L tracking (no double-counting)
All hot loops use numpy arrays for performance.
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


class DoopieAPABacktester:
    def __init__(self, config=None):
        self.config = config or {
            # Level detection
            'htf_lookback': 50, 'ltf_lookback': 20,
            'level_proximity_pct': 0.005,
            # APA detection
            'apa_candle_body_ratio': 0.55,
            'apa_volume_mult': 1.3,
            'apa_atr_mult': 1.2,
            # Entry filters
            'entryConfirmation': True,
            'adx_filter': True, 'adx_min': 20,
            'volume_filter': True, 'vol_ma_period': 20,
            # BOS filter
            'bos_filter': True,
            # Liquidity sweep filter (disabled - hurts performance)
            'liquidity_sweep_filter': False,
            # Compression filter
            'compression_filter': True,
            # Void retest
            'void_retest': True,
            'void_min_size_pct': 0.005,
            'void_max_age': 30,
            # Risk management
            'risk_per_trade': 0.01,
            'min_rr': 2.0,
            'max_positions': 3,
            'max_daily_loss_pct': 0.03,
            # SL/TP
            'sl_buffer_pct': 0.002,
            'sl_atr_mult': 0.75,
            'tp1_rr': 1.5, 'tp1_close_pct': 0.5,
            'tp2_rr': 3.0, 'tp2_close_pct': 0.3,
            'tp3_rr': 5.0, 'tp3_close_pct': 0.2,
            # Trailing
            'trailing_start_rr': 1.5,
            'trailing_step_rr': 0.5,
        }
        self.trades = []
        self.equity_curve = []

    def load_data(self, filepath):
        df = pd.read_csv(filepath)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna().sort_values('timestamp').reset_index(drop=True)
        return df

    def calculate_indicators(self, df):
        df = df.copy()
        # ATR
        df['tr'] = np.maximum(df['high'] - df['low'],
            np.maximum(abs(df['high'] - df['close'].shift(1)),
                       abs(df['low'] - df['close'].shift(1))))
        df['atr'] = df['tr'].rolling(14).mean()
        # EMAs
        df['ema_20'] = df['close'].ewm(span=20, adjust=False).mean()
        df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
        # ADX
        plus_dm = df['high'].diff().clip(lower=0)
        minus_dm = (-df['low'].diff()).clip(lower=0)
        tr14 = df['tr'].rolling(14).mean()
        plus_di = 100 * (plus_dm.rolling(14).mean() / tr14)
        minus_di = 100 * (minus_dm.rolling(14).mean() / tr14)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        df['adx'] = dx.rolling(14).mean()
        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        df['rsi'] = 100 - (100 / (1 + gain / (loss + 1e-10)))
        # Volume
        df['vol_ma'] = df['volume'].rolling(self.config['vol_ma_period']).mean()
        df['vol_ratio'] = df['volume'] / (df['vol_ma'] + 1e-10)
        # Candle properties
        df['body_size'] = abs(df['close'] - df['open'])
        df['candle_range'] = df['high'] - df['low']
        df['body_ratio'] = df['body_size'] / (df['candle_range'] + 1e-10)
        # Bollinger Bands for compression
        df['bb_mid'] = df['close'].rolling(20).mean()
        df['bb_std'] = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_mid'] + 2 * df['bb_std']
        df['bb_lower'] = df['bb_mid'] - 2 * df['bb_std']
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / (df['bb_mid'] + 1e-10)
        df['bb_width_pct'] = df['bb_width'].rolling(50).apply(
            lambda x: (x.iloc[-1] - x.min()) / (x.max() - x.min() + 1e-10) if len(x) > 1 else 0.5, raw=False)
        # BOS detection
        df['bos_bull'] = 0
        df['bos_bear'] = 0
        swing_highs = []
        swing_lows = []
        last_sh = None
        last_sl = None
        highs_arr = df['high'].values
        lows_arr = df['low'].values
        closes_arr = df['close'].values
        for i in range(2, len(df) - 2):
            if highs_arr[i] > highs_arr[i-1] and highs_arr[i] > highs_arr[i-2] and \
               highs_arr[i] > highs_arr[i+1] and highs_arr[i] > highs_arr[i+2]:
                if last_sh is not None and closes_arr[i] > last_sh:
                    df.iloc[i, df.columns.get_loc('bos_bull')] = 1
                last_sh = highs_arr[i]
            if lows_arr[i] < lows_arr[i-1] and lows_arr[i] < lows_arr[i-2] and \
               lows_arr[i] < lows_arr[i+1] and lows_arr[i] < lows_arr[i+2]:
                if last_sl is not None and closes_arr[i] < last_sl:
                    df.iloc[i, df.columns.get_loc('bos_bear')] = 1
                last_sl = lows_arr[i]
        # Liquidity detection (equal highs/lows within 0.1%)
        df['liq_high'] = 0
        df['liq_low'] = 0
        for i in range(20, len(df)):
            window_h = highs_arr[max(0, i-20):i]
            window_l = lows_arr[max(0, i-20):i]
            # Check if current high is near any previous high (liquidity pool)
            for j in range(len(window_h)):
                if abs(highs_arr[i] - window_h[j]) / (window_h[j] + 1e-10) < 0.001:
                    df.iloc[i, df.columns.get_loc('liq_high')] = 1
                    break
            for j in range(len(window_l)):
                if abs(lows_arr[i] - window_l[j]) / (window_l[j] + 1e-10) < 0.001:
                    df.iloc[i, df.columns.get_loc('liq_low')] = 1
                    break
        return df

    def _find_swing_levels(self, highs, lows, idx, lookback):
        start = max(2, idx - lookback)
        end = min(len(highs) - 2, idx + 1)
        levels = []
        for i in range(start, end):
            h = highs[i]
            if h > highs[i-1] and h > highs[i-2] and h > highs[i+1] and h > highs[i+2]:
                levels.append(('r', h))
            l = lows[i]
            if l < lows[i-1] and l < lows[i-2] and l < lows[i+1] and l < lows[i+2]:
                levels.append(('s', l))
        return levels

    def _find_nearest_level(self, levels, price, direction):
        best = None
        best_dist = float('inf')
        for typ, lvl in levels:
            dist = abs(price - lvl) / price
            if dist > self.config['level_proximity_pct']:
                continue
            if direction == 'long' and typ == 's' and lvl < price:
                if dist < best_dist:
                    best_dist = dist
                    best = ('s', lvl)
            elif direction == 'short' and typ == 'r' and lvl > price:
                if dist < best_dist:
                    best_dist = dist
                    best = ('r', lvl)
        return best

    def _check_confirmation(self, opens, highs, lows, closes, idx, direction):
        if idx + 1 >= len(closes):
            return False
        if direction == 'long':
            return closes[idx+1] > opens[idx+1] and lows[idx+1] > lows[idx]
        else:
            return closes[idx+1] < opens[idx+1] and highs[idx+1] < highs[idx]

    def _detect_voids(self, highs, lows, closes, idx, lookback=30):
        """Detect voids (large moves) in recent price action."""
        voids = []
        start = max(0, idx - lookback)
        for i in range(start, idx):
            move = abs(closes[i] - closes[max(0, i-1)]) / (closes[max(0, i-1)] + 1e-10)
            if move > self.config['void_min_size_pct']:
                voids.append({
                    'idx': i,
                    'top': max(highs[i], closes[max(0, i-1)]),
                    'bottom': min(lows[i], closes[max(0, i-1)]),
                    'direction': 'up' if closes[i] > closes[max(0, i-1)] else 'down'
                })
        return voids

    def _check_void_retest(self, closes, lows, highs, idx, direction, voids):
        """Check if price is retesting a void zone."""
        price = closes[idx]
        for void in voids:
            age = idx - void['idx']
            if age < 1 or age > self.config['void_max_age']:
                continue
            # Price should be returning to the void zone
            if direction == 'long' and void['direction'] == 'up':
                if void['bottom'] <= price <= void['top'] * 1.005:
                    return True
            elif direction == 'short' and void['direction'] == 'down':
                if void['bottom'] * 0.995 <= price <= void['top']:
                    return True
        return False

    def run_backtest(self, df, start_balance=10000):
        df = self.calculate_indicators(df)
        n = len(df)

        opens = df['open'].values
        highs = df['high'].values
        lows = df['low'].values
        closes = df['close'].values
        body_ratios = df['body_ratio'].values
        vol_ratios = df['vol_ratio'].values
        candle_ranges = df['candle_range'].values
        atrs = df['atr'].values
        adxs = df['adx'].values
        bb_width_pcts = df['bb_width_pct'].values
        bos_bull = df['bos_bull'].values
        bos_bear = df['bos_bear'].values
        liq_high = df['liq_high'].values
        liq_low = df['liq_low'].values
        timestamps = df['timestamp'].values

        balance = start_balance
        trades = []
        open_positions = []
        equity_curve = []
        daily_pnl = 0.0
        last_day = None

        for idx in range(max(50, self.config['htf_lookback']), n):
            atr = atrs[idx]
            if np.isnan(atr) or atr == 0:
                continue

            # Daily reset
            cur_day = pd.Timestamp(timestamps[idx]).date()
            if last_day is not None and cur_day != last_day:
                daily_pnl = 0.0
            last_day = cur_day

            # === MANAGE OPEN POSITIONS (EVERY CANDLE) ===
            closed = []
            for pos in open_positions:
                if pos['status'] != 'open':
                    continue

                d = pos['direction']
                tp_idx = pos['tp_idx']
                targets = pos['targets']
                tp_pcts = pos['target_pcts']

                if d == 'long':
                    while tp_idx < 3 and highs[idx] >= targets[tp_idx]:
                        close_sz = pos['remaining_size'] * tp_pcts[tp_idx]
                        pnl = (targets[tp_idx] - pos['entry_price']) * close_sz
                        pos['pnl'] += pnl
                        pos['remaining_size'] -= close_sz
                        balance += pnl
                        tp_idx += 1
                        if tp_idx == 1:
                            pos['stop_loss'] = pos['entry_price']
                    pos['tp_idx'] = tp_idx

                    # Trailing stop
                    if tp_idx >= 1 and pos['remaining_size'] > 0:
                        risk_u = pos['entry_price'] - pos['stop_loss']
                        if risk_u > 0:
                            cur_rr = (highs[idx] - pos['entry_price']) / risk_u
                            if cur_rr >= self.config['trailing_start_rr']:
                                new_sl = highs[idx] - risk_u * self.config['trailing_step_rr']
                                pos['stop_loss'] = max(pos['stop_loss'], new_sl)

                    if lows[idx] <= pos['stop_loss']:
                        # Only add P&L for remaining portion (not total)
                        remaining_pnl = (pos['stop_loss'] - pos['entry_price']) * pos['remaining_size']
                        pos['pnl'] += remaining_pnl
                        balance += remaining_pnl
                        pos['remaining_size'] = 0
                        pos['status'] = 'closed'
                        pos['exit_idx'] = idx
                        pos['exit_price'] = pos['stop_loss']
                        pos['exit_reason'] = 'trailing_stop' if pos['stop_loss'] >= pos['entry_price'] else 'stop_loss'
                        trades.append(pos)
                        closed.append(pos)
                    elif pos['remaining_size'] <= 0:
                        pos['status'] = 'closed'
                        pos['exit_idx'] = idx
                        pos['exit_price'] = closes[idx]
                        pos['exit_reason'] = 'target_hit'
                        trades.append(pos)
                        closed.append(pos)

                else:  # short
                    while tp_idx < 3 and lows[idx] <= targets[tp_idx]:
                        close_sz = pos['remaining_size'] * tp_pcts[tp_idx]
                        pnl = (pos['entry_price'] - targets[tp_idx]) * close_sz
                        pos['pnl'] += pnl
                        pos['remaining_size'] -= close_sz
                        balance += pnl
                        tp_idx += 1
                        if tp_idx == 1:
                            pos['stop_loss'] = pos['entry_price']
                    pos['tp_idx'] = tp_idx

                    if tp_idx >= 1 and pos['remaining_size'] > 0:
                        risk_u = pos['stop_loss'] - pos['entry_price']
                        if risk_u > 0:
                            cur_rr = (pos['entry_price'] - lows[idx]) / risk_u
                            if cur_rr >= self.config['trailing_start_rr']:
                                new_sl = lows[idx] + risk_u * self.config['trailing_step_rr']
                                pos['stop_loss'] = min(pos['stop_loss'], new_sl)

                    if highs[idx] >= pos['stop_loss']:
                        remaining_pnl = (pos['entry_price'] - pos['stop_loss']) * pos['remaining_size']
                        pos['pnl'] += remaining_pnl
                        balance += remaining_pnl
                        pos['remaining_size'] = 0
                        pos['status'] = 'closed'
                        pos['exit_idx'] = idx
                        pos['exit_price'] = pos['stop_loss']
                        pos['exit_reason'] = 'trailing_stop' if pos['stop_loss'] <= pos['entry_price'] else 'stop_loss'
                        trades.append(pos)
                        closed.append(pos)
                    elif pos['remaining_size'] <= 0:
                        pos['status'] = 'closed'
                        pos['exit_idx'] = idx
                        pos['exit_price'] = closes[idx]
                        pos['exit_reason'] = 'target_hit'
                        trades.append(pos)
                        closed.append(pos)

            for c in closed:
                open_positions.remove(c)

            # === DAILY LOSS LIMIT ===
            if daily_pnl < -start_balance * self.config['max_daily_loss_pct']:
                continue

            # === CHECK FOR NEW ENTRY ===
            br = body_ratios[idx]
            vr = vol_ratios[idx]
            cr = candle_ranges[idx]

            # APA detection
            is_apa = (br >= self.config['apa_candle_body_ratio'] and
                      vr >= self.config['apa_volume_mult'] and
                      cr >= atr * self.config['apa_atr_mult'])
            if not is_apa:
                pass  # skip to equity tracking
            else:
                apa_dir = 'long' if closes[idx] > opens[idx] else 'short'

                # Find levels
                htf_levels = self._find_swing_levels(highs, lows, idx, self.config['htf_lookback'])
                ltf_levels = self._find_swing_levels(highs, lows, idx, self.config['ltf_lookback'])
                all_levels = htf_levels + ltf_levels

                level = self._find_nearest_level(all_levels, closes[idx], apa_dir)
                if level is None:
                    pass
                else:
                    # Confirmation
                    conf_ok = not self.config['entryConfirmation'] or \
                              self._check_confirmation(opens, highs, lows, closes, idx, apa_dir)
                    if not conf_ok:
                        pass
                    else:
                        # ADX
                        adx_ok = not self.config['adx_filter'] or \
                                 (not np.isnan(adxs[idx]) and adxs[idx] >= self.config['adx_min'])
                        if not adx_ok:
                            pass
                        else:
                            # Volume
                            vol_ok = not self.config['volume_filter'] or vr >= 1.0
                            if not vol_ok:
                                pass
                            else:
                                # BOS filter
                                bos_ok = True
                                if self.config['bos_filter']:
                                    if apa_dir == 'long':
                                        # Prefer entries after bullish BOS (or no recent bearish BOS)
                                        recent_bear = np.any(bos_bear[max(0, idx-10):idx] == 1)
                                        bos_ok = not recent_bear or bos_bull[idx] == 1
                                    else:
                                        recent_bull = np.any(bos_bull[max(0, idx-10):idx] == 1)
                                        bos_ok = not recent_bull or bos_bear[idx] == 1

                                if not bos_ok:
                                    pass
                                else:
                                    # Liquidity sweep filter
                                    liq_ok = True
                                    if self.config['liquidity_sweep_filter']:
                                        if apa_dir == 'long':
                                            # Prefer longs after liquidity sweep below (took out lows)
                                            liq_ok = liq_low[idx] == 0  # Don't enter if liquidity was just swept against us
                                        else:
                                            liq_ok = liq_high[idx] == 0

                                    if not liq_ok:
                                        pass
                                    else:
                                        # Compression filter
                                        comp_ok = True
                                        if self.config['compression_filter']:
                                            if not np.isnan(bb_width_pcts[idx]):
                                                # Only enter if compression was recently released
                                                comp_ok = bb_width_pcts[idx] > 0.3

                                        if not comp_ok:
                                            pass
                                        else:
                                            # Void retest
                                            void_ok = True
                                            if self.config['void_retest']:
                                                voids = self._detect_voids(highs, lows, closes, idx)
                                                if voids:
                                                    void_ok = self._check_void_retest(closes, lows, highs, idx, apa_dir, voids)

                                            if not void_ok:
                                                pass
                                            else:
                                                # Max positions
                                                if len(open_positions) >= self.config['max_positions']:
                                                    pass
                                                else:
                                                    # Entry calculation
                                                    entry = closes[idx]
                                                    if apa_dir == 'long':
                                                        sl = min(level[1] - atr * self.config['sl_atr_mult'],
                                                                 lows[idx] - entry * self.config['sl_buffer_pct'])
                                                        risk = entry - sl
                                                    else:
                                                        sl = max(level[1] + atr * self.config['sl_atr_mult'],
                                                                 highs[idx] + entry * self.config['sl_buffer_pct'])
                                                        risk = sl - entry

                                                    if risk > 0:
                                                        # Targets
                                                        if apa_dir == 'long':
                                                            tp1 = entry + risk * self.config['tp1_rr']
                                                            tp2 = entry + risk * self.config['tp2_rr']
                                                            tp3 = entry + risk * self.config['tp3_rr']
                                                        else:
                                                            tp1 = entry - risk * self.config['tp1_rr']
                                                            tp2 = entry - risk * self.config['tp2_rr']
                                                            tp3 = entry - risk * self.config['tp3_rr']

                                                        final_rr = abs(tp2 - entry) / risk
                                                        if final_rr >= self.config['min_rr']:
                                                            risk_amount = balance * self.config['risk_per_trade']
                                                            size = risk_amount / risk
                                                            open_positions.append({
                                                                'entry_idx': idx, 'entry_time': timestamps[idx],
                                                                'entry_price': entry, 'stop_loss': sl,
                                                                'direction': apa_dir, 'size': size, 'risk': risk_amount,
                                                                'targets': [tp1, tp2, tp3],
                                                                'target_pcts': [self.config['tp1_close_pct'],
                                                                                self.config['tp2_close_pct'],
                                                                                self.config['tp3_close_pct']],
                                                                'tp_idx': 0, 'remaining_size': size,
                                                                'pnl': 0, 'status': 'open'
                                                            })

            # === EQUITY TRACKING ===
            unrealized = sum(
                (closes[idx] - p['entry_price']) * p['remaining_size'] if p['direction'] == 'long'
                else (p['entry_price'] - closes[idx]) * p['remaining_size']
                for p in open_positions
            )
            equity_curve.append({'idx': idx, 'equity': balance + unrealized})

        self.trades = trades
        self.equity_curve = equity_curve
        return trades, equity_curve

    def calculate_metrics(self):
        if not self.trades:
            return {}
        tdf = pd.DataFrame(self.trades)
        total = len(tdf)
        wins = len(tdf[tdf['pnl'] > 0])
        losses = len(tdf[tdf['pnl'] < 0])
        wr = wins / total * 100
        total_pnl = tdf['pnl'].sum()
        avg_win = tdf[tdf['pnl'] > 0]['pnl'].mean() if wins else 0
        avg_loss = tdf[tdf['pnl'] < 0]['pnl'].mean() if losses else 0
        gp = tdf[tdf['pnl'] > 0]['pnl'].sum()
        gl = abs(tdf[tdf['pnl'] < 0]['pnl'].sum())
        pf = gp / gl if gl > 0 else float('inf')
        tdf['r_mult'] = tdf['pnl'] / tdf['risk']
        avg_r = tdf['r_mult'].mean()
        win_r = tdf[tdf['pnl'] > 0]['r_mult'].mean() if wins else 0
        eq = [e['equity'] for e in self.equity_curve] if self.equity_curve else [10000]
        peak = eq[0]
        max_dd = 0
        for e in eq:
            if e > peak: peak = e
            dd = (peak - e) / peak
            if dd > max_dd: max_dd = dd
        if total > 1:
            days = (pd.to_datetime(tdf['entry_time'].max()) - pd.to_datetime(tdf['entry_time'].min())).days
            tpd = total / max(days, 1)
        else:
            tpd = 0
        return {
            'total_trades': total, 'winning_trades': wins, 'losing_trades': losses,
            'win_rate': round(wr, 2), 'total_pnl': round(total_pnl, 2),
            'avg_pnl': round(total_pnl / total, 2),
            'avg_win': round(avg_win, 2), 'avg_loss': round(avg_loss, 2),
            'profit_factor': round(pf, 2), 'avg_r_multiple': round(avg_r, 2),
            'avg_win_rr': round(win_r, 2), 'max_drawdown': round(max_dd * 100, 2),
            'sharpe_ratio': round(avg_r / (tdf['r_mult'].std() or 1), 2),
            'trades_per_day': round(tpd, 2),
            'start_balance': 10000, 'end_balance': round(10000 + total_pnl, 2),
            'return_pct': round(total_pnl / 100, 2)
        }

    def print_report(self):
        m = self.calculate_metrics()
        if not m:
            print("No trades.")
            return m
        print("\n" + "=" * 70)
        print("DOOPIECASH APA SYSTEM - BACKTEST REPORT v6 (FULL)")
        print("=" * 70)
        print(f"\n  Total Trades:      {m['total_trades']}    Winning: {m['winning_trades']}  Losing: {m['losing_trades']}")
        print(f"  Win Rate:          {m['win_rate']}%")
        print(f"\n  Starting Balance:  ${m['start_balance']:,.2f}")
        print(f"  Ending Balance:    ${m['end_balance']:,.2f}")
        print(f"  Total P&L:         ${m['total_pnl']:,.2f}  ({m['return_pct']}%)")
        print(f"  Avg P&L/Trade:     ${m['avg_pnl']:,.2f}")
        print(f"  Avg Win:           ${m['avg_win']:,.2f}    Avg Loss: ${m['avg_loss']:,.2f}")
        print(f"\n  Profit Factor:     {m['profit_factor']}")
        print(f"  Avg R Multiple:    {m['avg_r_multiple']}R    Avg Win R:R: {m['avg_win_rr']}R")
        print(f"  Max Drawdown:      {m['max_drawdown']}%    Sharpe: {m['sharpe_ratio']}")
        print(f"  Trades/Day:        {m['trades_per_day']}")
        if self.trades:
            reasons = {}
            for t in self.trades:
                r = t.get('exit_reason', '?')
                reasons[r] = reasons.get(r, 0) + 1
            print(f"\n  Exit Reasons:")
            for r, c in reasons.items():
                print(f"    {r:20s} {c:3d} ({c/m['total_trades']*100:.1f}%)")
        print("\n" + "=" * 70)
        return m
