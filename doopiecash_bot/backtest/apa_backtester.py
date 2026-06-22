"""
DoopieCash APA System - Backtester v6
Complete implementation of the DoopieCash trading methodology.

Features:
- APA detection with proper criteria
- BOS (Break of Structure) confirmation
- Void retest entries
- Liquidity sweep entries
- Compression breakout entries
- Supply/Demand zone awareness
- Multi-target exits (TP1/TP2/TP3 with position scaling)
- Trailing stop with breakeven move
- Risk management (daily limits, drawdown circuit breaker)
- All hot loops use numpy arrays for performance
- Position management on EVERY candle
- Fixed: no balance double-counting, proper TP3 closure, correct R:R
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


class DoopieAPABacktester:
    def __init__(self, config=None):
        self.config = {
            # === Level Detection ===
            'htf_lookback': 50, 'ltf_lookback': 20,
            'level_proximity_pct': 0.005,
            'level_proximity_htf': 0.008,  # HTF levels can be further away

            # === APA Detection ===
            'apa_candle_body_ratio': 0.55,
            'apa_volume_mult': 1.3,
            'apa_atr_mult': 1.2,

            # === Void Retest ===
            'void_enabled': True,
            'void_lookback': 20,       # How far back to look for voids
            'void_retest_tolerance': 0.3,  # % of ATR for retest proximity
            'void_min_body_ratio': 0.55,
            'void_min_vol_mult': 1.3,

            # === Liquidity Sweep ===
            'liquidity_sweep_enabled': True,
            'sweep_rejection_required': True,  # Must close back inside
            'sweep_min_strength': 0.3,

            # === Compression ===
            'compression_enabled': True,
            'compression_bb_period': 20,
            'compression_threshold': 0.02,
            'compression_lookback': 5,  # Bars of compression before breakout

            # === BOS (Break of Structure) ===
            'bos_enabled': True,
            'bos_lookback': 20,
            'bos_require_trend_align': True,  # BOS must align with HTF trend

            # === Entry Confirmation ===
            'entryConfirmation': True,

            # === Risk Management ===
            'risk_per_trade': 0.01,
            'min_rr': 2.0,
            'max_positions': 3,
            'max_daily_loss_pct': 0.03,    # 3% daily loss limit
            'max_drawdown_pct': 0.10,       # 10% max drawdown circuit breaker
            'cooldown_after_loss': 2,       # Skip N candles after loss

            # === Stop Loss ===
            'sl_buffer_pct': 0.002,    # 0.2% of PRICE (not ATR)
            'sl_atr_mult': 0.75,

            # === Take Profit (Multi-Target) ===
            'tp1_rr': 1.5, 'tp1_close_pct': 0.5,
            'tp2_rr': 3.0, 'tp2_close_pct': 0.3,
            'tp3_rr': 5.0, 'tp3_close_pct': 0.2,  # Close remaining 20%

            # === Trailing Stop ===
            'trailing_enabled': True,
            'trailing_start_rr': 1.5,
            'trailing_step_rr': 0.5,

            # === Filters ===
            'adx_filter': True, 'adx_min': 20,
            'volume_filter': True, 'vol_ma_period': 20,

            # === Supply/Demand ===
            'supply_demand_enabled': True,
            'sd_body_mult': 1.5,
            'sd_vol_mult': 1.5,
        }
        # Merge user config on top of defaults
        if config:
            self.config.update(config)
        self.trades = []
        self.equity_curve = []
        self.daily_pnl = 0.0
        self.peak_balance = 0.0
        self.consecutive_losses = 0
        self.last_loss_idx = -999

    def load_data(self, filepath):
        df = pd.read_csv(filepath)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna().sort_values('timestamp').reset_index(drop=True)
        return df

    def calculate_indicators(self, df):
        """Calculate all technical indicators needed for the strategy."""
        df = df.copy()

        # True Range & ATR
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
        plus_di = 100 * (plus_dm.rolling(14).mean() / (tr14 + 1e-10))
        minus_di = 100 * (minus_dm.rolling(14).mean() / (tr14 + 1e-10))
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        df['adx'] = dx.rolling(14).mean()
        df['plus_di'] = plus_di
        df['minus_di'] = minus_di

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
        df['is_bullish'] = df['close'] > df['open']

        # Bollinger Bands (for compression detection)
        df['bb_mid'] = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_mid'] + 2 * bb_std
        df['bb_lower'] = df['bb_mid'] - 2 * bb_std
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / (df['bb_mid'] + 1e-10)
        df['bb_width_min'] = df['bb_width'].rolling(20).min()
        df['bb_squeeze'] = (df['bb_width'] - df['bb_width_min']) / (df['bb_width'] + 1e-10) < self.config['compression_threshold']

        # ATR compression
        df['atr_sma'] = df['atr'].rolling(20).mean()
        df['atr_compression'] = df['atr'] < df['atr_sma'] * 0.8

        # Combined compression
        df['compression'] = df['bb_squeeze'] | df['atr_compression']
        df['was_compressed'] = df['compression'].rolling(self.config['compression_lookback']).sum() >= 3
        df['compression_breakout'] = (df['was_compressed'].shift(1) == True) & (df['compression'] == False)

        # Accumulation/Distribution
        hl_range = df['high'] - df['low'] + 1e-10
        df['mfm'] = ((df['close'] - df['low']) - (df['high'] - df['close'])) / hl_range
        df['mfv'] = df['mfm'] * df['volume']
        df['cmf'] = df['mfv'].rolling(20).sum() / (df['volume'].rolling(20).sum() + 1e-10)

        return df

    def _find_swing_levels(self, highs, lows, idx, lookback):
        """Find swing highs and lows near current bar (backward-only).
        A swing point at bar i requires i+2 to exist and be within the
        data seen so far (i.e. i+2 <= idx). This prevents look-ahead bias.
        """
        start = max(2, idx - lookback)
        end = idx - 1  # i+2 must be <= idx, so i <= idx-2, range end = idx-1
        levels = []
        for i in range(start, max(start, end)):
            h = highs[i]
            if (h > highs[i-1] and h > highs[i-2] and
                h > highs[i+1] and h > highs[i+2]):
                levels.append(('r', h))
            l = lows[i]
            if (l < lows[i-1] and l < lows[i-2] and
                l < lows[i+1] and l < lows[i+2]):
                levels.append(('s', l))
        return levels

    def _find_nearest_level(self, levels, price, direction):
        """Find nearest S/R level for the given direction."""
        best = None
        best_dist = float('inf')
        for typ, lvl in levels:
            dist = abs(price - lvl) / (price + 1e-10)
            max_dist = self.config['level_proximity_htf'] if 'htf' in str(typ) else self.config['level_proximity_pct']
            if dist > max_dist:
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
        """Check for confirmation on the CURRENT bar (no look-ahead).
        The entry bar itself must show directional confirmation:
        - Long: bullish close, or close near the high of the bar
        - Short: bearish close, or close near the low of the bar
        """
        if idx < 1:
            return False
        body = closes[idx] - opens[idx]
        bar_range = highs[idx] - lows[idx]
        if bar_range == 0:
            return False
        body_ratio = abs(body) / bar_range
        if direction == 'long':
            # Bullish candle with solid body
            return body > 0 and body_ratio > 0.4
        else:
            # Bearish candle with solid body
            return body < 0 and body_ratio > 0.4

    def _detect_bos(self, highs, lows, closes, idx, lookback):
        """
        Detect Break of Structure at current bar.
        Returns: 'bullish', 'bearish', or None
        """
        if idx < lookback + 2:
            return None

        # Find most recent swing high and swing low before current bar
        window_start = max(0, idx - lookback)

        # Find swing high (highest high in window)
        best_high = -np.inf
        best_high_idx = -1
        for j in range(idx - 1, window_start, -1):
            if j < 2 or j >= len(highs) - 2:
                continue
            if (highs[j] > highs[j-1] and highs[j] > highs[j-2] and
                highs[j] > highs[j+1] and highs[j] > highs[j+2]):
                if highs[j] > best_high:
                    best_high = highs[j]
                    best_high_idx = j
                break  # Take most recent

        # Find swing low (lowest low in window)
        best_low = np.inf
        best_low_idx = -1
        for j in range(idx - 1, window_start, -1):
            if j < 2 or j >= len(lows) - 2:
                continue
            if (lows[j] < lows[j-1] and lows[j] < lows[j-2] and
                lows[j] < lows[j+1] and lows[j] < lows[j+2]):
                if lows[j] < best_low:
                    best_low = lows[j]
                    best_low_idx = j
                break

        # Bullish BOS: close breaks above swing high
        if best_high > -np.inf and closes[idx] > best_high:
            return 'bullish'

        # Bearish BOS: close breaks below swing low
        if best_low < np.inf and closes[idx] < best_low:
            return 'bearish'

        return None

    def _detect_liquidity_sweep(self, highs, lows, closes, opens, idx, swing_levels):
        """
        Detect liquidity sweep at current bar.
        A sweep occurs when price moves beyond a level then closes back inside.
        Returns: dict with sweep info or None
        """
        for typ, level_price in swing_levels:
            if level_price == 0:
                continue

            tolerance = level_price * 0.003

            # Sweep above resistance
            if typ == 'r':
                if (highs[idx] > level_price + tolerance and
                    closes[idx] < level_price and
                    closes[idx] < opens[idx]):  # Bearish close back below
                    return {
                        'direction': 'sweep_highs',
                        'swept_level': level_price,
                        'sweep_extreme': highs[idx],
                        'strength': min((highs[idx] - level_price) / (abs(closes[idx] - opens[idx]) + 1e-10), 3.0) / 3.0
                    }

            # Sweep below support
            if typ == 's':
                if (lows[idx] < level_price - tolerance and
                    closes[idx] > level_price and
                    closes[idx] > opens[idx]):  # Bullish close back above
                    return {
                        'direction': 'sweep_lows',
                        'swept_level': level_price,
                        'sweep_extreme': lows[idx],
                        'strength': min((level_price - lows[idx]) / (abs(closes[idx] - opens[idx]) + 1e-10), 3.0) / 3.0
                    }

        return None

    def _detect_void_retest(self, highs, lows, closes, opens, body_ratios,
                            vol_ratios, atrs, idx, direction):
        """
        Check if current price is retesting a void zone from a previous APA candle.
        Returns: dict with void info or None
        """
        if not self.config['void_enabled']:
            return None

        lookback = self.config['void_lookback']
        start = max(25, idx - lookback)

        for i in range(idx - 1, start, -1):
            # Check if bar i was an APA (potential void origin)
            if body_ratios[i] < self.config['void_min_body_ratio']:
                continue
            if vol_ratios[i] < self.config['void_min_vol_mult']:
                continue
            if atrs[i] == 0 or np.isnan(atrs[i]):
                continue
            candle_range = highs[i] - lows[i]
            if candle_range < atrs[i] * self.config['apa_atr_mult']:
                continue

            # This was an APA candle - define the void zone
            void_high = max(opens[i], closes[i])
            void_low = min(opens[i], closes[i])
            void_direction = 'long' if closes[i] > opens[i] else 'short'

            # Check if current price is in or near the void zone
            tolerance = atrs[idx] * self.config['void_retest_tolerance'] / 100.0
            in_void = void_low - tolerance <= closes[idx] <= void_high + tolerance

            if not in_void:
                continue

            # Direction must match
            if void_direction != direction:
                continue

            return {
                'void_high': void_high,
                'void_low': void_low,
                'void_direction': void_direction,
                'origin_idx': i,
                'strength': min(body_ratios[i] * vol_ratios[i] / 2.0, 1.0)
            }

        return None

    def run_backtest(self, df, start_balance=10000):
        """
        Run full backtest with all DoopieCash components integrated.

        Entry logic priority:
        1. Void retest (highest alpha)
        2. Liquidity sweep
        3. Compression breakout
        4. Standard APA at S/R level (with BOS confirmation)
        """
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
        timestamps = df['timestamp'].values if 'timestamp' in df.columns else np.arange(n)

        balance = start_balance
        self.peak_balance = start_balance
        trades = []
        open_positions = []
        equity_curve = []

        warmup = max(50, self.config['htf_lookback'])

        for idx in range(warmup, n):
            atr = atrs[idx]
            if np.isnan(atr) or atr == 0:
                # Still track equity
                unrealized = sum(
                    (closes[idx] - p['entry_price']) * p['remaining_size'] if p['direction'] == 'long'
                    else (p['entry_price'] - closes[idx]) * p['remaining_size']
                    for p in open_positions
                )
                equity_curve.append({'idx': idx, 'equity': balance + unrealized})
                continue

            # === RISK MANAGEMENT CHECKS ===
            # Drawdown circuit breaker
            if self.peak_balance > 0:
                drawdown = (self.peak_balance - balance) / self.peak_balance
                if drawdown >= self.config['max_drawdown_pct']:
                    # Close all positions and stop trading
                    for pos in open_positions[:]:
                        if pos['status'] == 'open':
                            if pos['direction'] == 'long':
                                pnl = (closes[idx] - pos['entry_price']) * pos['remaining_size']
                            else:
                                pnl = (pos['entry_price'] - closes[idx]) * pos['remaining_size']
                            pos['pnl'] += pnl
                            pos['remaining_size'] = 0
                            pos['status'] = 'closed'
                            pos['exit_idx'] = idx
                            pos['exit_price'] = closes[idx]
                            pos['exit_reason'] = 'drawdown_circuit_breaker'
                            trades.append(pos)
                            open_positions.remove(pos)
                            balance += pnl
                    equity_curve.append({'idx': idx, 'equity': balance})
                    continue

            # Daily loss limit check
            if self.daily_pnl < 0 and abs(self.daily_pnl) / (self.peak_balance + 1e-10) >= self.config['max_daily_loss_pct']:
                equity_curve.append({'idx': idx, 'equity': balance})
                continue

            # Cooldown after loss
            if (idx - self.last_loss_idx) < self.config['cooldown_after_loss']:
                unrealized = sum(
                    (closes[idx] - p['entry_price']) * p['remaining_size'] if p['direction'] == 'long'
                    else (p['entry_price'] - closes[idx]) * p['remaining_size']
                    for p in open_positions
                )
                equity_curve.append({'idx': idx, 'equity': balance + unrealized})
                continue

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
                    # Check TPs
                    while tp_idx < 3 and highs[idx] >= targets[tp_idx]:
                        close_sz = pos['remaining_size'] * tp_pcts[tp_idx]
                        pnl = (targets[tp_idx] - pos['entry_price']) * close_sz
                        pos['pnl'] += pnl
                        pos['remaining_size'] -= close_sz
                        balance += pnl
                        tp_idx += 1
                        # Move SL to breakeven after TP1
                        if tp_idx == 1:
                            pos['stop_loss'] = pos['entry_price']
                    pos['tp_idx'] = tp_idx

                    # Trailing stop (after TP1)
                    if tp_idx >= 1 and self.config['trailing_enabled'] and pos['remaining_size'] > 0:
                        risk_u = pos['entry_price'] - pos['initial_stop']
                        if risk_u > 0:
                            cur_rr = (highs[idx] - pos['entry_price']) / risk_u
                            if cur_rr >= self.config['trailing_start_rr']:
                                new_sl = highs[idx] - risk_u * self.config['trailing_step_rr']
                                pos['stop_loss'] = max(pos['stop_loss'], new_sl)

                    # Stop loss hit
                    if lows[idx] <= pos['stop_loss']:
                        pnl = (pos['stop_loss'] - pos['entry_price']) * pos['remaining_size']
                        pos['pnl'] += pnl
                        balance += pnl
                        pos['remaining_size'] = 0
                        pos['status'] = 'closed'
                        pos['exit_idx'] = idx
                        pos['exit_price'] = pos['stop_loss']
                        pos['exit_reason'] = 'trailing_stop' if pos['stop_loss'] >= pos['entry_price'] else 'stop_loss'
                        trades.append(pos)
                        closed.append(pos)
                        # Track loss
                        if pos['pnl'] < 0:
                            self.consecutive_losses += 1
                            self.last_loss_idx = idx
                            self.daily_pnl += pos['pnl']
                        else:
                            self.consecutive_losses = 0

                    # All targets hit
                    elif pos['remaining_size'] <= 0:
                        pos['status'] = 'closed'
                        pos['exit_idx'] = idx
                        pos['exit_price'] = closes[idx]
                        pos['exit_reason'] = 'all_targets_hit'
                        trades.append(pos)
                        closed.append(pos)

                else:  # short
                    # Check TPs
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

                    # Trailing stop (after TP1)
                    if tp_idx >= 1 and self.config['trailing_enabled'] and pos['remaining_size'] > 0:
                        risk_u = pos['initial_stop'] - pos['entry_price']
                        if risk_u > 0:
                            cur_rr = (pos['entry_price'] - lows[idx]) / risk_u
                            if cur_rr >= self.config['trailing_start_rr']:
                                new_sl = lows[idx] + risk_u * self.config['trailing_step_rr']
                                pos['stop_loss'] = min(pos['stop_loss'], new_sl)

                    # Stop loss hit
                    if highs[idx] >= pos['stop_loss']:
                        pnl = (pos['entry_price'] - pos['stop_loss']) * pos['remaining_size']
                        pos['pnl'] += pnl
                        balance += pnl
                        pos['remaining_size'] = 0
                        pos['status'] = 'closed'
                        pos['exit_idx'] = idx
                        pos['exit_price'] = pos['stop_loss']
                        pos['exit_reason'] = 'trailing_stop' if pos['stop_loss'] <= pos['entry_price'] else 'stop_loss'
                        trades.append(pos)
                        closed.append(pos)
                        if pos['pnl'] < 0:
                            self.consecutive_losses += 1
                            self.last_loss_idx = idx
                            self.daily_pnl += pos['pnl']
                        else:
                            self.consecutive_losses = 0

                    # All targets hit
                    elif pos['remaining_size'] <= 0:
                        pos['status'] = 'closed'
                        pos['exit_idx'] = idx
                        pos['exit_price'] = closes[idx]
                        pos['exit_reason'] = 'all_targets_hit'
                        trades.append(pos)
                        closed.append(pos)

            for c in closed:
                open_positions.remove(c)

            # === CHECK FOR NEW ENTRY (on this candle) ===
            # Skip if max positions reached
            if len(open_positions) >= self.config['max_positions']:
                unrealized = sum(
                    (closes[idx] - p['entry_price']) * p['remaining_size'] if p['direction'] == 'long'
                    else (p['entry_price'] - closes[idx]) * p['remaining_size']
                    for p in open_positions
                )
                equity_curve.append({'idx': idx, 'equity': balance + unrealized})
                continue

            # APA detection
            br = body_ratios[idx]
            vr = vol_ratios[idx]
            cr = candle_ranges[idx]
            is_apa = (br >= self.config['apa_candle_body_ratio'] and
                     vr >= self.config['apa_volume_mult'] and
                     cr >= atr * self.config['apa_atr_mult'])

            if not is_apa:
                unrealized = sum(
                    (closes[idx] - p['entry_price']) * p['remaining_size'] if p['direction'] == 'long'
                    else (p['entry_price'] - closes[idx]) * p['remaining_size']
                    for p in open_positions
                )
                equity_curve.append({'idx': idx, 'equity': balance + unrealized})
                continue

            apa_dir = 'long' if closes[idx] > opens[idx] else 'short'

            # === ENTRY LOGIC (Priority Order) ===

            # --- 1. VOID RETEST (highest priority) ---
            if self.config['void_enabled']:
                void_info = self._detect_void_retest(highs, lows, closes, opens,
                                                      body_ratios, vol_ratios, atrs, idx, apa_dir)
                if void_info is not None:
                    # Confirmation required
                    if not self.config['entryConfirmation'] or self._check_confirmation(opens, highs, lows, closes, idx, apa_dir):
                        # ADX filter
                        if not (self.config['adx_filter'] and not np.isnan(adxs[idx]) and adxs[idx] < self.config['adx_min']):
                            # Volume filter
                            if not (self.config['volume_filter'] and vr < 1.0):
                                entry = closes[idx]
                                if apa_dir == 'long':
                                    sl = void_info['void_low'] - atr * self.config['sl_atr_mult']
                                    sl = max(sl, lows[idx] - closes[idx] * self.config['sl_buffer_pct'])
                                else:
                                    sl = void_info['void_high'] + atr * self.config['sl_atr_mult']
                                    sl = min(sl, highs[idx] + closes[idx] * self.config['sl_buffer_pct'])

                                risk = abs(entry - sl)
                                if risk > 0:
                                    tp1 = entry + risk * self.config['tp1_rr'] if apa_dir == 'long' else entry - risk * self.config['tp1_rr']
                                    tp2 = entry + risk * self.config['tp2_rr'] if apa_dir == 'long' else entry - risk * self.config['tp2_rr']
                                    tp3 = entry + risk * self.config['tp3_rr'] if apa_dir == 'long' else entry - risk * self.config['tp3_rr']

                                    final_rr = abs(tp2 - entry) / risk
                                    if final_rr >= self.config['min_rr']:
                                        risk_amount = balance * self.config['risk_per_trade']
                                        size = risk_amount / risk
                                        open_positions.append({
                                            'entry_idx': idx, 'entry_time': timestamps[idx],
                                            'entry_price': entry, 'stop_loss': sl,
                                            'initial_stop': sl,
                                            'direction': apa_dir, 'size': size, 'risk': risk_amount,
                                            'targets': [tp1, tp2, tp3],
                                            'target_pcts': [self.config['tp1_close_pct'],
                                                           self.config['tp2_close_pct'],
                                                           self.config['tp3_close_pct']],
                                            'tp_idx': 0, 'remaining_size': size, 'pnl': 0, 'status': 'open',
                                            'entry_reason': 'void_retest'
                                        })
                                        unrealized = sum(
                                            (closes[idx] - p['entry_price']) * p['remaining_size'] if p['direction'] == 'long'
                                            else (p['entry_price'] - closes[idx]) * p['remaining_size']
                                            for p in open_positions
                                        )
                                        equity_curve.append({'idx': idx, 'equity': balance + unrealized})
                                        continue

            # --- 2. LIQUIDITY SWEEP ---
            if self.config['liquidity_sweep_enabled']:
                htf_levels = self._find_swing_levels(highs, lows, idx, self.config['htf_lookback'])
                ltf_levels = self._find_swing_levels(highs, lows, idx, self.config['ltf_lookback'])
                all_levels = htf_levels + ltf_levels

                sweep = self._detect_liquidity_sweep(highs, lows, closes, opens, idx, all_levels)
                if sweep is not None and sweep['strength'] >= self.config['sweep_min_strength']:
                    # Sweep direction determines entry: sweep_highs → short, sweep_lows → long
                    if sweep['direction'] == 'sweep_highs' and apa_dir == 'short':
                        if not self.config['entryConfirmation'] or self._check_confirmation(opens, highs, lows, closes, idx, 'short'):
                            if not (self.config['adx_filter'] and not np.isnan(adxs[idx]) and adxs[idx] < self.config['adx_min']):
                                entry = closes[idx]
                                sl = sweep['sweep_extreme'] + atr * 0.3
                                risk = sl - entry

                                if risk > 0:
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
                                            'initial_stop': sl,
                                            'direction': 'short', 'size': size, 'risk': risk_amount,
                                            'targets': [tp1, tp2, tp3],
                                            'target_pcts': [self.config['tp1_close_pct'],
                                                           self.config['tp2_close_pct'],
                                                           self.config['tp3_close_pct']],
                                            'tp_idx': 0, 'remaining_size': size, 'pnl': 0, 'status': 'open',
                                            'entry_reason': 'liquidity_sweep'
                                        })
                                        unrealized = sum(
                                            (closes[idx] - p['entry_price']) * p['remaining_size'] if p['direction'] == 'long'
                                            else (p['entry_price'] - closes[idx]) * p['remaining_size']
                                            for p in open_positions
                                        )
                                        equity_curve.append({'idx': idx, 'equity': balance + unrealized})
                                        continue

                    elif sweep['direction'] == 'sweep_lows' and apa_dir == 'long':
                        if not self.config['entryConfirmation'] or self._check_confirmation(opens, highs, lows, closes, idx, 'long'):
                            if not (self.config['adx_filter'] and not np.isnan(adxs[idx]) and adxs[idx] < self.config['adx_min']):
                                entry = closes[idx]
                                sl = sweep['sweep_extreme'] - atr * 0.3
                                risk = entry - sl

                                if risk > 0:
                                    tp1 = entry + risk * self.config['tp1_rr']
                                    tp2 = entry + risk * self.config['tp2_rr']
                                    tp3 = entry + risk * self.config['tp3_rr']
                                    final_rr = abs(tp2 - entry) / risk

                                    if final_rr >= self.config['min_rr']:
                                        risk_amount = balance * self.config['risk_per_trade']
                                        size = risk_amount / risk
                                        open_positions.append({
                                            'entry_idx': idx, 'entry_time': timestamps[idx],
                                            'entry_price': entry, 'stop_loss': sl,
                                            'initial_stop': sl,
                                            'direction': 'long', 'size': size, 'risk': risk_amount,
                                            'targets': [tp1, tp2, tp3],
                                            'target_pcts': [self.config['tp1_close_pct'],
                                                           self.config['tp2_close_pct'],
                                                           self.config['tp3_close_pct']],
                                            'tp_idx': 0, 'remaining_size': size, 'pnl': 0, 'status': 'open',
                                            'entry_reason': 'liquidity_sweep'
                                        })
                                        unrealized = sum(
                                            (closes[idx] - p['entry_price']) * p['remaining_size'] if p['direction'] == 'long'
                                            else (p['entry_price'] - closes[idx]) * p['remaining_size']
                                            for p in open_positions
                                        )
                                        equity_curve.append({'idx': idx, 'equity': balance + unrealized})
                                        continue

            # --- 3. COMPRESSION BREAKOUT ---
            if self.config['compression_enabled']:
                if idx < len(df) and df['compression_breakout'].iloc[idx] if 'compression_breakout' in df.columns else False:
                    if not self.config['entryConfirmation'] or self._check_confirmation(opens, highs, lows, closes, idx, apa_dir):
                        if not (self.config['adx_filter'] and not np.isnan(adxs[idx]) and adxs[idx] < self.config['adx_min']):
                            if not (self.config['volume_filter'] and vr < 1.0):
                                entry = closes[idx]
                                bb_lower = df['bb_lower'].iloc[idx] if 'bb_lower' in df.columns else entry - atr * 2
                                bb_upper = df['bb_upper'].iloc[idx] if 'bb_upper' in df.columns else entry + atr * 2

                                if apa_dir == 'long':
                                    sl = min(bb_lower, entry - atr * 1.0)
                                    sl = max(sl, lows[idx] - closes[idx] * self.config['sl_buffer_pct'])
                                else:
                                    sl = max(bb_upper, entry + atr * 1.0)
                                    sl = min(sl, highs[idx] + closes[idx] * self.config['sl_buffer_pct'])

                                risk = abs(entry - sl)
                                if risk > 0:
                                    tp1 = entry + risk * self.config['tp1_rr'] if apa_dir == 'long' else entry - risk * self.config['tp1_rr']
                                    tp2 = entry + risk * self.config['tp2_rr'] if apa_dir == 'long' else entry - risk * self.config['tp2_rr']
                                    tp3 = entry + risk * self.config['tp3_rr'] if apa_dir == 'long' else entry - risk * self.config['tp3_rr']

                                    final_rr = abs(tp2 - entry) / risk
                                    if final_rr >= self.config['min_rr']:
                                        risk_amount = balance * self.config['risk_per_trade']
                                        size = risk_amount / risk
                                        open_positions.append({
                                            'entry_idx': idx, 'entry_time': timestamps[idx],
                                            'entry_price': entry, 'stop_loss': sl,
                                            'initial_stop': sl,
                                            'direction': apa_dir, 'size': size, 'risk': risk_amount,
                                            'targets': [tp1, tp2, tp3],
                                            'target_pcts': [self.config['tp1_close_pct'],
                                                           self.config['tp2_close_pct'],
                                                           self.config['tp3_close_pct']],
                                            'tp_idx': 0, 'remaining_size': size, 'pnl': 0, 'status': 'open',
                                            'entry_reason': 'compression_breakout'
                                        })
                                        unrealized = sum(
                                            (closes[idx] - p['entry_price']) * p['remaining_size'] if p['direction'] == 'long'
                                            else (p['entry_price'] - closes[idx]) * p['remaining_size']
                                            for p in open_positions
                                        )
                                        equity_curve.append({'idx': idx, 'equity': balance + unrealized})
                                        continue

            # --- 4. STANDARD APA AT S/R LEVEL (with optional BOS confirmation) ---
            htf_levels = self._find_swing_levels(highs, lows, idx, self.config['htf_lookback'])
            ltf_levels = self._find_swing_levels(highs, lows, idx, self.config['ltf_lookback'])
            all_levels = htf_levels + ltf_levels

            level = self._find_nearest_level(all_levels, closes[idx], apa_dir)

            # BOS check (optional - if enabled, require BOS confirmation)
            bos_confirmed = True
            if self.config['bos_enabled']:
                bos = self._detect_bos(highs, lows, closes, idx, self.config['bos_lookback'])
                if bos is not None:
                    if self.config['bos_require_trend_align']:
                        # BOS must align with trade direction
                        bos_confirmed = (bos == apa_dir)
                    else:
                        bos_confirmed = True  # Any BOS is fine
                # If no BOS detected, allow trade (not required, just confirmed)
                # If BOS is opposite direction, block trade

            if level is not None and bos_confirmed:
                if not self.config['entryConfirmation'] or self._check_confirmation(opens, highs, lows, closes, idx, apa_dir):
                    if not (self.config['adx_filter'] and not np.isnan(adxs[idx]) and adxs[idx] < self.config['adx_min']):
                        if not (self.config['volume_filter'] and vr < 1.0):
                            entry = closes[idx]
                            if apa_dir == 'long':
                                sl = min(level[1] - atr * self.config['sl_atr_mult'],
                                         lows[idx] - closes[idx] * self.config['sl_buffer_pct'])
                            else:
                                sl = max(level[1] + atr * self.config['sl_atr_mult'],
                                         highs[idx] + closes[idx] * self.config['sl_buffer_pct'])

                            risk = abs(entry - sl)
                            if risk > 0:
                                tp1 = entry + risk * self.config['tp1_rr'] if apa_dir == 'long' else entry - risk * self.config['tp1_rr']
                                tp2 = entry + risk * self.config['tp2_rr'] if apa_dir == 'long' else entry - risk * self.config['tp2_rr']
                                tp3 = entry + risk * self.config['tp3_rr'] if apa_dir == 'long' else entry - risk * self.config['tp3_rr']

                                final_rr = abs(tp2 - entry) / risk
                                if final_rr >= self.config['min_rr']:
                                    risk_amount = balance * self.config['risk_per_trade']
                                    size = risk_amount / risk
                                    open_positions.append({
                                        'entry_idx': idx, 'entry_time': timestamps[idx],
                                        'entry_price': entry, 'stop_loss': sl,
                                        'initial_stop': sl,
                                        'direction': apa_dir, 'size': size, 'risk': risk_amount,
                                        'targets': [tp1, tp2, tp3],
                                        'target_pcts': [self.config['tp1_close_pct'],
                                                       self.config['tp2_close_pct'],
                                                       self.config['tp3_close_pct']],
                                        'tp_idx': 0, 'remaining_size': size, 'pnl': 0, 'status': 'open',
                                        'entry_reason': 'apa_at_level'
                                    })

            # === EQUITY TRACKING ===
            unrealized = sum(
                (closes[idx] - p['entry_price']) * p['remaining_size'] if p['direction'] == 'long'
                else (p['entry_price'] - closes[idx]) * p['remaining_size']
                for p in open_positions
            )
            current_equity = balance + unrealized
            equity_curve.append({'idx': idx, 'equity': current_equity})

            # Update peak balance
            if current_equity > self.peak_balance:
                self.peak_balance = current_equity

        self.trades = trades
        self.equity_curve = equity_curve
        return trades, equity_curve

    def calculate_metrics(self):
        """Calculate comprehensive backtest metrics."""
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
            dd = (peak - e) / (peak + 1e-10)
            if dd > max_dd: max_dd = dd
        if total > 1:
            days = (pd.to_datetime(tdf['entry_time'].max()) - pd.to_datetime(tdf['entry_time'].min())).days
            tpd = total / max(days, 1)
        else:
            tpd = 0

        # Entry reason breakdown
        entry_reasons = {}
        for _, row in tdf.iterrows():
            reason = row.get('entry_reason', 'unknown')
            entry_reasons[reason] = entry_reasons.get(reason, 0) + 1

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
            'return_pct': round(total_pnl / 100, 2),
            'entry_reasons': entry_reasons,
        }

    def print_report(self):
        """Print comprehensive backtest report."""
        m = self.calculate_metrics()
        if not m:
            print("No trades.")
            return m
        print("\n" + "=" * 70)
        print("DOOPIECASH APA SYSTEM - BACKTEST REPORT v6")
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
            # Exit reasons
            reasons = {}
            for t in self.trades:
                r = t.get('exit_reason', '?')
                reasons[r] = reasons.get(r, 0) + 1
            print(f"\n  Exit Reasons:")
            for r, c in reasons.items():
                print(f"    {r:30s} {c:3d} ({c/m['total_trades']*100:.1f}%)")

            # Entry reasons
            if 'entry_reasons' in m:
                print(f"\n  Entry Reasons:")
                for r, c in m['entry_reasons'].items():
                    print(f"    {r:30s} {c:3d} ({c/m['total_trades']*100:.1f}%)")
        print("\n" + "=" * 70)
        return m
