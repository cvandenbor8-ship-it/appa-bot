from doopiecash_bot.backtest.apa_backtester import DoopieAPABacktester
import numpy as np

bt = DoopieAPABacktester()
df = bt.load_data('doopiecash_bot/data/btcusdt_15m.csv')
df = df.head(2000).copy().reset_index(drop=True)
df = bt.calculate_indicators(df)

br = df['body_ratio'].values
vr = df['vol_ratio'].values
cr = df['candle_range'].values
atr = df['atr'].values
opens = df['open'].values
closes = df['close'].values
highs_arr = df['high'].values
lows_arr = df['low'].values
adx = df['adx'].values

apa_mask = (br >= 0.55) & (vr >= 1.3) & (cr >= atr * 1.2)
apa_idx = np.where(apa_mask)[0]
apa_idx = apa_idx[apa_idx >= 50]
print(f'APA count: {len(apa_idx)}')

has_level = 0
has_conf = 0
passes_adx = 0
passes_vol = 0
total_final = 0

for i in range(len(apa_idx)):
    idx = int(apa_idx[i])
    d2 = 'long' if closes[idx] > opens[idx] else 'short'
    lvls2 = bt._find_swing_levels(highs_arr, lows_arr, idx, 50) + bt._find_swing_levels(highs_arr, lows_arr, idx, 20)
    lv = bt._find_nearest_level(lvls2, closes[idx], d2)
    if lv is None:
        continue
    has_level += 1
    if not bt._check_confirmation(opens, highs_arr, lows_arr, closes, idx, d2):
        continue
    has_conf += 1
    if not np.isnan(adx[idx]) and adx[idx] < 20:
        continue
    passes_adx += 1
    if vr[idx] < 1.0:
        continue
    passes_vol += 1
    entry = closes[idx]
    if d2 == 'long':
        sl = min(lv[1] - atr[idx] * 1.5, lows_arr[idx] - atr[idx] * 0.002)
        risk = entry - sl
    else:
        sl = max(lv[1] + atr[idx] * 1.5, highs_arr[idx] + atr[idx] * 0.002)
        risk = sl - entry
    if risk <= 0:
        continue
    total_final += 1

print(f'Conversion: level={has_level} conf={has_conf} adx={passes_adx} vol={passes_vol} final={total_final}')
print(f'First APA idx={apa_idx[0]} dir={"long" if closes[int(apa_idx[0])] > opens[int(apa_idx[0])] else "short"}')
