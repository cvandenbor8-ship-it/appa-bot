"""Quick test of Berry & Chris analysis."""
from paper_run import PaperTradingBot
from llm.assistants import BerryAnalyst, ChrisExecutor
import logging
import time

logging.basicConfig(level=logging.WARNING)

bot = PaperTradingBot()

for i in range(3):
    print(f'\n--- Iteration {i+1} ---')
    market_data = bot.data_feed.get_market_data(bot.paper_engine.balance)
    
    # Berry analysis
    berry = bot.berry.analyze_market(market_data, [])
    print(f'Berry: {berry["summary"]}')
    print(f'  Bias: {berry["bias"]}, Confidence: {berry["confidence"]}%')
    if berry.get('risk_warnings'):
        for w in berry['risk_warnings']:
            print(f'  WARNING: {w}')
    
    # Chris signal
    chris = bot.chris.analyze_entry(market_data, berry)
    print(f'Chris: Side={chris.get("side", "none")}')
    if chris.get('side') != 'none':
        print(f'  Entry: ${chris.get("entry_price", 0):,.2f}')
        print(f'  SL: ${chris.get("stop_loss", 0):,.2f}')
        print(f'  TP: ${chris.get("take_profit", 0):,.2f}')
        print(f'  Size: {chris.get("size", 0):.6f} BTC')
        print(f'  Reasoning: {chris.get("reasoning", "")}')
    else:
        print(f'  Reason: {chris.get("reasoning", "No signal")}')
    
    time.sleep(3)
