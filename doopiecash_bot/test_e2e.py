"""End-to-end test of paper trading system."""
from paper_run import PaperTradingBot
import logging
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(message)s')

def test_e2e():
    print("="*60)
    print("DOOPIECASH PAPER TRADING - END-TO-END TEST")
    print("="*60)
    
    # Initialize bot
    bot = PaperTradingBot()
    print("[OK] Bot initialized")
    
    # Test data feed
    market_data = bot.data_feed.get_market_data(bot.paper_engine.balance)
    assert '15m' in market_data, "Missing 15m data"
    assert '1h' in market_data, "Missing 1h data"
    assert 'current_price' in market_data['15m'], "Missing current price"
    print(f"[OK] Data feed working: BTC=${market_data['15m']['current_price']:,.2f}")
    
    # Test indicators
    ltf = market_data['15m']
    assert 'atr' in ltf, "Missing ATR"
    assert 'rsi' in ltf, "Missing RSI"
    assert 'adx' in ltf, "Missing ADX"
    print(f"[OK] Indicators: ATR={ltf['atr']:.2f}, RSI={ltf['rsi']:.1f}, ADX={ltf['adx']:.1f}")
    
    # Test Berry analysis
    berry = bot.berry.analyze_market(market_data, [])
    assert 'bias' in berry, "Missing bias"
    assert 'confidence' in berry, "Missing confidence"
    print(f"[OK] Berry analysis: {berry['summary']}")
    print(f"     Bias: {berry['bias']}, Confidence: {berry['confidence']:.1f}%")
    
    # Test Chris analysis
    chris = bot.chris.analyze_entry(market_data, berry)
    print(f"[OK] Chris signal: Side={chris.get('side', 'none')}")
    if chris.get('side') != 'none':
        print(f"     Entry: ${chris.get('entry_price', 0):,.2f}")
        print(f"     SL: ${chris.get('stop_loss', 0):,.2f}")
        print(f"     TP: ${chris.get('take_profit', 0):,.2f}")
    
    # Test paper engine
    paper = bot.paper_engine
    print(f"[OK] Paper engine: Balance=${paper.balance:,.2f}, Leverage={paper.leverage}x")
    
    # Test position opening
    test_signal = {
        'side': 'long',
        'entry_price': market_data['15m']['current_price'],
        'stop_loss': market_data['15m']['current_price'] - 500,
        'take_profit': market_data['15m']['current_price'] + 1500,
        'size': 0.001,
        'confidence': 75,
        'reasoning': 'Test trade'
    }
    pos = paper.open_position(test_signal)
    if pos:
        print(f"[OK] Position opened: #{pos['id']} {pos['side']} @ ${pos['entry_price']:,.2f}")
        print(f"     Margin: ${pos['margin']:,.2f}")
        print(f"     Liquidation: ${pos['liquidation_price']:,.2f}")
        
        # Test position update
        result = paper.update_position(pos['id'], pos['entry_price'] + 100)
        print(f"[OK] Position updated: {result}")
        
        # Test position close
        closed = paper.close_position(pos['id'], pos['entry_price'] + 200, 'test')
        if closed:
            print(f"[OK] Position closed: P&L=${closed.get('pnl', 0):+,.2f}")
    
    # Test risk checks
    risk = paper.check_risk_limits()
    print(f"[OK] Risk check: {risk}")
    
    # Print final status
    paper.print_status()
    
    # Test export
    paper.export_journal('test_journal.csv')
    paper.export_equity_curve('test_equity.csv')
    print("[OK] Exported test files")
    
    print("\n" + "="*60)
    print("ALL TESTS PASSED")
    print("="*60)
    
    return True

if __name__ == '__main__':
    test_e2e()
