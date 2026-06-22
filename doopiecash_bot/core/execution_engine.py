"""
Execution Engine - Places and manages orders on the exchange.
"""
import logging
import time
from typing import Optional, Dict, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Order:
    """Represents an exchange order."""
    order_id: str
    symbol: str
    side: str
    order_type: str
    amount: float
    price: float
    status: str
    filled: float = 0.0
    remaining: float = 0.0
    timestamp: float = 0.0


class ExecutionEngine:
    """Handle order placement and management."""

    def __init__(self, exchange):
        self.exchange = exchange
        self.orders: List[Order] = []
        self.max_slippage_pct: float = 0.001  # 0.1% max slippage

    def place_limit_order(self, symbol: str, side: str, amount: float,
                          price: float, params: dict = None) -> Optional[Order]:
        """Place a limit order.

        Args:
            symbol: Trading pair (e.g. 'BTC/USDT')
            side: 'buy' or 'sell'
            amount: Order size
            price: Limit price
            params: Additional exchange parameters

        Returns:
            Order object or None on failure
        """
        try:
            if params is None:
                params = {}

            result = self.exchange.create_limit_order(
                symbol, side, amount, price, params
            )

            order = Order(
                order_id=result['id'],
                symbol=symbol,
                side=side,
                order_type='limit',
                amount=amount,
                price=price,
                status=result['status'],
                filled=result.get('filled', 0),
                remaining=result.get('remaining', amount),
                timestamp=result.get('timestamp', time.time())
            )

            self.orders.append(order)
            logger.info(f"Limit order placed: {side} {amount} {symbol} @ {price} (ID: {order.order_id})")
            return order

        except Exception as e:
            logger.error(f"Failed to place limit order: {e}")
            return None

    def place_market_order(self, symbol: str, side: str, amount: float,
                           params: dict = None) -> Optional[Order]:
        """Place a market order.

        Args:
            symbol: Trading pair
            side: 'buy' or 'sell'
            amount: Order size
            params: Additional exchange parameters

        Returns:
            Order object or None on failure
        """
        try:
            if params is None:
                params = {}

            result = self.exchange.create_market_order(
                symbol, side, amount, params
            )

            order = Order(
                order_id=result['id'],
                symbol=symbol,
                side=side,
                order_type='market',
                amount=amount,
                price=result.get('average', 0),
                status=result['status'],
                filled=result.get('filled', 0),
                remaining=result.get('remaining', 0),
                timestamp=result.get('timestamp', time.time())
            )

            self.orders.append(order)
            logger.info(f"Market order placed: {side} {amount} {symbol} @ {order.price} (ID: {order.order_id})")
            return order

        except Exception as e:
            logger.error(f"Failed to place market order: {e}")
            return None

    def place_stop_loss(self, symbol: str, side: str, amount: float,
                        stop_price: float, params: dict = None) -> Optional[Order]:
        """Place a stop-loss order.

        Args:
            symbol: Trading pair
            side: 'sell' for long positions, 'buy' for short positions
            amount: Order size
            stop_price: Trigger price
            params: Additional parameters

        Returns:
            Order object or None on failure
        """
        try:
            if params is None:
                params = {}

            # Use stop-market order type
            params['stopPrice'] = stop_price
            result = self.exchange.create_order(
                symbol, 'STOP_MARKET', side, amount, None, params
            )

            order = Order(
                order_id=result['id'],
                symbol=symbol,
                side=side,
                order_type='stop',
                amount=amount,
                price=stop_price,
                status=result['status'],
                timestamp=result.get('timestamp', time.time())
            )

            self.orders.append(order)
            logger.info(f"Stop-loss placed: {side} {amount} {symbol} @ {stop_price} (ID: {order.order_id})")
            return order

        except Exception as e:
            logger.error(f"Failed to place stop-loss: {e}")
            return None

    def place_take_profit(self, symbol: str, side: str, amount: float,
                          tp_price: float, params: dict = None) -> Optional[Order]:
        """Place a take-profit order.

        Args:
            symbol: Trading pair
            side: 'sell' for long positions, 'buy' for short positions
            amount: Order size
            tp_price: Target price
            params: Additional parameters

        Returns:
            Order object or None on failure
        """
        try:
            if params is None:
                params = {}

            params['stopPrice'] = tp_price
            result = self.exchange.create_order(
                symbol, 'TAKE_PROFIT_MARKET', side, amount, None, params
            )

            order = Order(
                order_id=result['id'],
                symbol=symbol,
                side=side,
                order_type='take_profit',
                amount=amount,
                price=tp_price,
                status=result['status'],
                timestamp=result.get('timestamp', time.time())
            )

            self.orders.append(order)
            logger.info(f"Take-profit placed: {side} {amount} {symbol} @ {tp_price} (ID: {order.order_id})")
            return order

        except Exception as e:
            logger.error(f"Failed to place take-profit: {e}")
            return None

    def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an open order."""
        try:
            self.exchange.cancel_order(order_id, symbol)
            logger.info(f"Order cancelled: {order_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False

    def cancel_all_orders(self, symbol: str = None):
        """Cancel all open orders, optionally filtered by symbol."""
        try:
            open_orders = self.exchange.fetch_open_orders(symbol)
            for order in open_orders:
                self.cancel_order(order['id'], order['symbol'])
            logger.info(f"Cancelled {len(open_orders)} orders")
        except Exception as e:
            logger.error(f"Failed to cancel orders: {e}")

    def get_open_orders(self, symbol: str = None) -> List[dict]:
        """Get all open orders."""
        try:
            return self.exchange.fetch_open_orders(symbol)
        except Exception as e:
            logger.error(f"Failed to fetch open orders: {e}")
            return []

    def get_order_status(self, order_id: str, symbol: str) -> Optional[dict]:
        """Get order status."""
        try:
            return self.exchange.fetch_order(order_id, symbol)
        except Exception as e:
            logger.error(f"Failed to fetch order status: {e}")
            return None
