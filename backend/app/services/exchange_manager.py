"""
Exchange Manager - Multi-exchange connection and management
"""

import ccxt.async_support as ccxt
import asyncio
from typing import Dict, List, Optional, Any
from datetime import datetime
from dataclasses import dataclass

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ExchangeInfo:
    """Exchange information"""

    name: str
    status: str
    markets: Dict[str, Any]
    fees: Dict[str, Any]
    limits: Dict[str, Any]
    last_update: datetime


class ExchangeManager:
    """
    Manages connections to multiple cryptocurrency exchanges
    """

    def __init__(self):
        self.exchanges = {}
        self.exchange_info = {}

    async def initialize(self):
        """Initialize exchange connections"""
        try:
            logger.info("🔗 Initializing exchange connections...")

            # Initialize Binance
            if settings.BINANCE_API_KEY and settings.BINANCE_SECRET_KEY:
                await self._initialize_binance()

            # Initialize Coinbase (if configured)
            if settings.COINBASE_API_KEY and settings.COINBASE_SECRET_KEY:
                await self._initialize_coinbase()

            # Initialize Bybit (if configured)
            if settings.BYBIT_API_KEY and settings.BYBIT_SECRET_KEY:
                await self._initialize_bybit()

            logger.info(f"✅ Initialized {len(self.exchanges)} exchanges")

        except Exception as e:
            logger.error(f"❌ Failed to initialize exchanges: {str(e)}")
            raise

    async def _initialize_binance(self):
        """Initialize Binance exchange"""
        try:
            exchange = ccxt.binance(
                {
                    "apiKey": settings.BINANCE_API_KEY,
                    "secret": settings.BINANCE_SECRET_KEY,
                    "sandbox": settings.BINANCE_TESTNET,
                    "enableRateLimit": True,
                    "options": {
                        "createMarketBuyOrderRequiresPrice": False,
                    },
                }
            )

            # Test connection
            await exchange.load_markets()
            balance = await exchange.fetch_balance()

            self.exchanges["binance"] = exchange
            self.exchange_info["binance"] = ExchangeInfo(
                name="Binance",
                status="connected",
                markets=exchange.markets,
                fees=exchange.fees,
                limits=exchange.limits,
                last_update=datetime.now(),
            )

            logger.info("✅ Binance connected successfully")

        except Exception as e:
            logger.error(f"❌ Failed to connect to Binance: {str(e)}")
            raise

    async def _initialize_coinbase(self):
        """Initialize Coinbase Pro exchange"""
        try:
            exchange = ccxt.coinbasepro(
                {
                    "apiKey": settings.COINBASE_API_KEY,
                    "secret": settings.COINBASE_SECRET_KEY,
                    "passphrase": settings.COINBASE_PASSPHRASE,
                    "sandbox": settings.COINBASE_SANDBOX,
                    "enableRateLimit": True,
                }
            )

            # Test connection
            await exchange.load_markets()

            self.exchanges["coinbase"] = exchange
            self.exchange_info["coinbase"] = ExchangeInfo(
                name="Coinbase Pro",
                status="connected",
                markets=exchange.markets,
                fees=exchange.fees,
                limits=exchange.limits,
                last_update=datetime.now(),
            )

            logger.info("✅ Coinbase Pro connected successfully")

        except Exception as e:
            logger.error(f"❌ Failed to connect to Coinbase Pro: {str(e)}")

    async def _initialize_bybit(self):
        """Initialize Bybit exchange"""
        try:
            exchange = ccxt.bybit(
                {
                    "apiKey": settings.BYBIT_API_KEY,
                    "secret": settings.BYBIT_SECRET_KEY,
                    "testnet": settings.BYBIT_TESTNET,
                    "enableRateLimit": True,
                }
            )

            # Test connection
            await exchange.load_markets()

            self.exchanges["bybit"] = exchange
            self.exchange_info["bybit"] = ExchangeInfo(
                name="Bybit",
                status="connected",
                markets=exchange.markets,
                fees=exchange.fees,
                limits=exchange.limits,
                last_update=datetime.now(),
            )

            logger.info("✅ Bybit connected successfully")

        except Exception as e:
            logger.error(f"❌ Failed to connect to Bybit: {str(e)}")

    async def close_connections(self):
        """Close all exchange connections"""
        logger.info("🔗 Closing exchange connections...")

        for name, exchange in self.exchanges.items():
            try:
                await exchange.close()
                logger.info(f"✅ Closed {name} connection")
            except Exception as e:
                logger.error(f"❌ Error closing {name}: {str(e)}")

        self.exchanges.clear()
        self.exchange_info.clear()

    def get_exchange(self, name: str) -> Optional[ccxt.Exchange]:
        """Get exchange instance by name"""
        return self.exchanges.get(name.lower())

    def get_primary_exchange(self) -> Optional[ccxt.Exchange]:
        """Get primary exchange (first available)"""
        if "binance" in self.exchanges:
            return self.exchanges["binance"]
        elif self.exchanges:
            return next(iter(self.exchanges.values()))
        return None

    def list_exchanges(self) -> List[str]:
        """List connected exchanges"""
        return list(self.exchanges.keys())

    def get_exchange_status(self) -> Dict[str, Any]:
        """Get status of all exchanges"""
        status = {}
        for name, info in self.exchange_info.items():
            status[name] = {
                "name": info.name,
                "status": info.status,
                "market_count": len(info.markets),
                "last_update": info.last_update.isoformat(),
            }
        return status

    async def get_all_balances(self) -> Dict[str, Dict[str, float]]:
        """Get balances from all connected exchanges"""
        balances = {}

        for name, exchange in self.exchanges.items():
            try:
                balance = await exchange.fetch_balance()
                balances[name] = {
                    "total": balance.get("total", {}),
                    "free": balance.get("free", {}),
                    "used": balance.get("used", {}),
                }
            except Exception as e:
                logger.error(f"Error fetching balance from {name}: {str(e)}")
                balances[name] = {"error": str(e)}

        return balances

    async def get_ticker_from_all(self, symbol: str) -> Dict[str, Any]:
        """Get ticker data for symbol from all exchanges"""
        tickers = {}

        for name, exchange in self.exchanges.items():
            try:
                if symbol in exchange.markets:
                    ticker = await exchange.fetch_ticker(symbol)
                    tickers[name] = {
                        "price": ticker["last"],
                        "bid": ticker["bid"],
                        "ask": ticker["ask"],
                        "volume": ticker["baseVolume"],
                        "change": ticker["percentage"],
                    }
            except Exception as e:
                logger.error(f"Error fetching ticker from {name}: {str(e)}")
                tickers[name] = {"error": str(e)}

        return tickers

    async def place_order(
        self,
        exchange_name: str,
        symbol: str,
        type: str,
        side: str,
        amount: float,
        price: Optional[float] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Place order on specific exchange"""
        exchange = self.get_exchange(exchange_name)
        if not exchange:
            raise ValueError(f"Exchange {exchange_name} not connected")

        try:
            order = await exchange.create_order(
                symbol=symbol,
                type=type,
                side=side,
                amount=amount,
                price=price,
                params=params or {},
            )

            logger.info(f"📝 Order placed on {exchange_name}: {order['id']}")
            return order

        except Exception as e:
            logger.error(f"❌ Error placing order on {exchange_name}: {str(e)}")
            raise

    async def cancel_order(
        self, exchange_name: str, order_id: str, symbol: str
    ) -> Dict[str, Any]:
        """Cancel order on specific exchange"""
        exchange = self.get_exchange(exchange_name)
        if not exchange:
            raise ValueError(f"Exchange {exchange_name} not connected")

        try:
            result = await exchange.cancel_order(order_id, symbol)
            logger.info(f"❌ Order cancelled on {exchange_name}: {order_id}")
            return result

        except Exception as e:
            logger.error(f"❌ Error cancelling order on {exchange_name}: {str(e)}")
            raise

    async def get_order_status(
        self, exchange_name: str, order_id: str, symbol: str
    ) -> Dict[str, Any]:
        """Get order status from specific exchange"""
        exchange = self.get_exchange(exchange_name)
        if not exchange:
            raise ValueError(f"Exchange {exchange_name} not connected")

        try:
            order = await exchange.fetch_order(order_id, symbol)
            return order

        except Exception as e:
            logger.error(
                f"❌ Error fetching order status from {exchange_name}: {str(e)}"
            )
            raise

    async def get_trading_fees(
        self, exchange_name: str, symbol: str
    ) -> Dict[str, float]:
        """Get trading fees for symbol on specific exchange"""
        exchange = self.get_exchange(exchange_name)
        if not exchange:
            raise ValueError(f"Exchange {exchange_name} not connected")

        try:
            fees = await exchange.fetch_trading_fees()
            if symbol in fees:
                return fees[symbol]
            else:
                # Return default fees
                return exchange.fees["trading"]

        except Exception as e:
            logger.error(f"❌ Error fetching fees from {exchange_name}: {str(e)}")
            return {"maker": 0.001, "taker": 0.001}  # Default 0.1%
