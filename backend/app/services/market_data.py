"""
Market Data Service - Real-time crypto market data streaming
"""

import asyncio
import json
import ccxt
import pandas as pd
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime, timedelta
import websockets
from dataclasses import dataclass

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Ticker:
    """Real-time ticker data"""

    symbol: str
    price: float
    change_24h: float
    change_24h_percent: float
    volume_24h: float
    high_24h: float
    low_24h: float
    timestamp: datetime


@dataclass
class OrderBookData:
    """Order book data"""

    symbol: str
    bids: List[List[float]]  # [[price, size], ...]
    asks: List[List[float]]
    timestamp: datetime


class MarketDataService:
    """
    Real-time market data service for crypto trading
    Handles multiple exchanges and WebSocket connections
    """

    def __init__(self):
        self.exchanges = {}
        self.websocket_connections = {}
        self.subscribers = {}
        self.running = False

        # Price cache
        self.price_cache: Dict[str, Ticker] = {}
        self.orderbook_cache: Dict[str, OrderBookData] = {}

        # Popular crypto pairs
        self.default_symbols = [
            "BTC/USDT",
            "ETH/USDT",
            "BNB/USDT",
            "ADA/USDT",
            "SOL/USDT",
            "XRP/USDT",
            "DOT/USDT",
            "DOGE/USDT",
            "AVAX/USDT",
            "LUNA/USDT",
            "MATIC/USDT",
            "LINK/USDT",
        ]

    async def start_streaming(self):
        """Start market data streaming"""
        try:
            logger.info("🚀 Starting market data service...")

            # Initialize exchanges
            await self._initialize_exchanges()

            # Start streaming for default symbols
            self.running = True

            # Start background tasks
            asyncio.create_task(self._price_update_loop())
            asyncio.create_task(self._orderbook_update_loop())

            logger.info("✅ Market data service started successfully")

        except Exception as e:
            logger.error(f"❌ Failed to start market data service: {str(e)}")
            raise

    async def stop_streaming(self):
        """Stop market data streaming"""
        logger.info("🛑 Stopping market data service...")

        self.running = False

        # Close WebSocket connections
        for ws in self.websocket_connections.values():
            if ws and not ws.closed:
                await ws.close()

        # Close exchange connections
        for exchange in self.exchanges.values():
            if hasattr(exchange, "close"):
                await exchange.close()

        logger.info("✅ Market data service stopped")

    async def _initialize_exchanges(self):
        """Initialize exchange connections"""
        # Binance
        if settings.BINANCE_API_KEY:
            self.exchanges["binance"] = ccxt.binance(
                {
                    "apiKey": settings.BINANCE_API_KEY,
                    "secret": settings.BINANCE_SECRET_KEY,
                    "sandbox": settings.BINANCE_TESTNET,
                    "enableRateLimit": True,
                }
            )

        # Add more exchanges as needed
        logger.info(f"Initialized {len(self.exchanges)} exchanges")

    async def _price_update_loop(self):
        """Background loop to update prices"""
        while self.running:
            try:
                # Fetch prices for all symbols
                for symbol in self.default_symbols:
                    await self._update_ticker(symbol)

                # Sleep between updates
                await asyncio.sleep(1)

            except Exception as e:
                logger.error(f"Error in price update loop: {str(e)}")
                await asyncio.sleep(5)

    async def _orderbook_update_loop(self):
        """Background loop to update order books"""
        while self.running:
            try:
                # Update order books for subscribed symbols
                for symbol in self.subscribers.keys():
                    await self._update_orderbook(symbol)

                await asyncio.sleep(2)

            except Exception as e:
                logger.error(f"Error in orderbook update loop: {str(e)}")
                await asyncio.sleep(5)

    async def _update_ticker(self, symbol: str):
        """Update ticker data for a symbol"""
        try:
            if "binance" in self.exchanges:
                exchange = self.exchanges["binance"]

                # Fetch ticker
                ticker_data = exchange.fetch_ticker(symbol)

                ticker = Ticker(
                    symbol=symbol,
                    price=float(ticker_data["last"]),
                    change_24h=float(ticker_data["change"])
                    if ticker_data["change"]
                    else 0,
                    change_24h_percent=float(ticker_data["percentage"])
                    if ticker_data["percentage"]
                    else 0,
                    volume_24h=float(ticker_data["baseVolume"])
                    if ticker_data["baseVolume"]
                    else 0,
                    high_24h=float(ticker_data["high"]) if ticker_data["high"] else 0,
                    low_24h=float(ticker_data["low"]) if ticker_data["low"] else 0,
                    timestamp=datetime.now(),
                )

                self.price_cache[symbol] = ticker

                # Notify subscribers
                await self._notify_subscribers(symbol, "ticker", ticker)

        except Exception as e:
            logger.error(f"Error updating ticker for {symbol}: {str(e)}")

    async def _update_orderbook(self, symbol: str):
        """Update order book data for a symbol"""
        try:
            if "binance" in self.exchanges:
                exchange = self.exchanges["binance"]

                # Fetch order book
                orderbook_data = exchange.fetch_order_book(symbol, limit=20)

                orderbook = OrderBookData(
                    symbol=symbol,
                    bids=orderbook_data["bids"],
                    asks=orderbook_data["asks"],
                    timestamp=datetime.now(),
                )

                self.orderbook_cache[symbol] = orderbook

                # Notify subscribers
                await self._notify_subscribers(symbol, "orderbook", orderbook)

        except Exception as e:
            logger.error(f"Error updating orderbook for {symbol}: {str(e)}")

    async def _notify_subscribers(self, symbol: str, data_type: str, data: Any):
        """Notify WebSocket subscribers of updates"""
        if symbol not in self.subscribers:
            return

        message = {
            "type": data_type,
            "symbol": symbol,
            "timestamp": data.timestamp.isoformat(),
            "data": self._serialize_data(data),
        }

        # Send to all subscribers for this symbol
        for callback in self.subscribers[symbol]:
            try:
                await callback(message)
            except Exception as e:
                logger.error(f"Error notifying subscriber: {str(e)}")

    def _serialize_data(self, data: Any) -> Dict[str, Any]:
        """Serialize data objects to dictionaries"""
        if isinstance(data, Ticker):
            return {
                "price": data.price,
                "change_24h": data.change_24h,
                "change_24h_percent": data.change_24h_percent,
                "volume_24h": data.volume_24h,
                "high_24h": data.high_24h,
                "low_24h": data.low_24h,
            }
        elif isinstance(data, OrderBookData):
            return {
                "bids": data.bids[:10],  # Top 10 bids
                "asks": data.asks[:10],  # Top 10 asks
            }
        return {}

    def subscribe_to_symbol(self, symbol: str, callback: Callable):
        """Subscribe to real-time data for a symbol"""
        if symbol not in self.subscribers:
            self.subscribers[symbol] = []

        self.subscribers[symbol].append(callback)
        logger.info(f"📡 New subscription for {symbol}")

    def unsubscribe_from_symbol(self, symbol: str, callback: Callable):
        """Unsubscribe from a symbol"""
        if symbol in self.subscribers:
            try:
                self.subscribers[symbol].remove(callback)
                if not self.subscribers[symbol]:
                    del self.subscribers[symbol]
                logger.info(f"📡 Unsubscribed from {symbol}")
            except ValueError:
                pass

    def get_ticker(self, symbol: str) -> Optional[Ticker]:
        """Get current ticker for a symbol"""
        return self.price_cache.get(symbol)

    def get_orderbook(self, symbol: str) -> Optional[OrderBookData]:
        """Get current order book for a symbol"""
        return self.orderbook_cache.get(symbol)

    def get_all_tickers(self) -> Dict[str, Ticker]:
        """Get all cached tickers"""
        return self.price_cache.copy()

    async def get_historical_data(
        self, symbol: str, timeframe: str = "1h", limit: int = 100
    ) -> Optional[pd.DataFrame]:
        """Get historical OHLCV data"""
        try:
            if "binance" in self.exchanges:
                exchange = self.exchanges["binance"]

                # Fetch OHLCV data
                ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)

                if not ohlcv:
                    return None

                # Convert to DataFrame
                df = pd.DataFrame(
                    ohlcv,
                    columns=["timestamp", "open", "high", "low", "close", "volume"],
                )
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

                return df

        except Exception as e:
            logger.error(f"Error fetching historical data for {symbol}: {str(e)}")

        return None

    async def get_price_feed(self) -> Dict[str, Any]:
        """Get current price feed for dashboard"""
        feed = {}

        for symbol, ticker in self.price_cache.items():
            feed[symbol] = {
                "price": ticker.price,
                "change_24h_percent": ticker.change_24h_percent,
                "volume_24h": ticker.volume_24h,
                "timestamp": ticker.timestamp.isoformat(),
            }

        return feed
