"""
Binance WebSocket Real-Time Price Streaming Service
No API key required - uses public WebSocket streams

Binance WebSocket Streams:
  - wss://stream.binance.com:9443/ws/<streamName>
  - wss://stream.binance.com:9443/stream?streams=<stream1>/<stream2>

Available streams (no auth):
  - <symbol>@trade         → Real-time trades
  - <symbol>@kline_<interval> → Candlestick/Kline data
  - <symbol>@ticker        → 24h rolling ticker
  - <symbol>@miniTicker    → Mini ticker (lightweight)
  - <symbol>@depth<levels> → Order book depth
  - <symbol>@bookTicker    → Best bid/ask
"""

import asyncio
import json
import time
from typing import Dict, List, Set, Optional, Any, Callable
from datetime import datetime
from dataclasses import dataclass, field
import websockets
from websockets.exceptions import ConnectionClosed
import aiohttp

from app.core.logging import get_logger

logger = get_logger(__name__)

# Binance WebSocket endpoints
BINANCE_WS_BASE = "wss://stream.binance.com:9443"
BINANCE_WS_SINGLE = f"{BINANCE_WS_BASE}/ws"
BINANCE_WS_COMBINED = f"{BINANCE_WS_BASE}/stream"
BINANCE_REST_BASE = "https://api.binance.com/api/v3"


@dataclass
class LiveTicker:
    """Real-time ticker data from Binance WebSocket"""

    symbol: str
    price: float
    bid_price: float
    ask_price: float
    change_24h: float
    change_24h_percent: float
    volume_24h: float
    quote_volume_24h: float
    high_24h: float
    low_24h: float
    open_24h: float
    trades_count: int
    timestamp: datetime


@dataclass
class LiveTrade:
    """Real-time trade data"""

    symbol: str
    price: float
    quantity: float
    is_buyer_maker: bool
    trade_id: int
    timestamp: datetime


@dataclass
class LiveKline:
    """Real-time candlestick data"""

    symbol: str
    interval: str
    open_time: datetime
    close_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    trades_count: int
    is_closed: bool


@dataclass
class LiveOrderBook:
    """Real-time order book snapshot"""

    symbol: str
    bids: List[List[float]]  # [[price, qty], ...]
    asks: List[List[float]]
    last_update_id: int
    timestamp: datetime


class BinanceWebSocketService:
    """
    Binance WebSocket real-time data streaming service.
    No API key required - uses public streams only.

    Features:
    - Real-time price ticker streams
    - Live trade streams
    - Candlestick/Kline streams
    - Order book depth streams
    - Auto-reconnection with exponential backoff
    - Multi-symbol combined streams
    """

    def __init__(self):
        self.running = False
        self._ws_connection = None
        self._reconnect_attempts = 0
        self._max_reconnect_attempts = 50
        self._reconnect_delay = 1.0  # seconds, will increase exponentially

        # Data caches
        self.tickers: Dict[str, LiveTicker] = {}
        self.recent_trades: Dict[str, List[LiveTrade]] = {}
        self.klines: Dict[str, Dict[str, LiveKline]] = {}  # symbol -> {interval: kline}
        self.orderbooks: Dict[str, LiveOrderBook] = {}

        # Subscribed symbols and streams
        self.subscribed_symbols: Set[str] = set()
        self.active_streams: Set[str] = set()

        # Callbacks for external subscribers (e.g., WebSocket manager)
        self._ticker_callbacks: List[Callable] = []
        self._trade_callbacks: List[Callable] = []
        self._kline_callbacks: List[Callable] = []
        self._orderbook_callbacks: List[Callable] = []

        # Default symbols to track
        self.default_symbols = [
            "btcusdt",
            "ethusdt",
            "bnbusdt",
            "adausdt",
            "solusdt",
            "xrpusdt",
            "dotusdt",
            "dogeusdt",
            "avaxusdt",
            "maticusdt",
            "linkusdt",
            "ltcusdt",
        ]

        # Stats
        self._messages_received = 0
        self._last_message_time: Optional[datetime] = None
        self._connection_start_time: Optional[datetime] = None

        logger.info("Binance WebSocket Service initialized")

    # ─── Public API ──────────────────────────────────────────────

    async def start(self, symbols: Optional[List[str]] = None):
        """Start the WebSocket streaming service"""
        if self.running:
            logger.warning("WebSocket service is already running")
            return

        target_symbols = symbols or self.default_symbols
        # Normalize symbol format: BTC/USDT -> btcusdt
        self.subscribed_symbols = {self._normalize_symbol(s) for s in target_symbols}

        self.running = True
        self._connection_start_time = datetime.now()

        logger.info(
            f"Starting Binance WebSocket for {len(self.subscribed_symbols)} symbols"
        )

        # Fetch initial snapshot via REST API
        await self._fetch_initial_tickers()

        # Start WebSocket stream
        asyncio.create_task(self._run_combined_stream())

        logger.info("Binance WebSocket Service started successfully")

    async def stop(self):
        """Stop the WebSocket streaming service"""
        logger.info("Stopping Binance WebSocket Service...")
        self.running = False

        if self._ws_connection:
            await self._ws_connection.close()
            self._ws_connection = None

        logger.info("Binance WebSocket Service stopped")

    def get_ticker(self, symbol: str) -> Optional[LiveTicker]:
        """Get current ticker for a symbol"""
        normalized = self._normalize_symbol(symbol)
        return self.tickers.get(normalized)

    def get_all_tickers(self) -> Dict[str, LiveTicker]:
        """Get all cached tickers"""
        return self.tickers.copy()

    def get_price(self, symbol: str) -> Optional[float]:
        """Get current price for a symbol"""
        ticker = self.get_ticker(symbol)
        return ticker.price if ticker else None

    def get_orderbook(self, symbol: str) -> Optional[LiveOrderBook]:
        """Get current order book for a symbol"""
        normalized = self._normalize_symbol(symbol)
        return self.orderbooks.get(normalized)

    def get_recent_trades(self, symbol: str, limit: int = 50) -> List[LiveTrade]:
        """Get recent trades for a symbol"""
        normalized = self._normalize_symbol(symbol)
        trades = self.recent_trades.get(normalized, [])
        return trades[-limit:]

    def get_kline(self, symbol: str, interval: str = "1m") -> Optional[LiveKline]:
        """Get current kline for a symbol and interval"""
        normalized = self._normalize_symbol(symbol)
        return self.klines.get(normalized, {}).get(interval)

    def on_ticker_update(self, callback: Callable):
        """Register callback for ticker updates"""
        self._ticker_callbacks.append(callback)

    def on_trade_update(self, callback: Callable):
        """Register callback for trade updates"""
        self._trade_callbacks.append(callback)

    def on_kline_update(self, callback: Callable):
        """Register callback for kline updates"""
        self._kline_callbacks.append(callback)

    def on_orderbook_update(self, callback: Callable):
        """Register callback for order book updates"""
        self._orderbook_callbacks.append(callback)

    async def add_symbol(self, symbol: str):
        """Add a new symbol to track (requires reconnection)"""
        normalized = self._normalize_symbol(symbol)
        if normalized not in self.subscribed_symbols:
            self.subscribed_symbols.add(normalized)
            logger.info(f"Added symbol: {normalized}")
            # Restart stream to include new symbol
            if self.running:
                await self._restart_stream()

    async def remove_symbol(self, symbol: str):
        """Remove a symbol from tracking"""
        normalized = self._normalize_symbol(symbol)
        self.subscribed_symbols.discard(normalized)
        self.tickers.pop(normalized, None)
        self.recent_trades.pop(normalized, None)
        self.klines.pop(normalized, None)
        self.orderbooks.pop(normalized, None)
        logger.info(f"Removed symbol: {normalized}")

    def get_stats(self) -> Dict[str, Any]:
        """Get service statistics"""
        uptime = None
        if self._connection_start_time:
            uptime = (datetime.now() - self._connection_start_time).total_seconds()

        return {
            "running": self.running,
            "subscribed_symbols": len(self.subscribed_symbols),
            "symbols": list(self.subscribed_symbols),
            "cached_tickers": len(self.tickers),
            "messages_received": self._messages_received,
            "last_message": self._last_message_time.isoformat()
            if self._last_message_time
            else None,
            "reconnect_attempts": self._reconnect_attempts,
            "uptime_seconds": uptime,
            "active_streams": list(self.active_streams),
        }

    # ─── REST API (Initial Data Fetch) ───────────────────────────

    async def _fetch_initial_tickers(self):
        """Fetch initial ticker data via REST API (no auth required)"""
        try:
            url = f"{BINANCE_REST_BASE}/ticker/24hr"
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as response:
                    if response.status == 200:
                        data = await response.json()
                        count = 0
                        for item in data:
                            sym = item["symbol"].lower()
                            if sym in self.subscribed_symbols:
                                self.tickers[sym] = LiveTicker(
                                    symbol=sym,
                                    price=float(item["lastPrice"]),
                                    bid_price=float(item["bidPrice"]),
                                    ask_price=float(item["askPrice"]),
                                    change_24h=float(item["priceChange"]),
                                    change_24h_percent=float(
                                        item["priceChangePercent"]
                                    ),
                                    volume_24h=float(item["volume"]),
                                    quote_volume_24h=float(item["quoteVolume"]),
                                    high_24h=float(item["highPrice"]),
                                    low_24h=float(item["lowPrice"]),
                                    open_24h=float(item["openPrice"]),
                                    trades_count=int(item["count"]),
                                    timestamp=datetime.now(),
                                )
                                count += 1
                        logger.info(
                            f"Fetched initial tickers for {count} symbols via REST"
                        )
                    else:
                        logger.error(f"REST API error: {response.status}")
        except Exception as e:
            logger.error(f"Failed to fetch initial tickers: {e}")

    async def fetch_historical_klines(
        self, symbol: str, interval: str = "1h", limit: int = 500
    ) -> List[Dict[str, Any]]:
        """
        Fetch historical kline/candlestick data via REST API (no auth required)
        Returns list of OHLCV dicts
        """
        try:
            normalized = self._normalize_symbol(symbol)
            url = f"{BINANCE_REST_BASE}/klines"
            params = {
                "symbol": normalized.upper(),
                "interval": interval,
                "limit": min(limit, 1000),
            }

            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        raw = await response.json()
                        klines = []
                        for k in raw:
                            klines.append(
                                {
                                    "timestamp": datetime.fromtimestamp(
                                        k[0] / 1000
                                    ).isoformat(),
                                    "open": float(k[1]),
                                    "high": float(k[2]),
                                    "low": float(k[3]),
                                    "close": float(k[4]),
                                    "volume": float(k[5]),
                                    "close_time": datetime.fromtimestamp(
                                        k[6] / 1000
                                    ).isoformat(),
                                    "quote_volume": float(k[7]),
                                    "trades": int(k[8]),
                                }
                            )
                        return klines
                    else:
                        logger.error(f"Klines REST error: {response.status}")
                        return []
        except Exception as e:
            logger.error(f"Failed to fetch historical klines: {e}")
            return []

    async def fetch_orderbook_snapshot(
        self, symbol: str, limit: int = 20
    ) -> Optional[LiveOrderBook]:
        """Fetch order book snapshot via REST API (no auth required)"""
        try:
            normalized = self._normalize_symbol(symbol)
            url = f"{BINANCE_REST_BASE}/depth"
            params = {"symbol": normalized.upper(), "limit": min(limit, 5000)}

            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        orderbook = LiveOrderBook(
                            symbol=normalized,
                            bids=[[float(p), float(q)] for p, q in data["bids"]],
                            asks=[[float(p), float(q)] for p, q in data["asks"]],
                            last_update_id=data["lastUpdateId"],
                            timestamp=datetime.now(),
                        )
                        self.orderbooks[normalized] = orderbook
                        return orderbook
                    else:
                        logger.error(f"Depth REST error: {response.status}")
                        return None
        except Exception as e:
            logger.error(f"Failed to fetch orderbook: {e}")
            return None

    # ─── WebSocket Stream Management ─────────────────────────────

    async def _run_combined_stream(self):
        """Run combined WebSocket stream for all subscribed symbols"""
        while self.running:
            try:
                streams = self._build_stream_list()
                if not streams:
                    logger.warning("No streams to subscribe to")
                    await asyncio.sleep(5)
                    continue

                url = f"{BINANCE_WS_COMBINED}?streams={'/'.join(streams)}"
                self.active_streams = set(streams)

                logger.info(
                    f"Connecting to Binance WebSocket with {len(streams)} streams..."
                )

                async with websockets.connect(
                    url,
                    ping_interval=20,
                    ping_timeout=10,
                    close_timeout=5,
                    max_size=10 * 1024 * 1024,  # 10MB max message
                ) as ws:
                    self._ws_connection = ws
                    self._reconnect_attempts = 0
                    self._reconnect_delay = 1.0

                    logger.info(
                        f"Connected to Binance WebSocket ({len(streams)} streams)"
                    )

                    async for message in ws:
                        if not self.running:
                            break
                        await self._handle_ws_message(message)

            except ConnectionClosed as e:
                logger.warning(f"WebSocket connection closed: {e}")
            except Exception as e:
                logger.error(f"WebSocket error: {e}")

            # Reconnection logic
            if self.running:
                self._reconnect_attempts += 1
                if self._reconnect_attempts > self._max_reconnect_attempts:
                    logger.error("Max reconnection attempts reached, stopping")
                    self.running = False
                    break

                delay = min(
                    self._reconnect_delay * (2 ** min(self._reconnect_attempts, 6)), 60
                )
                logger.info(
                    f"Reconnecting in {delay:.1f}s (attempt {self._reconnect_attempts})"
                )
                await asyncio.sleep(delay)

    def _build_stream_list(self) -> List[str]:
        """Build list of WebSocket stream names"""
        streams = []
        for symbol in self.subscribed_symbols:
            streams.append(f"{symbol}@ticker")  # 24h ticker
            streams.append(f"{symbol}@trade")  # Real-time trades
            streams.append(f"{symbol}@kline_1m")  # 1-minute klines
            streams.append(f"{symbol}@bookTicker")  # Best bid/ask
        return streams

    async def _restart_stream(self):
        """Restart the WebSocket stream (e.g., when symbols change)"""
        logger.info("Restarting WebSocket stream...")
        if self._ws_connection:
            await self._ws_connection.close()

    # ─── Message Handlers ────────────────────────────────────────

    async def _handle_ws_message(self, raw_message: str):
        """Route incoming WebSocket messages to appropriate handlers"""
        try:
            data = json.loads(raw_message)
            self._messages_received += 1
            self._last_message_time = datetime.now()

            # Combined stream format: {"stream": "...", "data": {...}}
            stream = data.get("stream", "")
            payload = data.get("data", data)

            if "@ticker" in stream:
                await self._handle_ticker(payload)
            elif "@trade" in stream:
                await self._handle_trade(payload)
            elif "@kline" in stream:
                await self._handle_kline(payload)
            elif "@bookTicker" in stream:
                await self._handle_book_ticker(payload)

        except json.JSONDecodeError:
            logger.error("Failed to parse WebSocket message")
        except Exception as e:
            logger.error(f"Error handling WebSocket message: {e}")

    async def _handle_ticker(self, data: Dict):
        """Handle 24hr ticker stream data"""
        try:
            symbol = data["s"].lower()  # e.g., "BTCUSDT" -> "btcusdt"

            ticker = LiveTicker(
                symbol=symbol,
                price=float(data["c"]),  # Last price
                bid_price=float(data["b"]),  # Best bid
                ask_price=float(data["a"]),  # Best ask
                change_24h=float(data["p"]),  # Price change
                change_24h_percent=float(data["P"]),  # Price change %
                volume_24h=float(data["v"]),  # Base volume
                quote_volume_24h=float(data["q"]),  # Quote volume
                high_24h=float(data["h"]),  # High
                low_24h=float(data["l"]),  # Low
                open_24h=float(data["o"]),  # Open
                trades_count=int(data["n"]),  # Number of trades
                timestamp=datetime.now(),
            )

            self.tickers[symbol] = ticker

            # Notify callbacks
            for callback in self._ticker_callbacks:
                try:
                    await callback(ticker)
                except Exception as e:
                    logger.error(f"Ticker callback error: {e}")

        except (KeyError, ValueError) as e:
            logger.error(f"Error parsing ticker data: {e}")

    async def _handle_trade(self, data: Dict):
        """Handle real-time trade stream data"""
        try:
            symbol = data["s"].lower()

            trade = LiveTrade(
                symbol=symbol,
                price=float(data["p"]),
                quantity=float(data["q"]),
                is_buyer_maker=data["m"],
                trade_id=data["t"],
                timestamp=datetime.fromtimestamp(data["T"] / 1000),
            )

            # Store recent trades (keep last 200)
            if symbol not in self.recent_trades:
                self.recent_trades[symbol] = []
            self.recent_trades[symbol].append(trade)
            if len(self.recent_trades[symbol]) > 200:
                self.recent_trades[symbol] = self.recent_trades[symbol][-200:]

            # Notify callbacks
            for callback in self._trade_callbacks:
                try:
                    await callback(trade)
                except Exception as e:
                    logger.error(f"Trade callback error: {e}")

        except (KeyError, ValueError) as e:
            logger.error(f"Error parsing trade data: {e}")

    async def _handle_kline(self, data: Dict):
        """Handle kline/candlestick stream data"""
        try:
            k = data["k"]
            symbol = data["s"].lower()
            interval = k["i"]

            kline = LiveKline(
                symbol=symbol,
                interval=interval,
                open_time=datetime.fromtimestamp(k["t"] / 1000),
                close_time=datetime.fromtimestamp(k["T"] / 1000),
                open=float(k["o"]),
                high=float(k["h"]),
                low=float(k["l"]),
                close=float(k["c"]),
                volume=float(k["v"]),
                trades_count=int(k["n"]),
                is_closed=k["x"],
            )

            # Store kline
            if symbol not in self.klines:
                self.klines[symbol] = {}
            self.klines[symbol][interval] = kline

            # Notify callbacks
            for callback in self._kline_callbacks:
                try:
                    await callback(kline)
                except Exception as e:
                    logger.error(f"Kline callback error: {e}")

        except (KeyError, ValueError) as e:
            logger.error(f"Error parsing kline data: {e}")

    async def _handle_book_ticker(self, data: Dict):
        """Handle best bid/ask stream data"""
        try:
            symbol = data["s"].lower()

            # Update ticker bid/ask if ticker exists
            if symbol in self.tickers:
                self.tickers[symbol].bid_price = float(data["b"])
                self.tickers[symbol].ask_price = float(data["a"])

        except (KeyError, ValueError) as e:
            logger.error(f"Error parsing book ticker data: {e}")

    # ─── Utility ─────────────────────────────────────────────────

    def _normalize_symbol(self, symbol: str) -> str:
        """
        Normalize symbol format to Binance lowercase format
        'BTC/USDT' -> 'btcusdt'
        'BTCUSDT'  -> 'btcusdt'
        'btcusdt'  -> 'btcusdt'
        """
        return symbol.replace("/", "").replace("-", "").lower()

    def format_symbol(self, symbol: str) -> str:
        """
        Format symbol to human-readable format
        'btcusdt' -> 'BTC/USDT'
        """
        s = symbol.upper()
        if s.endswith("USDT"):
            return f"{s[:-4]}/USDT"
        elif s.endswith("BTC"):
            return f"{s[:-3]}/BTC"
        elif s.endswith("ETH"):
            return f"{s[:-3]}/ETH"
        elif s.endswith("BNB"):
            return f"{s[:-3]}/BNB"
        return s


# ─── Singleton Instance ──────────────────────────────────────────

binance_ws = BinanceWebSocketService()
