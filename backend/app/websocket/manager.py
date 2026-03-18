"""
WebSocket Connection Manager
Handles real-time communication between frontend and backend.

Bridge architecture:
  Binance WS  ──callback──►  WebSocketManager  ──push──►  Frontend clients
  (bookTicker / ticker / kline)                (subscribed by symbol)

Message types sent to clients:
  price_update   — lowest-latency mid price from @bookTicker
  ticker_update  — 24h stats from @ticker
  kline_update   — candle close from @kline
  orderbook      — REST snapshot on demand
  tickers        — all cached tickers on demand
  amd_result     — AMD analysis result on demand
"""

import json
import asyncio
from typing import Dict, List, Set, Any, Optional
from fastapi import WebSocket, WebSocketDisconnect
from datetime import datetime, timezone
import uuid

from app.core.logging import get_logger

logger = get_logger(__name__)


class WebSocketManager:
    """
    Manages WebSocket connections for real-time trading data.

    Subscribes to Binance WebSocket callbacks (best_price / ticker / kline)
    and forwards updates to all frontend clients subscribed to the relevant symbol.
    """

    def __init__(self):
        # Active WebSocket connections
        self.active_connections: List[WebSocket] = []

        # Connection metadata
        self.connection_info: Dict[WebSocket, Dict[str, Any]] = {}

        # Subscriptions per connection
        self.subscriptions: Dict[WebSocket, Set[str]] = {}

        # Symbol subscribers  (normalised symbol → set of websockets)
        self.symbol_subscribers: Dict[str, Set[WebSocket]] = {}

        # Message handlers
        self.message_handlers = {
            "subscribe": self._handle_subscribe,
            "unsubscribe": self._handle_unsubscribe,
            "amd_analysis": self._handle_amd_analysis,
            "backtest_request": self._handle_backtest_request,
            "get_tickers": self._handle_get_tickers,
            "get_orderbook": self._handle_get_orderbook,
            "ping": self._handle_ping,
        }

        # Lazy-imported service references (set by register_binance_bridge)
        self._binance_ws = None
        self._amd_detector = None

    # ── Bridge Registration ────────────────────────────────────────

    def register_binance_bridge(self, binance_ws_instance, amd_detector_instance):
        """
        Wire Binance WebSocket callbacks so every incoming update is
        forwarded to subscribed frontend clients.

        Call once at application startup (after binance_ws.start()).
        """
        self._binance_ws = binance_ws_instance
        self._amd_detector = amd_detector_instance

        # Register callbacks
        binance_ws_instance.on_best_price_update(self._on_best_price)
        binance_ws_instance.on_ticker_update(self._on_ticker)
        binance_ws_instance.on_kline_update(self._on_kline)

        logger.info("WebSocketManager ↔ Binance bridge registered")

    # ── Binance Callbacks ──────────────────────────────────────────

    async def _on_best_price(self, bp) -> None:
        """
        Called by binance_ws on every @bookTicker update (~1-2ms latency).
        Pushes lowest-latency price to all frontend clients subscribed to this symbol.
        """
        symbol_norm = bp.symbol.lower()  # e.g. "btcusdt"
        symbol_ui = self._to_ui_symbol(symbol_norm)  # e.g. "BTC/USDT"

        subscribers = (
            self.symbol_subscribers.get(symbol_norm)
            or self.symbol_subscribers.get(symbol_ui)
            or set()
        )
        if not subscribers:
            return

        message = {
            "type": "price_update",
            "symbol": symbol_ui,
            "bid": bp.bid,
            "ask": bp.ask,
            "mid": bp.mid,
            "bid_qty": bp.bid_qty,
            "ask_qty": bp.ask_qty,
            "spread": round(bp.ask - bp.bid, 8),
            "timestamp": bp.timestamp.isoformat(),
        }

        await self._send_to_set(subscribers, message)

    async def _on_ticker(self, ticker) -> None:
        """
        Called by binance_ws on every @ticker update (~100ms).
        Pushes 24h stats to subscribed clients.
        """
        symbol_norm = ticker.symbol.lower()
        symbol_ui = self._to_ui_symbol(symbol_norm)

        subscribers = (
            self.symbol_subscribers.get(symbol_norm)
            or self.symbol_subscribers.get(symbol_ui)
            or set()
        )
        if not subscribers:
            return

        message = {
            "type": "ticker_update",
            "symbol": symbol_ui,
            "price": ticker.price,
            "bid": ticker.bid_price,
            "ask": ticker.ask_price,
            "change_24h": ticker.change_24h,
            "change_24h_pct": ticker.change_24h_percent,
            "volume_24h": ticker.volume_24h,
            "quote_volume_24h": ticker.quote_volume_24h,
            "high_24h": ticker.high_24h,
            "low_24h": ticker.low_24h,
            "open_24h": ticker.open_24h,
            "trades_count": ticker.trades_count,
            "timestamp": ticker.timestamp.isoformat(),
        }

        await self._send_to_set(subscribers, message)

    async def _on_kline(self, kline) -> None:
        """
        Called by binance_ws on every @kline update.
        Pushes candle data to subscribed clients.
        """
        symbol_norm = kline.symbol.lower()
        symbol_ui = self._to_ui_symbol(symbol_norm)

        subscribers = (
            self.symbol_subscribers.get(symbol_norm)
            or self.symbol_subscribers.get(symbol_ui)
            or set()
        )
        if not subscribers:
            return

        message = {
            "type": "kline_update",
            "symbol": symbol_ui,
            "interval": kline.interval,
            "open": kline.open,
            "high": kline.high,
            "low": kline.low,
            "close": kline.close,
            "volume": kline.volume,
            "trades": kline.trades_count,
            "is_closed": kline.is_closed,
            "open_time": kline.open_time.isoformat(),
            "close_time": kline.close_time.isoformat(),
        }

        await self._send_to_set(subscribers, message)

    # ── Connection Management ──────────────────────────────────────

    async def connect(self, websocket: WebSocket):
        """Accept new WebSocket connection"""
        await websocket.accept()

        connection_id = str(uuid.uuid4())
        self.active_connections.append(websocket)
        self.connection_info[websocket] = {
            "id": connection_id,
            "connected_at": datetime.now(timezone.utc),
            "last_ping": datetime.now(timezone.utc),
            "ip": websocket.client.host if websocket.client else "unknown",
        }
        self.subscriptions[websocket] = set()

        logger.info(f"New WebSocket connection: {connection_id}")

        await self.send_personal_message(
            websocket,
            {
                "type": "connection_established",
                "connection_id": connection_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "message": "Connected to Crypto Trading Platform",
            },
        )

    def disconnect(self, websocket: WebSocket):
        """Handle WebSocket disconnection"""
        if websocket in self.active_connections:
            info = self.connection_info.get(websocket, {})
            cid = info.get("id", "unknown")

            # Remove from all symbol subscriptions
            if websocket in self.subscriptions:
                for symbol in self.subscriptions[websocket]:
                    if symbol in self.symbol_subscribers:
                        self.symbol_subscribers[symbol].discard(websocket)
                        if not self.symbol_subscribers[symbol]:
                            del self.symbol_subscribers[symbol]

            self.active_connections.remove(websocket)
            self.connection_info.pop(websocket, None)
            self.subscriptions.pop(websocket, None)

            logger.info(f"WebSocket disconnected: {cid}")

    async def disconnect_all(self):
        """Disconnect all active connections"""
        logger.info("Disconnecting all WebSocket connections...")
        for ws in self.active_connections.copy():
            try:
                await ws.close()
                self.disconnect(ws)
            except Exception as e:
                logger.error(f"Error disconnecting WebSocket: {e}")

    async def send_personal_message(
        self, websocket: WebSocket, message: Dict[str, Any]
    ):
        """Send message to a specific client"""
        try:
            await websocket.send_text(json.dumps(message, default=str))
        except Exception as e:
            logger.error(f"Error sending WS message: {e}")
            self.disconnect(websocket)

    async def broadcast_message(self, message: Dict[str, Any]):
        """Broadcast to all connected clients"""
        if not self.active_connections:
            return
        disconnected = []
        for ws in self.active_connections:
            try:
                await ws.send_text(json.dumps(message, default=str))
            except Exception:
                disconnected.append(ws)
        for ws in disconnected:
            self.disconnect(ws)

    async def send_to_symbol_subscribers(self, symbol: str, message: Dict[str, Any]):
        """Send to all subscribers of a specific symbol"""
        subscribers = self.symbol_subscribers.get(symbol, set())
        await self._send_to_set(subscribers, message)

    async def _send_to_set(self, subscribers: Set[WebSocket], message: Dict[str, Any]):
        """Send message to a set of websockets, cleaning up dead ones."""
        if not subscribers:
            return
        disconnected = []
        msg_str = json.dumps(message, default=str)
        for ws in list(subscribers):
            try:
                await ws.send_text(msg_str)
            except Exception:
                disconnected.append(ws)
        for ws in disconnected:
            self.disconnect(ws)

    # ── Subscription Management ────────────────────────────────────

    async def subscribe_to_symbol(
        self, websocket: WebSocket, symbol: str, timeframe: str = "1m"
    ):
        """Subscribe a frontend client to real-time updates for a symbol"""
        norm = self._normalise(symbol)

        if websocket not in self.subscriptions:
            self.subscriptions[websocket] = set()
        self.subscriptions[websocket].add(norm)

        if norm not in self.symbol_subscribers:
            self.symbol_subscribers[norm] = set()
        self.symbol_subscribers[norm].add(websocket)

        logger.info(f"WebSocket subscribed to {norm}")

        # Send current snapshot immediately (if available)
        if self._binance_ws:
            bp = self._binance_ws.get_best_price(norm)
            if bp:
                await self.send_personal_message(
                    websocket,
                    {
                        "type": "price_update",
                        "symbol": self._to_ui_symbol(norm),
                        "bid": bp.bid,
                        "ask": bp.ask,
                        "mid": bp.mid,
                        "bid_qty": bp.bid_qty,
                        "ask_qty": bp.ask_qty,
                        "spread": round(bp.ask - bp.bid, 8),
                        "timestamp": bp.timestamp.isoformat(),
                    },
                )

        await self.send_personal_message(
            websocket,
            {
                "type": "subscription_confirmed",
                "symbol": self._to_ui_symbol(norm),
                "timeframe": timeframe,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

    async def unsubscribe_from_symbol(self, websocket: WebSocket, symbol: str):
        """Unsubscribe a client from symbol updates"""
        norm = self._normalise(symbol)

        if websocket in self.subscriptions:
            self.subscriptions[websocket].discard(norm)

        if norm in self.symbol_subscribers:
            self.symbol_subscribers[norm].discard(websocket)
            if not self.symbol_subscribers[norm]:
                del self.symbol_subscribers[norm]

        logger.info(f"WebSocket unsubscribed from {norm}")

        await self.send_personal_message(
            websocket,
            {
                "type": "unsubscription_confirmed",
                "symbol": self._to_ui_symbol(norm),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

    # ── Message Handlers ───────────────────────────────────────────

    async def handle_message(self, websocket: WebSocket, message: str):
        """Route incoming WebSocket message to the appropriate handler"""
        try:
            data = json.loads(message)
            message_type = data.get("type")

            if message_type in self.message_handlers:
                await self.message_handlers[message_type](websocket, data)
            else:
                await self.send_personal_message(
                    websocket,
                    {
                        "type": "error",
                        "message": f"Unknown message type: {message_type}",
                    },
                )

        except json.JSONDecodeError:
            await self.send_personal_message(
                websocket, {"type": "error", "message": "Invalid JSON"}
            )
        except Exception as e:
            logger.error(f"Error handling WS message: {e}")
            await self.send_personal_message(
                websocket, {"type": "error", "message": str(e)}
            )

    async def _handle_subscribe(self, websocket: WebSocket, data: Dict[str, Any]):
        symbol = data.get("symbol")
        timeframe = data.get("timeframe", "1m")
        if not symbol:
            await self.send_personal_message(
                websocket, {"type": "error", "message": "symbol is required"}
            )
            return
        await self.subscribe_to_symbol(websocket, symbol, timeframe)

    async def _handle_unsubscribe(self, websocket: WebSocket, data: Dict[str, Any]):
        symbol = data.get("symbol")
        if not symbol:
            await self.send_personal_message(
                websocket, {"type": "error", "message": "symbol is required"}
            )
            return
        await self.unsubscribe_from_symbol(websocket, symbol)

    async def _handle_amd_analysis(self, websocket: WebSocket, data: Dict[str, Any]):
        """Run real AMD analysis via amd_detector and send result."""
        symbol = data.get("symbol", "BTCUSDT")
        timeframe = data.get("timeframe", "1h")

        if self._amd_detector is None:
            await self.send_personal_message(
                websocket, {"type": "error", "message": "AMD detector not available"}
            )
            return

        try:
            result = await self._amd_detector.analyze_symbol(symbol, timeframe)
            await self.send_personal_message(
                websocket,
                {
                    "type": "amd_analysis_result",
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "result": result,
                },
            )
        except Exception as e:
            logger.error(f"AMD analysis WS error: {e}")
            await self.send_personal_message(
                websocket, {"type": "error", "message": f"AMD analysis failed: {e}"}
            )

    async def _handle_backtest_request(
        self, websocket: WebSocket, data: Dict[str, Any]
    ):
        """Acknowledge backtest request — full implementation pending."""
        await self.send_personal_message(
            websocket,
            {
                "type": "backtest_started",
                "symbol": data.get("symbol", "BTCUSDT"),
                "start_date": data.get("start_date"),
                "end_date": data.get("end_date"),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "message": "Backtest queued — results will be sent when complete",
            },
        )

    async def _handle_get_tickers(self, websocket: WebSocket, data: Dict[str, Any]):
        """Return all live tickers from Binance WebSocket cache."""
        if self._binance_ws is None:
            await self.send_personal_message(
                websocket, {"type": "error", "message": "Binance stream not available"}
            )
            return

        all_tickers = self._binance_ws.get_all_tickers()
        tickers_out: Dict[str, Any] = {}

        for sym, t in all_tickers.items():
            ui = self._to_ui_symbol(sym)
            # Prefer mid price from bookTicker if available
            bp = self._binance_ws.get_best_price(sym)
            tickers_out[ui] = {
                "price": bp.mid if bp else t.price,
                "bid": t.bid_price,
                "ask": t.ask_price,
                "change_24h_pct": t.change_24h_percent,
                "volume_24h": t.volume_24h,
                "high_24h": t.high_24h,
                "low_24h": t.low_24h,
                "timestamp": t.timestamp.isoformat(),
            }

        await self.send_personal_message(
            websocket,
            {
                "type": "tickers",
                "count": len(tickers_out),
                "data": tickers_out,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

    async def _handle_get_orderbook(self, websocket: WebSocket, data: Dict[str, Any]):
        """Fetch real-time order book from Binance REST and send to client."""
        symbol = data.get("symbol", "BTCUSDT")
        depth = int(data.get("depth", 20))

        if self._binance_ws is None:
            await self.send_personal_message(
                websocket, {"type": "error", "message": "Binance stream not available"}
            )
            return

        try:
            ob = await self._binance_ws.fetch_orderbook_snapshot(symbol, depth)
            if ob is None:
                await self.send_personal_message(
                    websocket,
                    {
                        "type": "error",
                        "message": f"Could not fetch order book for {symbol}",
                    },
                )
                return

            await self.send_personal_message(
                websocket,
                {
                    "type": "orderbook",
                    "symbol": self._to_ui_symbol(symbol),
                    "bids": ob.bids[:depth],
                    "asks": ob.asks[:depth],
                    "spread": round(ob.asks[0][0] - ob.bids[0][0], 8)
                    if ob.bids and ob.asks
                    else 0,
                    "update_id": ob.last_update_id,
                    "timestamp": ob.timestamp.isoformat(),
                },
            )
        except Exception as e:
            logger.error(f"Order book WS error: {e}")
            await self.send_personal_message(
                websocket, {"type": "error", "message": f"Order book fetch failed: {e}"}
            )

    async def _handle_ping(self, websocket: WebSocket, data: Dict[str, Any]):
        if websocket in self.connection_info:
            self.connection_info[websocket]["last_ping"] = datetime.now(timezone.utc)
        await self.send_personal_message(
            websocket,
            {"type": "pong", "timestamp": datetime.now(timezone.utc).isoformat()},
        )

    # ── Stats ──────────────────────────────────────────────────────

    def get_connection_stats(self) -> Dict[str, Any]:
        return {
            "total_connections": len(self.active_connections),
            "total_subscriptions": sum(len(s) for s in self.subscriptions.values()),
            "symbols_with_subscribers": len(self.symbol_subscribers),
            "active_symbols": list(self.symbol_subscribers.keys()),
            "bridge_connected": self._binance_ws is not None,
        }

    # ── Helpers ────────────────────────────────────────────────────

    @staticmethod
    def _normalise(symbol: str) -> str:
        """'BTC/USDT' or 'BTCUSDT' → 'btcusdt'"""
        return symbol.replace("/", "").replace("-", "").lower()

    @staticmethod
    def _to_ui_symbol(norm: str) -> str:
        """'btcusdt' → 'BTC/USDT'"""
        s = norm.upper()
        for quote in ("USDT", "BTC", "ETH", "BNB", "BUSD"):
            if s.endswith(quote):
                return f"{s[: -len(quote)]}/{quote}"
        return s
