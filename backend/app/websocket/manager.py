"""
WebSocket Connection Manager
Handles real-time communication between frontend and backend
"""

import json
import asyncio
from typing import Dict, List, Set, Any, Optional
from fastapi import WebSocket, WebSocketDisconnect
from datetime import datetime
import uuid

from app.core.logging import get_logger
from app.services.market_data import MarketDataService

logger = get_logger(__name__)


class WebSocketManager:
    """
    Manages WebSocket connections for real-time trading data
    """

    def __init__(self):
        # Active WebSocket connections
        self.active_connections: List[WebSocket] = []

        # Connection metadata
        self.connection_info: Dict[WebSocket, Dict[str, Any]] = {}

        # Subscriptions per connection
        self.subscriptions: Dict[WebSocket, Set[str]] = {}

        # Symbol subscribers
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

    async def connect(self, websocket: WebSocket):
        """Accept new WebSocket connection"""
        await websocket.accept()

        connection_id = str(uuid.uuid4())
        self.active_connections.append(websocket)
        self.connection_info[websocket] = {
            "id": connection_id,
            "connected_at": datetime.now(),
            "last_ping": datetime.now(),
            "ip": websocket.client.host if websocket.client else "unknown",
        }
        self.subscriptions[websocket] = set()

        logger.info(f"🔌 New WebSocket connection: {connection_id}")

        # Send welcome message
        await self.send_personal_message(
            websocket,
            {
                "type": "connection_established",
                "connection_id": connection_id,
                "timestamp": datetime.now().isoformat(),
                "message": "Welcome to Crypto Trading Web Platform!",
            },
        )

    def disconnect(self, websocket: WebSocket):
        """Handle WebSocket disconnection"""
        if websocket in self.active_connections:
            connection_info = self.connection_info.get(websocket, {})
            connection_id = connection_info.get("id", "unknown")

            # Remove from all subscriptions
            if websocket in self.subscriptions:
                for symbol in self.subscriptions[websocket]:
                    if symbol in self.symbol_subscribers:
                        self.symbol_subscribers[symbol].discard(websocket)
                        if not self.symbol_subscribers[symbol]:
                            del self.symbol_subscribers[symbol]

            # Clean up
            self.active_connections.remove(websocket)
            self.connection_info.pop(websocket, None)
            self.subscriptions.pop(websocket, None)

            logger.info(f"🔌 WebSocket disconnected: {connection_id}")

    async def disconnect_all(self):
        """Disconnect all WebSocket connections"""
        logger.info("🔌 Disconnecting all WebSocket connections...")

        for websocket in self.active_connections.copy():
            try:
                await websocket.close()
                self.disconnect(websocket)
            except Exception as e:
                logger.error(f"Error disconnecting WebSocket: {str(e)}")

    async def send_personal_message(
        self, websocket: WebSocket, message: Dict[str, Any]
    ):
        """Send message to specific WebSocket connection"""
        try:
            await websocket.send_text(json.dumps(message))
        except Exception as e:
            logger.error(f"Error sending message to WebSocket: {str(e)}")
            self.disconnect(websocket)

    async def broadcast_message(self, message: Dict[str, Any]):
        """Broadcast message to all connected clients"""
        if not self.active_connections:
            return

        disconnected = []
        for websocket in self.active_connections:
            try:
                await websocket.send_text(json.dumps(message))
            except Exception as e:
                logger.error(f"Error broadcasting to WebSocket: {str(e)}")
                disconnected.append(websocket)

        # Clean up disconnected sockets
        for websocket in disconnected:
            self.disconnect(websocket)

    async def send_to_symbol_subscribers(self, symbol: str, message: Dict[str, Any]):
        """Send message to all subscribers of a specific symbol"""
        if symbol not in self.symbol_subscribers:
            return

        disconnected = []
        for websocket in self.symbol_subscribers[symbol]:
            try:
                await websocket.send_text(json.dumps(message))
            except Exception as e:
                logger.error(f"Error sending to symbol subscriber: {str(e)}")
                disconnected.append(websocket)

        # Clean up disconnected sockets
        for websocket in disconnected:
            self.disconnect(websocket)

    async def handle_message(self, websocket: WebSocket, message: str):
        """Handle incoming WebSocket message"""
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
                websocket, {"type": "error", "message": "Invalid JSON message"}
            )
        except Exception as e:
            logger.error(f"Error handling WebSocket message: {str(e)}")
            await self.send_personal_message(
                websocket, {"type": "error", "message": str(e)}
            )

    async def subscribe_to_symbol(
        self, websocket: WebSocket, symbol: str, timeframe: str = "1m"
    ):
        """Subscribe WebSocket to symbol updates"""
        # Add to connection subscriptions
        if websocket not in self.subscriptions:
            self.subscriptions[websocket] = set()
        self.subscriptions[websocket].add(symbol)

        # Add to symbol subscribers
        if symbol not in self.symbol_subscribers:
            self.symbol_subscribers[symbol] = set()
        self.symbol_subscribers[symbol].add(websocket)

        logger.info(f"📡 WebSocket subscribed to {symbol}")

        # Send confirmation
        await self.send_personal_message(
            websocket,
            {
                "type": "subscription_confirmed",
                "symbol": symbol,
                "timeframe": timeframe,
                "timestamp": datetime.now().isoformat(),
            },
        )

    async def unsubscribe_from_symbol(self, websocket: WebSocket, symbol: str):
        """Unsubscribe WebSocket from symbol updates"""
        # Remove from connection subscriptions
        if websocket in self.subscriptions:
            self.subscriptions[websocket].discard(symbol)

        # Remove from symbol subscribers
        if symbol in self.symbol_subscribers:
            self.symbol_subscribers[symbol].discard(websocket)
            if not self.symbol_subscribers[symbol]:
                del self.symbol_subscribers[symbol]

        logger.info(f"📡 WebSocket unsubscribed from {symbol}")

        # Send confirmation
        await self.send_personal_message(
            websocket,
            {
                "type": "unsubscription_confirmed",
                "symbol": symbol,
                "timestamp": datetime.now().isoformat(),
            },
        )

    # Message Handlers

    async def _handle_subscribe(self, websocket: WebSocket, data: Dict[str, Any]):
        """Handle subscribe message"""
        symbol = data.get("symbol")
        timeframe = data.get("timeframe", "1m")

        if not symbol:
            await self.send_personal_message(
                websocket,
                {"type": "error", "message": "Symbol is required for subscription"},
            )
            return

        await self.subscribe_to_symbol(websocket, symbol, timeframe)

    async def _handle_unsubscribe(self, websocket: WebSocket, data: Dict[str, Any]):
        """Handle unsubscribe message"""
        symbol = data.get("symbol")

        if not symbol:
            await self.send_personal_message(
                websocket,
                {"type": "error", "message": "Symbol is required for unsubscription"},
            )
            return

        await self.unsubscribe_from_symbol(websocket, symbol)

    async def _handle_amd_analysis(self, websocket: WebSocket, data: Dict[str, Any]):
        """Handle AMD analysis request"""
        symbol = data.get("symbol", "BTC/USDT")
        timeframe = data.get("timeframe", "1h")

        # TODO: Integrate with AMD detector
        # For now, send mock response
        await self.send_personal_message(
            websocket,
            {
                "type": "amd_analysis_result",
                "symbol": symbol,
                "timeframe": timeframe,
                "timestamp": datetime.now().isoformat(),
                "result": {
                    "phase": "accumulation",
                    "confidence": 0.75,
                    "order_blocks": [],
                    "fair_value_gaps": [],
                    "signal": None,
                },
            },
        )

    async def _handle_backtest_request(
        self, websocket: WebSocket, data: Dict[str, Any]
    ):
        """Handle backtest request"""
        symbol = data.get("symbol", "BTC/USDT")
        start_date = data.get("start_date")
        end_date = data.get("end_date")

        # TODO: Integrate with backtest engine
        await self.send_personal_message(
            websocket,
            {
                "type": "backtest_started",
                "symbol": symbol,
                "start_date": start_date,
                "end_date": end_date,
                "timestamp": datetime.now().isoformat(),
                "message": "Backtest started, results will be sent when complete",
            },
        )

    async def _handle_get_tickers(self, websocket: WebSocket, data: Dict[str, Any]):
        """Handle get tickers request"""
        # TODO: Get real ticker data
        mock_tickers = {
            "BTC/USDT": {
                "price": 45000.00,
                "change_24h_percent": 2.5,
                "volume_24h": 1234567890,
            },
            "ETH/USDT": {
                "price": 3000.00,
                "change_24h_percent": -1.2,
                "volume_24h": 987654321,
            },
        }

        await self.send_personal_message(
            websocket,
            {
                "type": "tickers",
                "data": mock_tickers,
                "timestamp": datetime.now().isoformat(),
            },
        )

    async def _handle_get_orderbook(self, websocket: WebSocket, data: Dict[str, Any]):
        """Handle get orderbook request"""
        symbol = data.get("symbol", "BTC/USDT")

        # TODO: Get real orderbook data
        mock_orderbook = {
            "symbol": symbol,
            "bids": [[45000, 0.5], [44999, 1.0], [44998, 0.3]],
            "asks": [[45001, 0.4], [45002, 0.8], [45003, 0.6]],
        }

        await self.send_personal_message(
            websocket,
            {
                "type": "orderbook",
                "data": mock_orderbook,
                "timestamp": datetime.now().isoformat(),
            },
        )

    async def _handle_ping(self, websocket: WebSocket, data: Dict[str, Any]):
        """Handle ping message"""
        if websocket in self.connection_info:
            self.connection_info[websocket]["last_ping"] = datetime.now()

        await self.send_personal_message(
            websocket, {"type": "pong", "timestamp": datetime.now().isoformat()}
        )

    def get_connection_stats(self) -> Dict[str, Any]:
        """Get WebSocket connection statistics"""
        return {
            "total_connections": len(self.active_connections),
            "total_subscriptions": sum(
                len(subs) for subs in self.subscriptions.values()
            ),
            "symbols_with_subscribers": len(self.symbol_subscribers),
            "active_symbols": list(self.symbol_subscribers.keys()),
        }
