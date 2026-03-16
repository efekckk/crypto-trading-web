"""
Crypto Trading Web Platform - Main FastAPI Application
Professional cryptocurrency trading interface with quantitative algorithms
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse
import uvicorn
import asyncio
import json
import logging
from datetime import datetime
from typing import List, Dict, Any

from app.core.config import settings
from app.core.logging import setup_logging
from app.api.routes import router
from app.websocket.manager import WebSocketManager
from app.services.market_data import MarketDataService
from app.services.binance_ws import binance_ws, BinanceWebSocketService
from app.trading.amd_detector import AMDDetector
from app.services.exchange_manager import ExchangeManager

# Logging setup
setup_logging()
logger = logging.getLogger(__name__)

# FastAPI app instance
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
    **Professional Crypto Trading Platform**
    
    Advanced quantitative trading interface with real-time Binance WebSocket 
    data streaming, market microstructure analysis, and ML-based predictions.
    
    ## Features
    
    * **Real-time Price Streaming** - Binance WebSocket (no API key required)
    * **Quantitative Algorithms** - OFI, statistical arbitrage, signal processing
    * **ML Predictions** - Transformer-based price forecasting
    * **Sentiment Analysis** - Multi-source market sentiment tracking
    * **AMD Algorithm** - Smart Money Concepts detection
    * **Professional Backtesting** - Comprehensive performance metrics
    """,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Middleware Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)

# Global instances
websocket_manager = WebSocketManager()
market_service = MarketDataService()
amd_detector = AMDDetector()
exchange_manager = ExchangeManager()


@app.on_event("startup")
async def startup_event():
    """Application startup tasks"""
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")

    try:
        # Start Binance WebSocket real-time price streaming (no API key needed)
        await binance_ws.start()
        logger.info("Binance WebSocket price streaming started")

        # Initialize exchange connections (optional, needs API keys)
        try:
            await exchange_manager.initialize()
        except Exception as e:
            logger.warning(f"Exchange manager init skipped (no API keys): {e}")

        # Start market data polling service (fallback)
        try:
            await market_service.start_streaming()
        except Exception as e:
            logger.warning(f"Market data polling skipped: {e}")

        # Initialize AMD detector
        amd_detector.initialize()

        logger.info("All services started successfully")

    except Exception as e:
        logger.error(f"Startup error: {str(e)}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown cleanup"""
    logger.info("Shutting down application...")

    try:
        await binance_ws.stop()
        await market_service.stop_streaming()
        await exchange_manager.close_connections()
        await websocket_manager.disconnect_all()

        logger.info("Clean shutdown completed")

    except Exception as e:
        logger.error(f"Shutdown error: {str(e)}")


# Include API routes
app.include_router(router, prefix="/api/v1")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Welcome page"""
    return (
        """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Professional Crypto Trading Platform</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; background: #1a1a1a; color: #ffffff; }
            .container { max-width: 800px; margin: 0 auto; text-align: center; }
            .header { font-size: 2.5em; margin-bottom: 20px; color: #4CAF50; }
            .subtitle { font-size: 1.2em; margin-bottom: 30px; color: #cccccc; }
            .feature { background: #2a2a2a; padding: 20px; margin: 10px; border-radius: 8px; }
            .links { margin-top: 30px; }
            .link { display: inline-block; margin: 10px; padding: 10px 20px; 
                   background: #4CAF50; color: white; text-decoration: none; border-radius: 5px; }
            .link:hover { background: #45a049; }
            .status { margin-top: 20px; }
            .online { color: #4CAF50; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1 class="header">Professional Crypto Trading Platform</h1>
            <p class="subtitle">Advanced quantitative trading with real-time Binance WebSocket streaming</p>
            
            <div class="feature">
                <h3>Real-time Price Streaming</h3>
                <p>Live prices from Binance WebSocket - no API key required</p>
            </div>
            
            <div class="feature">
                <h3>Quantitative Algorithms</h3>
                <p>Market microstructure, statistical arbitrage, ML predictions</p>
            </div>
            
            <div class="feature">
                <h3>Sentiment Analysis</h3>
                <p>Multi-source market sentiment tracking and Fear/Greed Index</p>
            </div>
            
            <div class="links">
                <a href="/docs" class="link">API Documentation</a>
                <a href="/redoc" class="link">ReDoc</a>
                <a href="/api/v1/prices/live" class="link">Live Prices</a>
                <a href="http://localhost:3000" class="link">Web Interface</a>
            </div>
            
            <div class="status">
                <p>Server Status: <span class="online">Online</span></p>
                <p>Version: """
        + settings.APP_VERSION
        + """</p>
                <p>Time: """
        + datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
        + """</p>
            </div>
        </div>
    </body>
    </html>
    """
    )


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Main WebSocket endpoint for real-time data"""
    await websocket_manager.connect(websocket)

    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)

            # Handle different message types
            if message.get("type") == "subscribe":
                symbol = message.get("symbol", "BTC/USDT")
                timeframe = message.get("timeframe", "1m")

                await websocket_manager.subscribe_to_symbol(
                    websocket, symbol, timeframe
                )

            elif message.get("type") == "unsubscribe":
                symbol = message.get("symbol")
                await websocket_manager.unsubscribe_from_symbol(websocket, symbol)

            elif message.get("type") == "amd_analysis":
                symbol = message.get("symbol", "BTC/USDT")
                timeframe = message.get("timeframe", "1h")

                # Run AMD analysis
                analysis_result = await amd_detector.analyze_symbol(symbol, timeframe)
                await websocket_manager.send_personal_message(
                    websocket,
                    {"type": "amd_result", "symbol": symbol, "result": analysis_result},
                )

    except WebSocketDisconnect:
        websocket_manager.disconnect(websocket)
        logger.info("Client disconnected from WebSocket")
    except Exception as e:
        logger.error(f"WebSocket error: {str(e)}")
        await websocket_manager.send_personal_message(
            websocket, {"type": "error", "message": str(e)}
        )


# ─── Real-time Price Endpoints (Binance WebSocket) ────────────────


@app.get("/api/v1/prices/live")
async def get_live_prices():
    """Get all live prices from Binance WebSocket stream"""
    tickers = binance_ws.get_all_tickers()

    prices = {}
    for symbol, ticker in tickers.items():
        readable = binance_ws.format_symbol(symbol)
        prices[readable] = {
            "price": ticker.price,
            "bid": ticker.bid_price,
            "ask": ticker.ask_price,
            "change_24h": ticker.change_24h,
            "change_24h_pct": ticker.change_24h_percent,
            "volume_24h": ticker.volume_24h,
            "high_24h": ticker.high_24h,
            "low_24h": ticker.low_24h,
            "trades_count": ticker.trades_count,
            "timestamp": ticker.timestamp.isoformat(),
        }

    return {
        "status": "success",
        "source": "binance_websocket",
        "count": len(prices),
        "data": prices,
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/v1/prices/live/{symbol}")
async def get_live_price(symbol: str):
    """Get live price for a specific symbol (e.g., BTC/USDT or btcusdt)"""
    ticker = binance_ws.get_ticker(symbol)

    if not ticker:
        return {
            "status": "error",
            "message": f"No data for {symbol}. Available: {list(binance_ws.tickers.keys())}",
        }

    readable = binance_ws.format_symbol(ticker.symbol)
    return {
        "status": "success",
        "source": "binance_websocket",
        "data": {
            "symbol": readable,
            "price": ticker.price,
            "bid": ticker.bid_price,
            "ask": ticker.ask_price,
            "spread": round(ticker.ask_price - ticker.bid_price, 8),
            "change_24h": ticker.change_24h,
            "change_24h_pct": ticker.change_24h_percent,
            "volume_24h": ticker.volume_24h,
            "quote_volume_24h": ticker.quote_volume_24h,
            "high_24h": ticker.high_24h,
            "low_24h": ticker.low_24h,
            "open_24h": ticker.open_24h,
            "trades_count": ticker.trades_count,
            "timestamp": ticker.timestamp.isoformat(),
        },
    }


@app.get("/api/v1/prices/klines/{symbol}")
async def get_klines(symbol: str, interval: str = "1h", limit: int = 500):
    """Get historical kline/candlestick data from Binance (no API key required)"""
    klines = await binance_ws.fetch_historical_klines(symbol, interval, limit)

    if not klines:
        return {"status": "error", "message": f"Failed to fetch klines for {symbol}"}

    return {
        "status": "success",
        "source": "binance_rest",
        "symbol": symbol,
        "interval": interval,
        "count": len(klines),
        "data": klines,
    }


@app.get("/api/v1/prices/orderbook/{symbol}")
async def get_live_orderbook(symbol: str, limit: int = 20):
    """Get order book snapshot from Binance (no API key required)"""
    orderbook = await binance_ws.fetch_orderbook_snapshot(symbol, limit)

    if not orderbook:
        return {"status": "error", "message": f"Failed to fetch orderbook for {symbol}"}

    return {
        "status": "success",
        "source": "binance_rest",
        "data": {
            "symbol": binance_ws.format_symbol(orderbook.symbol),
            "bids": orderbook.bids[:limit],
            "asks": orderbook.asks[:limit],
            "spread": round(orderbook.asks[0][0] - orderbook.bids[0][0], 8)
            if orderbook.bids and orderbook.asks
            else 0,
            "last_update_id": orderbook.last_update_id,
            "timestamp": orderbook.timestamp.isoformat(),
        },
    }


@app.get("/api/v1/prices/trades/{symbol}")
async def get_recent_trades(symbol: str, limit: int = 50):
    """Get recent trades from Binance WebSocket stream"""
    trades = binance_ws.get_recent_trades(symbol, limit)

    return {
        "status": "success",
        "source": "binance_websocket",
        "count": len(trades),
        "data": [
            {
                "price": t.price,
                "quantity": t.quantity,
                "side": "sell" if t.is_buyer_maker else "buy",
                "trade_id": t.trade_id,
                "timestamp": t.timestamp.isoformat(),
            }
            for t in trades
        ],
    }


@app.get("/api/v1/prices/stream-status")
async def get_stream_status():
    """Get Binance WebSocket stream status and statistics"""
    return {
        "status": "success",
        "data": binance_ws.get_stats(),
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        ws_stats = binance_ws.get_stats()

        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "version": settings.APP_VERSION,
            "services": {
                "binance_websocket": {
                    "status": "streaming" if ws_stats["running"] else "stopped",
                    "symbols": ws_stats["subscribed_symbols"],
                    "cached_tickers": ws_stats["cached_tickers"],
                    "messages_received": ws_stats["messages_received"],
                },
                "amd_detector": "active",
                "client_websockets": f"{len(websocket_manager.active_connections)} connections",
            },
        }

    except Exception as e:
        return {
            "status": "unhealthy",
            "timestamp": datetime.now().isoformat(),
            "error": str(e),
        }


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
        access_log=True,
    )
