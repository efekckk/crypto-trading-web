"""
Crypto Trading Web Platform - Main FastAPI Application
Professional cryptocurrency trading interface with quantitative algorithms
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse
from fastapi.security import APIKeyHeader
import uvicorn
import asyncio
import json
import logging
import os
import secrets
from datetime import datetime
from typing import List, Dict, Any

from app.core.config import settings
from app.core.logging import setup_logging
from app.api.routes import router
from app.websocket.manager import WebSocketManager
from app.services.market_data import MarketDataService
from app.services.binance_ws import binance_ws, BinanceWebSocketService
from app.trading.amd_detector import AMDDetector, set_binance_ws as amd_set_binance_ws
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

# ── API Key Authentication ────────────────────────────────────────────────────
_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

# Load from settings — if not set, generate one on startup
_API_KEY = ""   # filled in startup_event

async def verify_api_key(
    request: Request,
    api_key: str = Depends(_API_KEY_HEADER),
):
    """
    Protect all /api/ routes with an API key.
    Exempt: /health, /docs, /redoc, /openapi.json, /  (HTML page)
    Also exempt requests coming from localhost (frontend container / dev).
    """
    path = request.url.path

    # Always allow health + docs + root HTML
    exempt_prefixes = ("/health", "/docs", "/redoc", "/openapi.json", "/", "/ws")
    if any(path.startswith(p) for p in exempt_prefixes):
        return

    # Allow requests from localhost / docker internal network without key
    client_host = request.client.host if request.client else ""
    local_hosts  = ("127.0.0.1", "::1", "localhost")
    # Docker bridge IPs start with 172.
    if client_host in local_hosts or client_host.startswith("172."):
        return

    # External requests MUST provide the correct key
    if not _API_KEY:
        return   # key not configured → open (warn in startup)

    if api_key != _API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Set X-API-Key header.",
        )

# Middleware Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Cloudflare tunnel origin varies; restrict per-key instead
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*", "X-API-Key"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)

# Attach API key guard as a dependency on every route
app.dependency_overrides  # (no-op placeholder)

@app.middleware("http")
async def api_key_middleware(request: Request, call_next):
    """Run API key check before every request."""
    try:
        api_key = request.headers.get("X-API-Key", "")
        path    = request.url.path
        exempt  = ("/health", "/docs", "/redoc", "/openapi.json", "/ws")
        if not any(path == p or path.startswith(p + "/") or path.startswith(p + "?") for p in exempt):
            if path not in ("/", ""):
                client_host = request.client.host if request.client else ""
                # Cloudflare sends real client IP in CF-Connecting-IP header
                # If that header exists, this is an external request via CF tunnel
                cf_ip = request.headers.get("CF-Connecting-IP", "")
                if cf_ip:
                    # External request via Cloudflare — always require key
                    is_local = False
                else:
                    # Direct request: loopback or Docker bridge = local
                    is_local = client_host in ("127.0.0.1", "::1", "localhost") \
                               or client_host.startswith("172.")  # Docker bridge
                if not is_local and _API_KEY:
                    if api_key != _API_KEY:
                        from fastapi.responses import JSONResponse
                        return JSONResponse(
                            status_code=401,
                            content={"detail": "Invalid or missing API key. Set X-API-Key header."},
                        )
    except Exception:
        pass
    return await call_next(request)

# Global instances
websocket_manager = WebSocketManager()
market_service = MarketDataService()
amd_detector = AMDDetector()
exchange_manager = ExchangeManager()


@app.on_event("startup")
async def startup_event():
    """Application startup tasks"""
    global _API_KEY
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")

    # API Key setup
    global _API_KEY
    if settings.APP_API_KEY:
        _API_KEY = settings.APP_API_KEY
        logger.info("✅ API Key auth active (key loaded from .env)")
    else:
        _API_KEY = secrets.token_urlsafe(32)
        logger.warning("=" * 60)
        logger.warning("APP_API_KEY not set — auto-generated for this session:")
        logger.warning(f"  API KEY: {_API_KEY}")
        logger.warning("Add APP_API_KEY=<above> to backend/.env to make permanent.")
        logger.warning("=" * 60)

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

        # Initialize AMD detector with real Binance data source
        amd_detector.initialize()
        amd_set_binance_ws(binance_ws)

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


@app.get("/api/v1/signals/performance")
async def get_signal_performance(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    limit: int = 300,
):
    """
    Backtest AMD order-block signals on real Binance kline data.
    Returns per-signal outcome (TP1/TP2/SL hit) and an equity curve.
    """
    try:
        klines = await binance_ws.fetch_historical_klines(symbol, interval, limit)
        if not klines or len(klines) < 50:
            return {"status": "error", "message": "Insufficient kline data"}

        import pandas as pd
        import numpy as np

        df = pd.DataFrame(klines)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

        signals = []
        window = 30   # candles to look for OB pattern

        for i in range(window, len(df) - 5):
            seg = df.iloc[i - window: i + 1]
            closes = seg["close"].values
            highs  = seg["high"].values
            lows   = seg["low"].values
            vols   = seg["volume"].values

            # ATR
            trs = [highs[j] - lows[j] if j == 0
                   else max(highs[j] - lows[j], abs(highs[j] - closes[j-1]), abs(lows[j] - closes[j-1]))
                   for j in range(len(closes))]
            atr = float(np.mean(trs[-14:]))

            last = seg.iloc[-1]
            body  = abs(float(last["close"]) - float(last["open"]))
            rng   = float(last["high"]) - float(last["low"])
            if rng == 0:
                continue
            body_ratio = body / rng

            sig_type = None
            if (float(last["close"]) > float(last["open"])   # bullish OB
                    and body_ratio > 0.65
                    and all(float(df.iloc[i + k]["close"]) > float(last["low"]) for k in range(1, min(4, len(df)-i-1)))):
                sig_type = "long"
            elif (float(last["close"]) < float(last["open"]) # bearish OB
                    and body_ratio > 0.65
                    and all(float(df.iloc[i + k]["close"]) < float(last["high"]) for k in range(1, min(4, len(df)-i-1)))):
                sig_type = "short"

            if sig_type is None:
                continue

            entry = (float(last["high"]) + float(last["low"])) / 2
            if sig_type == "long":
                sl   = float(last["low"])  - atr * 0.5
                tp1  = entry + abs(entry - sl) * 1.5
                tp2  = entry + abs(entry - sl) * 3.0
            else:
                sl   = float(last["high"]) + atr * 0.5
                tp1  = entry - abs(sl - entry) * 1.5
                tp2  = entry - abs(sl - entry) * 3.0

            sl_pct  = abs(entry - sl)   / entry * 100
            tp1_pct = abs(tp1  - entry) / entry * 100
            tp2_pct = abs(tp2  - entry) / entry * 100

            # Outcome: scan next candles to see what was hit first
            outcome     = "open"
            exit_price  = None
            exit_candle = None
            pnl_pct     = 0.0
            max_candles = min(50, len(df) - i - 1)

            for j in range(1, max_candles + 1):
                future = df.iloc[i + j]
                fh, fl = float(future["high"]), float(future["low"])

                if sig_type == "long":
                    if fl <= sl:
                        outcome = "sl"; exit_price = sl; exit_candle = j
                        pnl_pct = -sl_pct; break
                    if fh >= tp2:
                        outcome = "tp2"; exit_price = tp2; exit_candle = j
                        pnl_pct = tp2_pct; break
                    if fh >= tp1:
                        outcome = "tp1"; exit_price = tp1; exit_candle = j
                        pnl_pct = tp1_pct; break
                else:
                    if fh >= sl:
                        outcome = "sl"; exit_price = sl; exit_candle = j
                        pnl_pct = -sl_pct; break
                    if fl <= tp2:
                        outcome = "tp2"; exit_price = tp2; exit_candle = j
                        pnl_pct = tp2_pct; break
                    if fl <= tp1:
                        outcome = "tp1"; exit_price = tp1; exit_candle = j
                        pnl_pct = tp1_pct; break

            if outcome == "open":
                # Mark-to-market on last candle
                last_close = float(df.iloc[min(i + max_candles, len(df)-1)]["close"])
                pnl_pct = ((last_close - entry) / entry * 100) if sig_type == "long" \
                          else ((entry - last_close) / entry * 100)

            signals.append({
                "id":           len(signals) + 1,
                "timestamp":    last["timestamp"].isoformat(),
                "type":         sig_type,
                "entry":        round(entry, 4),
                "sl":           round(sl, 4),
                "tp1":          round(tp1, 4),
                "tp2":          round(tp2, 4),
                "sl_pct":       round(sl_pct, 3),
                "tp1_pct":      round(tp1_pct, 3),
                "tp2_pct":      round(tp2_pct, 3),
                "outcome":      outcome,
                "exit_price":   round(exit_price, 4) if exit_price else None,
                "exit_candle":  exit_candle,
                "pnl_pct":      round(pnl_pct, 3),
                "rr":           round(tp1_pct / sl_pct, 2) if sl_pct > 0 else 0,
            })

        # Keep only most recent 60 signals (no duplicates within 3 candles)
        filtered = []
        last_i = -5
        for idx, s in enumerate(signals):
            if idx - last_i >= 3:
                filtered.append(s)
                last_i = idx
        signals = filtered[-60:]

        # Equity curve (cumulative PnL %, starting at 100)
        equity = 100.0
        curve  = []
        wins   = [s for s in signals if s["outcome"] in ("tp1", "tp2")]
        losses = [s for s in signals if s["outcome"] == "sl"]

        for s in signals:
            equity += equity * s["pnl_pct"] / 100
            curve.append({
                "timestamp": s["timestamp"],
                "equity":    round(equity, 2),
                "pnl_pct":   s["pnl_pct"],
                "outcome":   s["outcome"],
            })

        total    = len(signals)
        win_rate = round(len(wins) / total * 100, 1) if total > 0 else 0
        total_pnl = round(equity - 100, 2)
        avg_win  = round(float(np.mean([s["pnl_pct"] for s in wins])), 3)   if wins   else 0
        avg_loss = round(float(np.mean([s["pnl_pct"] for s in losses])), 3) if losses else 0

        return {
            "status": "success",
            "data": {
                "symbol":    symbol,
                "interval":  interval,
                "signals":   signals,
                "equity_curve": curve,
                "stats": {
                    "total":      total,
                    "wins":       len(wins),
                    "losses":     len(losses),
                    "open":       len([s for s in signals if s["outcome"] == "open"]),
                    "win_rate":   win_rate,
                    "total_pnl":  total_pnl,
                    "avg_win":    avg_win,
                    "avg_loss":   avg_loss,
                    "profit_factor": round(abs(avg_win * len(wins)) / abs(avg_loss * len(losses)), 2)
                        if losses and avg_loss != 0 else 0,
                },
            },
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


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
