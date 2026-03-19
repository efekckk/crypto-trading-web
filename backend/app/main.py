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
from datetime import datetime, timedelta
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

        # Wire Binance → WebSocketManager bridge
        # Every bookTicker / ticker / kline update will now be forwarded
        # to subscribed frontend clients automatically.
        websocket_manager.register_binance_bridge(binance_ws, amd_detector)
        logger.info("Binance ↔ WebSocketManager bridge registered")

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

        # Auto-tuner: initial run 60s after startup, then daily at 04:00 UTC
        async def _auto_tune_loop():
            import asyncio as _asyncio
            from app.trading.auto_tuner import tune_all_coins

            # Initial tune after startup warmup
            await _asyncio.sleep(60)
            try:
                logger.info("Auto-tuner: initial run starting...")
                results = await tune_all_coins(binance_ws)
                tuned = [k for k, v in results.items() if "error" not in v]
                logger.info(f"Auto-tuner: initial run complete — {len(tuned)}/{len(results)} coins")
            except Exception as e:
                logger.error(f"Auto-tuner initial error: {e}")

            # Daily schedule at 04:00 UTC
            while True:
                now = datetime.utcnow()
                # Calculate seconds until next 04:00 UTC
                next_run = now.replace(hour=4, minute=0, second=0, microsecond=0)
                if now.hour >= 4:
                    next_run += timedelta(days=1)
                wait_sec = (next_run - now).total_seconds()
                logger.info(f"Auto-tuner: next run at {next_run.isoformat()} UTC ({wait_sec/3600:.1f}h)")
                await _asyncio.sleep(wait_sec)

                try:
                    logger.info("Auto-tuner: daily tune starting...")
                    results = await tune_all_coins(binance_ws)
                    tuned = [k for k, v in results.items() if "error" not in v]
                    logger.info(f"Auto-tuner: daily tune complete — {len(tuned)}/{len(results)} coins")
                except Exception as e:
                    logger.error(f"Auto-tuner daily error: {e}")

        asyncio.create_task(_auto_tune_loop())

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


def _sig_to_cache(s: dict) -> dict:
    """Convert a DB row dict to a cache-compatible dict for upsert."""
    return {
        "timestamp":        s.get("timestamp"),
        "type":             s.get("type"),
        "entry":            s.get("entry_price") or s.get("entry"),
        "sl":               s.get("stop_loss") or s.get("sl"),
        "tp1":              s.get("tp1"),
        "tp2":              s.get("tp2", 0),
        "sl_pct":           s.get("sl_pct", 0),
        "tp1_pct":          s.get("tp1_pct", 0),
        "tp2_pct":          s.get("tp2_pct", 0),
        "outcome":          s.get("outcome", "open"),
        "exit_price":       s.get("exit_price"),
        "exit_candle":      s.get("exit_candle"),
        "pnl_pct":          s.get("pnl_pct", 0),
        "rr":               s.get("rr", 1.5),
        "confluence_score": s.get("confluence_score", 0),
        "sources":          s.get("sources", []),
    }


def _update_open_outcomes(open_sigs: list, klines: list):
    """Check if any open signals have hit TP/SL in fresh klines."""
    import json as _json
    for s in open_sigs:
        entry = float(s.get("entry_price") or s.get("entry", 0))
        sl    = float(s.get("stop_loss") or s.get("sl", 0))
        tp1   = float(s.get("tp1", 0))
        tp2   = float(s.get("tp2", 0))
        sig_type = s.get("type", "long")
        if not entry or not sl:
            continue
        for k in klines:
            fh = float(k.get("high", 0))
            fl = float(k.get("low", 0))
            if sig_type == "long":
                if fl <= sl:
                    s["outcome"] = "sl"; s["pnl_pct"] = -abs(entry - sl) / entry * 100; break
                if tp2 and fh >= tp2:
                    s["outcome"] = "tp2"; s["pnl_pct"] = abs(tp2 - entry) / entry * 100; break
                if tp1 and fh >= tp1:
                    s["outcome"] = "tp1"; s["pnl_pct"] = abs(tp1 - entry) / entry * 100; break
            else:
                if fh >= sl:
                    s["outcome"] = "sl"; s["pnl_pct"] = -abs(sl - entry) / entry * 100; break
                if tp2 and fl <= tp2:
                    s["outcome"] = "tp2"; s["pnl_pct"] = abs(entry - tp2) / entry * 100; break
                if tp1 and fl <= tp1:
                    s["outcome"] = "tp1"; s["pnl_pct"] = abs(entry - tp1) / entry * 100; break


def _build_response(symbol: str, interval: str, cached_signals: list) -> dict:
    """Build the full response from cached signal rows."""
    import json as _json
    import numpy as np
    signals = []
    for idx, s in enumerate(cached_signals):
        ts = s.get("timestamp")
        if hasattr(ts, "isoformat"):
            ts = ts.isoformat()
        sources_raw = s.get("sources", "[]")
        if isinstance(sources_raw, str):
            try: sources_raw = _json.loads(sources_raw)
            except: sources_raw = []
        signals.append({
            "id":               idx + 1,
            "timestamp":        ts,
            "type":             s.get("type"),
            "entry":            float(s.get("entry_price") or s.get("entry", 0)),
            "sl":               float(s.get("stop_loss") or s.get("sl", 0)),
            "tp1":              float(s.get("tp1", 0)),
            "tp2":              float(s.get("tp2", 0)),
            "sl_pct":           float(s.get("sl_pct", 0)),
            "tp1_pct":          float(s.get("tp1_pct", 0)),
            "tp2_pct":          float(s.get("tp2_pct", 0)),
            "outcome":          s.get("outcome", "open"),
            "exit_price":       s.get("exit_price"),
            "exit_candle":      s.get("exit_candle"),
            "pnl_pct":          float(s.get("pnl_pct", 0)),
            "rr":               float(s.get("rr", 1.5)),
            "confluence_score": int(s.get("confluence_score", 0)),
            "sources":          sources_raw,
        })

    # Stats
    wins   = [s for s in signals if s["outcome"] in ("tp1", "tp2")]
    losses = [s for s in signals if s["outcome"] in ("sl", "expired")]
    closed = [s for s in signals if s["outcome"] not in ("open",)]

    equity = 100.0
    curve  = []
    for s in signals:
        equity += equity * s["pnl_pct"] / 100
        curve.append({"timestamp": s["timestamp"], "equity": round(equity, 2),
                       "pnl_pct": s["pnl_pct"], "outcome": s["outcome"]})

    total     = len(signals)
    win_rate  = round(len(wins) / len(closed) * 100, 1) if closed else 0
    total_pnl = round(equity - 100, 2)
    avg_win   = round(float(np.mean([s["pnl_pct"] for s in wins])), 3) if wins else 0
    avg_loss  = round(float(np.mean([s["pnl_pct"] for s in losses])), 3) if losses else 0

    sim_balance = 100.0
    for s in signals:
        if s["outcome"] != "open":
            sim_balance += 100.0 * s["pnl_pct"] / 100
    sim_total_return = round((sim_balance - 100) / 100 * 100, 2)

    peak = 100.0; max_dd = 0.0
    for pt in curve:
        if pt["equity"] > peak: peak = pt["equity"]
        dd = (peak - pt["equity"]) / peak * 100
        if dd > max_dd: max_dd = dd

    closed_pnls = [s["pnl_pct"] for s in closed]
    sharpe = 0
    if len(closed_pnls) >= 2:
        m = float(np.mean(closed_pnls)); sd = float(np.std(closed_pnls))
        sharpe = round(m / sd * np.sqrt(len(closed_pnls)), 2) if sd > 0 else 0

    return {
        "status": "success",
        "data": {
            "symbol": symbol, "interval": interval,
            "signals": signals, "equity_curve": curve,
            "stats": {
                "total": total, "wins": len(wins), "losses": len(losses),
                "open": len([s for s in signals if s["outcome"] == "open"]),
                "win_rate": win_rate, "total_pnl": total_pnl,
                "avg_win": avg_win, "avg_loss": avg_loss,
                "profit_factor": round(abs(avg_win * len(wins)) / abs(avg_loss * len(losses)), 2)
                    if losses and avg_loss != 0 else 0,
                "sim_balance": round(sim_balance, 2),
                "sim_total_pnl": round(sim_balance - 100, 2),
                "sim_total_return": sim_total_return,
                "max_drawdown": round(max_dd, 2),
                "sharpe": sharpe,
            },
        },
    }


@app.get("/api/v1/signals/performance")
async def get_signal_performance(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    limit: int = 720,
    leverage: int = 1,
):
    """
    Backtest AMD order-block signals on real Binance kline data.
    Uses PostgreSQL cache: first request computes all, subsequent requests
    only compute NEW candles (incremental).
    """
    try:
        from app.core.db import (
            get_cached_signals, get_last_cached_timestamp,
            upsert_signals, upsert_klines, get_cached_klines,
        )
        from datetime import timedelta

        # ── Step 1: Check DB cache ──────────────────────────────────
        last_cached = get_last_cached_timestamp(symbol, interval)
        cached_signals = get_cached_signals(symbol, interval) if last_cached else []

        # If we have recent cache (< 1 hour old) AND same leverage, return it
        now = datetime.utcnow()
        # Skip cache if leverage != 1 (leveraged backtests always recompute)
        use_cache = leverage == 1
        if use_cache and last_cached and (now - last_cached).total_seconds() < 3600 and len(cached_signals) > 0:
            # Update outcomes of "open" signals with fresh klines (quick)
            open_sigs = [s for s in cached_signals if s["outcome"] == "open"]
            if open_sigs:
                # Fetch only last 60 candles to check outcomes
                fresh_klines = await binance_ws.fetch_historical_klines(symbol, interval, 60)
                if fresh_klines:
                    _update_open_outcomes(open_sigs, fresh_klines)
                    upsert_signals(symbol, interval, [_sig_to_cache(s) for s in open_sigs])
                    cached_signals = get_cached_signals(symbol, interval)

            return _build_response(symbol, interval, cached_signals)

        # ── Step 2: Fetch klines and compute (first time or stale cache) ──
        klines = await binance_ws.fetch_historical_klines(symbol, interval, limit)
        if not klines or len(klines) < 50:
            if cached_signals:
                return _build_response(symbol, interval, cached_signals)
            return {"status": "error", "message": "Insufficient kline data"}

        import pandas as pd
        import numpy as np

        # Persist klines to DB for future use (auto-tuner, historical queries)
        try:
            upsert_klines(symbol, interval, klines)
        except Exception as kl_err:
            logger.warning(f"Kline cache write failed: {kl_err}")

        # Load coin-specific tuned parameters (falls back to defaults)
        from app.trading.auto_tuner import load_params_from_db
        coin_params_raw = load_params_from_db(symbol, interval)
        coin_params = {
            "min_confluence":   coin_params_raw["min_confluence"] if coin_params_raw else 35,
            "min_volume_ratio": coin_params_raw["min_volume_ratio"] if coin_params_raw else 1.3,
            "sl_atr_mult":      coin_params_raw["sl_atr_mult"] if coin_params_raw else 1.3,
            "require_session":  coin_params_raw["require_session"] if coin_params_raw else False,
            "short_min_conf":   coin_params_raw["short_min_conf"] if coin_params_raw else 35,
            "long_min_conf":    coin_params_raw["long_min_conf"] if coin_params_raw else 35,
            "leverage":         min(max(leverage, 1), 3),  # 1x-3x from query param
        }

        df = pd.DataFrame(klines)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

        # ── HTF (Daily) bias — FIX #3 ────────────────────────────
        # Fetch daily klines for HTF trend direction
        htf_bias = None  # 'long' | 'short' | None
        try:
            daily_klines = await binance_ws.fetch_historical_klines(symbol, "1d", 50)
            if daily_klines and len(daily_klines) >= 20:
                d_closes = np.array([float(k["close"]) for k in daily_klines])
                # EMA20 vs EMA50 on daily
                def _ema(arr, p):
                    a = 2.0 / (p + 1); r = np.empty_like(arr); r[0] = arr[0]
                    for ii in range(1, len(arr)): r[ii] = a * arr[ii] + (1 - a) * r[ii - 1]
                    return r
                d_ema20 = _ema(d_closes, 20)
                d_ema50 = _ema(d_closes, min(50, len(d_closes)))
                htf_bias = "long" if d_ema20[-1] > d_ema50[-1] else "short"
        except Exception:
            pass

        signals = []
        window = 40
        last_manip_idx = -999  # track manipulation sweep candle index — FIX #2

        for i in range(window, len(df) - 5):
            seg    = df.iloc[i - window: i + 1]
            closes = seg["close"].values.astype(float)
            highs  = seg["high"].values.astype(float)
            lows   = seg["low"].values.astype(float)

            # ATR
            trs = [highs[j] - lows[j] if j == 0
                   else max(highs[j]-lows[j], abs(highs[j]-closes[j-1]), abs(lows[j]-closes[j-1]))
                   for j in range(len(closes))]
            atr = float(np.mean(trs[-14:]))
            if atr == 0:
                continue

            last   = seg.iloc[-1]
            prev   = seg.iloc[-2]
            cp     = float(last["close"])

            sources          = []
            confluence_score = 0
            sig_type         = None
            entry            = cp
            is_post_manip    = False  # FIX #2: track if signal comes after manipulation

            # ── AMD Pattern: Accumulation → Manipulation Sweep → Entry ────────
            best_accum = None
            for acc_start in range(0, len(seg) - 8):
                acc_seg   = seg.iloc[acc_start:]
                acc_high  = float(acc_seg["high"].max())
                acc_low   = float(acc_seg["low"].min())
                acc_range = acc_high - acc_low
                if acc_range < atr * 3 and len(acc_seg) >= 8:
                    viols = sum(
                        1 for k in range(len(acc_seg))
                        if float(acc_seg.iloc[k]["high"]) > acc_high + atr * 0.5
                        or float(acc_seg.iloc[k]["low"])  < acc_low  - atr * 0.5
                    )
                    if viols <= len(acc_seg) * 0.15:
                        if best_accum is None or len(acc_seg) > best_accum["count"]:
                            best_accum = {"high": acc_high, "low": acc_low, "count": len(acc_seg)}

            # Manipulation sweep detection
            if best_accum:
                a_high = best_accum["high"]
                a_low  = best_accum["low"]
                prev_l = float(prev["low"])
                prev_h = float(prev["high"])

                if prev_l < a_low - atr * 0.1 and cp > a_low:
                    sig_type = "long"
                    entry    = cp
                    sources.append(f"AMD: Sweep ↓${prev_l:.0f} below accum ${a_low:.0f}")
                    confluence_score += 40
                    last_manip_idx = i
                    is_post_manip = True

                elif prev_h > a_high + atr * 0.1 and cp < a_high:
                    sig_type = "short"
                    entry    = cp
                    sources.append(f"AMD: Sweep ↑${prev_h:.0f} above accum ${a_high:.0f}")
                    confluence_score += 40
                    last_manip_idx = i
                    is_post_manip = True

                if sig_type:
                    sources.append(f"Accum: {best_accum['count']}c range=${a_high-a_low:.0f}")
                    confluence_score += 20

            # ── FIX #2 & #4: OB scoring based on context ──────────
            # Post-manipulation OB: +30 conf (strong)
            # Independent OB (no recent manip): +20 conf (weaker, needs more filters)
            if not sig_type:
                last_body   = abs(float(last["close"]) - float(last["open"]))
                last_range  = float(last["high"]) - float(last["low"])
                body_ratio  = last_body / last_range if last_range > 0 else 0
                near_manip  = (i - last_manip_idx) <= 8  # within 8 candles of sweep

                if (float(last["close"]) > float(last["open"])
                        and body_ratio > 0.55
                        and all(float(df.iloc[i+k]["close"]) > float(last["low"])
                                for k in range(1, min(3, len(df)-i-1)))):
                    sig_type = "long"
                    entry    = (float(last["high"]) + float(last["low"])) / 2
                    if near_manip:
                        sources.append(f"Post-manip OB: Bullish ({body_ratio:.0%})")
                        confluence_score += 35
                        is_post_manip = True
                    else:
                        sources.append(f"OB: Bullish ({body_ratio:.0%})")
                        confluence_score += 25

                elif (float(last["close"]) < float(last["open"])
                        and body_ratio > 0.55
                        and all(float(df.iloc[i+k]["close"]) < float(last["high"])
                                for k in range(1, min(3, len(df)-i-1)))):
                    sig_type = "short"
                    entry    = (float(last["high"]) + float(last["low"])) / 2
                    if near_manip:
                        sources.append(f"Post-manip OB: Bearish ({body_ratio:.0%})")
                        confluence_score += 35
                        is_post_manip = True
                    else:
                        sources.append(f"OB: Bearish ({body_ratio:.0%})")
                        confluence_score += 25

            if sig_type is None:
                continue

            # ── FIX #3: HTF bias filter ───────────────────────────
            # Skip signals against daily trend (major filter)
            if htf_bias and htf_bias != sig_type:
                # Against HTF: reduce conf heavily, only allow AMD sweeps
                if not is_post_manip or confluence_score < 60:
                    continue
                confluence_score -= 15
                sources.append(f"HTF Warning: signal against daily {htf_bias} bias")

            if htf_bias and htf_bias == sig_type:
                confluence_score += 15
                sources.append(f"HTF Aligned: daily {htf_bias} bias confirms")

            # Volume confirmation
            last_vol = float(last["volume"])
            seg_avg_vol = float(seg["volume"].mean())
            vol_ratio = last_vol / seg_avg_vol if seg_avg_vol > 0 else 1.0
            if vol_ratio > coin_params["min_volume_ratio"]:
                sources.append(f"Volume: {vol_ratio:.1f}x avg")
                confluence_score += 15

            # Session
            hour = pd.Timestamp(last["timestamp"]).hour
            in_session = 7 <= hour <= 11 or 13 <= hour <= 17
            if in_session:
                sources.append("Session: London/NY")
                confluence_score += 10

            # ── ADAPTIVE FILTERS ──────────────────────────────────
            effective_min = (coin_params["long_min_conf"] if sig_type == "long"
                             else coin_params["short_min_conf"])
            if confluence_score < max(coin_params["min_confluence"], effective_min):
                continue

            has_session = in_session
            has_volume  = vol_ratio > coin_params["min_volume_ratio"]
            has_amd     = confluence_score >= 60
            if not (has_session or has_volume or has_amd):
                continue

            # ── TP/SL — FIX #1: minimum R:R = 1:2 ────────────────
            sl_mult = coin_params["sl_atr_mult"]
            if sig_type == "long":
                sl  = entry - atr * sl_mult
                tp1 = entry + abs(entry - sl) * 2.0   # R:R 1:2 minimum (was 1.5)
                tp2 = entry + abs(entry - sl) * 3.5   # deeper liquidity target
            else:
                sl  = entry + atr * sl_mult
                tp1 = entry - abs(sl - entry) * 2.0
                tp2 = entry - abs(sl - entry) * 3.5

            # FIX #1: Hard R:R gate — never below 1:2
            risk = abs(entry - sl)
            reward = abs(tp1 - entry)
            rr = reward / risk if risk > 0 else 0
            if rr < 2.0:
                continue

            # Apply leverage to PnL (default 1x = spot equivalent)
            leverage = coin_params.get("leverage", 1)
            sl_pct  = abs(entry - sl)   / entry * 100 * leverage
            tp1_pct = abs(tp1  - entry) / entry * 100 * leverage
            tp2_pct = abs(tp2  - entry) / entry * 100 * leverage

            # Outcome: scan next candles to see what was hit first
            # 168 = 7 days of 1h candles — enough for most trades to resolve
            outcome     = "open"
            exit_price  = None
            exit_candle = None
            pnl_pct     = 0.0
            max_candles = min(168, len(df) - i - 1)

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
                # If 72+ candles passed (3 days on 1h), expire the signal
                candles_elapsed = len(df) - i - 1
                if candles_elapsed >= 72:
                    outcome = "expired"
                    last_close = float(df.iloc[min(i + 72, len(df) - 1)]["close"])
                    pnl_pct = ((last_close - entry) / entry * 100) if sig_type == "long" \
                              else ((entry - last_close) / entry * 100)
                    pnl_pct *= leverage
                else:
                    # Mark-to-market on latest candle
                    last_close = float(df.iloc[min(i + max_candles, len(df)-1)]["close"])
                    pnl_pct = ((last_close - entry) / entry * 100) if sig_type == "long" \
                              else ((entry - last_close) / entry * 100)
                    pnl_pct *= leverage

            signals.append({
                "id":               len(signals) + 1,
                "timestamp":        last["timestamp"].isoformat(),
                "type":             sig_type,
                "entry":            round(entry, 4),
                "sl":               round(sl, 4),
                "tp1":              round(tp1, 4),
                "tp2":              round(tp2, 4),
                "sl_pct":           round(sl_pct, 3),
                "tp1_pct":          round(tp1_pct, 3),
                "tp2_pct":          round(tp2_pct, 3),
                "outcome":          outcome,
                "exit_price":       round(exit_price, 4) if exit_price else None,
                "exit_candle":      exit_candle,
                "pnl_pct":          round(pnl_pct, 3),
                "rr":               round(tp1_pct / sl_pct, 2) if sl_pct > 0 else 0,
                "confluence_score": min(confluence_score, 100),
                "sources":          sources,
                "leverage":         leverage,
            })

        # Remove duplicate signals within 3 candles (but keep all)
        filtered = []
        last_i = -5
        for idx, s in enumerate(signals):
            if idx - last_i >= 3:
                filtered.append(s)
                last_i = idx
        signals = filtered  # no truncation — show all

        # ── Save to DB cache ──────────────────────────────────────
        try:
            cache_rows = []
            for s in signals:
                cache_rows.append({
                    "timestamp": s["timestamp"],
                    "type":      s["type"],
                    "entry":     s["entry"],
                    "sl":        s["sl"],
                    "tp1":       s["tp1"],
                    "tp2":       s["tp2"],
                    "sl_pct":    s.get("sl_pct", 0),
                    "tp1_pct":   s.get("tp1_pct", 0),
                    "tp2_pct":   s.get("tp2_pct", 0),
                    "outcome":   s["outcome"],
                    "exit_price": s.get("exit_price"),
                    "exit_candle": s.get("exit_candle"),
                    "pnl_pct":   s["pnl_pct"],
                    "rr":        s.get("rr", 1.5),
                    "confluence_score": s.get("confluence_score", 0),
                    "sources":   s.get("sources", []),
                })
            upsert_signals(symbol, interval, cache_rows)
            logger.info(f"Cached {len(cache_rows)} signals for {symbol}/{interval}")
        except Exception as cache_err:
            logger.warning(f"Signal cache write failed: {cache_err}")

        # Equity curve (cumulative PnL %, starting at 100)
        equity = 100.0
        curve  = []
        wins   = [s for s in signals if s["outcome"] in ("tp1", "tp2")]
        losses = [s for s in signals if s["outcome"] in ("sl", "expired")]

        for s in signals:
            equity += equity * s["pnl_pct"] / 100
            curve.append({
                "timestamp": s["timestamp"],
                "equity":    round(equity, 2),
                "pnl_pct":   s["pnl_pct"],
                "outcome":   s["outcome"],
            })

        total     = len(signals)
        closed    = [s for s in signals if s["outcome"] != "open"]
        win_rate  = round(len(wins) / len(closed) * 100, 1) if closed else 0
        total_pnl = round(equity - 100, 2)   # compound return on $100

        avg_win  = round(float(np.mean([s["pnl_pct"] for s in wins])), 3)   if wins   else 0
        avg_loss = round(float(np.mean([s["pnl_pct"] for s in losses])), 3) if losses else 0

        # Simulation: $100 per trade, fixed size (not compounding)
        sim_balance = 100.0
        sim_per_trade = 100.0
        for s in signals:
            if s["outcome"] != "open":
                sim_balance += sim_per_trade * s["pnl_pct"] / 100
        sim_total_pnl   = round(sim_balance - 100.0, 2)
        sim_total_return = round((sim_balance - 100.0) / 100.0 * 100, 2)  # as %

        # Max drawdown on equity curve
        peak = 100.0
        max_dd = 0.0
        for pt in curve:
            if pt["equity"] > peak:
                peak = pt["equity"]
            dd = (peak - pt["equity"]) / peak * 100
            if dd > max_dd:
                max_dd = dd

        # Sharpe-like: mean(pnl) / std(pnl) × sqrt(total)
        closed_pnls = [s["pnl_pct"] for s in closed]
        if len(closed_pnls) >= 2:
            pnl_mean = float(np.mean(closed_pnls))
            pnl_std  = float(np.std(closed_pnls))
            sharpe   = round(pnl_mean / pnl_std * np.sqrt(len(closed_pnls)), 2) if pnl_std > 0 else 0
        else:
            sharpe = 0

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
                    "total_pnl":  total_pnl,          # compound $100 return %
                    "avg_win":    avg_win,
                    "avg_loss":   avg_loss,
                    "profit_factor": round(abs(avg_win * len(wins)) / abs(avg_loss * len(losses)), 2)
                        if losses and avg_loss != 0 else 0,
                    # Simulation stats
                    "sim_balance":      round(sim_balance, 2),   # $100 → $X
                    "sim_total_pnl":    sim_total_pnl,           # net $ gain/loss
                    "sim_total_return": sim_total_return,         # net %
                    "max_drawdown":     round(max_dd, 2),
                    "sharpe":           sharpe,
                },
            },
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/api/v1/trade/account")
async def get_account():
    """Get Binance spot account balances"""
    try:
        import hmac, hashlib, time
        import httpx
        key    = settings.BINANCE_API_KEY
        secret = settings.BINANCE_SECRET_KEY
        if not key or not secret:
            return {"status": "error", "message": "Binance API key not configured"}

        ts  = int(time.time() * 1000)
        msg = f"timestamp={ts}&omitZeroBalances=true"
        sig = hmac.new(secret.encode(), msg.encode(), hashlib.sha256).hexdigest()

        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                f"https://api.binance.com/api/v3/account?{msg}&signature={sig}",
                headers={"X-MBX-APIKEY": key},
            )
        d = r.json()
        if "balances" not in d:
            return {"status": "error", "message": d.get("msg", "API error"), "code": d.get("code")}

        balances = [
            {
                "asset":  b["asset"],
                "free":   float(b["free"]),
                "locked": float(b["locked"]),
                "total":  float(b["free"]) + float(b["locked"]),
            }
            for b in d["balances"]
            if float(b["free"]) + float(b["locked"]) > 0
        ]
        return {
            "status": "success",
            "data": {
                "balances":      balances,
                "can_trade":     d.get("canTrade", False),
                "maker_fee":     d.get("commissionRates", {}).get("maker", "0.001"),
                "taker_fee":     d.get("commissionRates", {}).get("taker", "0.001"),
                "update_time":   d.get("updateTime"),
            },
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/api/v1/trade/order")
async def place_order(request: Request):
    """
    Place a spot market order on Binance.
    Body: { symbol, side ('BUY'|'SELL'), usdt_amount, order_type ('MARKET') }
    """
    try:
        import hmac, hashlib, time, math
        import httpx
        body = await request.json()

        key    = settings.BINANCE_API_KEY
        secret = settings.BINANCE_SECRET_KEY
        if not key or not secret:
            return {"status": "error", "message": "Binance API key not configured"}

        symbol      = body.get("symbol", "BTCUSDT").replace("/", "")
        side        = body.get("side", "BUY").upper()           # BUY or SELL
        usdt_amount = float(body.get("usdt_amount", 0))
        order_type  = body.get("order_type", "MARKET")

        if usdt_amount <= 0:
            return {"status": "error", "message": "usdt_amount must be > 0"}

        # Get current price for quantity calculation
        pr = (await httpx.AsyncClient(timeout=5).get(
            f"https://api.binance.com/api/v3/ticker/price?symbol={symbol}"
        )).json()
        price = float(pr.get("price", 0))
        if price == 0:
            return {"status": "error", "message": f"Could not fetch price for {symbol}"}

        # Calculate quantity (round to 5 decimal places)
        qty = round(usdt_amount / price, 5)

        ts  = int(time.time() * 1000)
        params = f"symbol={symbol}&side={side}&type={order_type}&quoteOrderQty={usdt_amount}&timestamp={ts}"
        sig    = hmac.new(secret.encode(), params.encode(), hashlib.sha256).hexdigest()

        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(
                f"https://api.binance.com/api/v3/order?{params}&signature={sig}",
                headers={"X-MBX-APIKEY": key},
            )
        d = r.json()

        if "orderId" not in d:
            return {"status": "error", "message": d.get("msg", "Order failed"), "code": d.get("code")}

        executed_qty  = float(d.get("executedQty", 0))
        cummulative_q = float(d.get("cummulativeQuoteQty", 0))
        avg_price     = cummulative_q / executed_qty if executed_qty > 0 else price

        return {
            "status": "success",
            "data": {
                "order_id":      d["orderId"],
                "symbol":        d["symbol"],
                "side":          d["side"],
                "status":        d["status"],
                "qty":           executed_qty,
                "usdt_spent":    cummulative_q,
                "avg_price":     round(avg_price, 4),
                "timestamp":     d.get("transactTime"),
            },
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/api/v1/trade/orders")
async def get_open_orders(symbol: str = ""):
    """Get open orders"""
    try:
        import hmac, hashlib, time
        import httpx
        key    = settings.BINANCE_API_KEY
        secret = settings.BINANCE_SECRET_KEY
        if not key or not secret:
            return {"status": "error", "message": "Binance API key not configured"}

        ts  = int(time.time() * 1000)
        sym_param = f"symbol={symbol.replace('/','')}&" if symbol else ""
        msg = f"{sym_param}timestamp={ts}"
        sig = hmac.new(secret.encode(), msg.encode(), hashlib.sha256).hexdigest()

        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                f"https://api.binance.com/api/v3/openOrders?{msg}&signature={sig}",
                headers={"X-MBX-APIKEY": key},
            )
        orders = r.json()
        if isinstance(orders, dict) and "msg" in orders:
            return {"status": "error", "message": orders["msg"]}

        return {
            "status": "success",
            "data": [
                {
                    "order_id":  o["orderId"],
                    "symbol":    o["symbol"],
                    "side":      o["side"],
                    "type":      o["type"],
                    "price":     float(o["price"]),
                    "qty":       float(o["origQty"]),
                    "filled":    float(o["executedQty"]),
                    "status":    o["status"],
                    "time":      o["time"],
                }
                for o in orders
            ],
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/api/v1/trade/history")
async def get_trade_history(symbol: str = "BTCUSDT", limit: int = 50):
    """Get recent trade history with PnL tracking"""
    try:
        import hmac, hashlib, time
        import httpx
        key    = settings.BINANCE_API_KEY
        secret = settings.BINANCE_SECRET_KEY
        if not key or not secret:
            return {"status": "error", "message": "Binance API key not configured"}

        sym = symbol.replace("/", "")
        ts  = int(time.time() * 1000)
        msg = f"symbol={sym}&limit={limit}&timestamp={ts}"
        sig = hmac.new(secret.encode(), msg.encode(), hashlib.sha256).hexdigest()

        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                f"https://api.binance.com/api/v3/myTrades?{msg}&signature={sig}",
                headers={"X-MBX-APIKEY": key},
            )
        trades = r.json()
        if isinstance(trades, dict) and "msg" in trades:
            return {"status": "error", "message": trades["msg"]}

        # Calculate simple PnL: buy then sell pairs
        buys, total_pnl = [], 0.0
        result = []
        for t in sorted(trades, key=lambda x: x["time"]):
            qty   = float(t["qty"])
            price = float(t["price"])
            fee   = float(t["commission"])
            if t["isBuyer"]:
                buys.append({"qty": qty, "price": price, "fee": fee})
                result.append({
                    "id":         t["id"],
                    "symbol":     t["symbol"],
                    "side":       "BUY",
                    "price":      price,
                    "qty":        qty,
                    "usdt":       round(qty * price, 2),
                    "fee":        round(fee, 6),
                    "fee_asset":  t["commissionAsset"],
                    "time":       t["time"],
                    "pnl":        None,
                })
            else:
                # Match with oldest buy
                pnl = 0.0
                if buys:
                    buy = buys.pop(0)
                    pnl = round((price - buy["price"]) * qty - fee - buy["fee"], 4)
                    total_pnl += pnl
                result.append({
                    "id":        t["id"],
                    "symbol":    t["symbol"],
                    "side":      "SELL",
                    "price":     price,
                    "qty":       qty,
                    "usdt":      round(qty * price, 2),
                    "fee":       round(fee, 6),
                    "fee_asset": t["commissionAsset"],
                    "time":      t["time"],
                    "pnl":       pnl,
                })

        return {
            "status": "success",
            "data": {
                "trades":    list(reversed(result)),   # newest first
                "total_pnl": round(total_pnl, 4),
                "total_trades": len(result),
                "symbol":    sym,
            },
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ═══════════════════════════════════════════════════════════════════════════════
# FUTURES TRADING (USDT-M) — max 3x leverage
# ═══════════════════════════════════════════════════════════════════════════════

FUTURES_BASE = "https://fapi.binance.com"
MAX_LEVERAGE = 3


def _futures_sign(params: str, secret: str) -> str:
    import hmac, hashlib
    return hmac.new(secret.encode(), params.encode(), hashlib.sha256).hexdigest()


@app.get("/api/v1/futures/account")
async def get_futures_account():
    """Get Binance Futures account info — balances, positions, leverage."""
    try:
        import time
        import httpx
        key    = settings.BINANCE_API_KEY
        secret = settings.BINANCE_SECRET_KEY
        if not key or not secret:
            return {"status": "error", "message": "API key not configured"}

        ts  = int(time.time() * 1000)
        msg = f"timestamp={ts}"
        sig = _futures_sign(msg, secret)

        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                f"{FUTURES_BASE}/fapi/v2/account?{msg}&signature={sig}",
                headers={"X-MBX-APIKEY": key},
            )
        d = r.json()
        if "msg" in d and "code" in d:
            return {"status": "error", "message": d["msg"], "code": d["code"]}

        # Active positions (non-zero)
        positions = [
            {
                "symbol":         p["symbol"],
                "side":           "LONG" if float(p["positionAmt"]) > 0 else "SHORT" if float(p["positionAmt"]) < 0 else "NONE",
                "size":           abs(float(p["positionAmt"])),
                "entry_price":    float(p["entryPrice"]),
                "mark_price":     float(p.get("markPrice", 0)),
                "unrealized_pnl": float(p["unrealizedProfit"]),
                "leverage":       int(p["leverage"]),
                "margin_type":    p.get("marginType", "cross"),
                "notional":       abs(float(p.get("notional", 0))),
            }
            for p in d.get("positions", [])
            if abs(float(p.get("positionAmt", 0))) > 0
        ]

        return {
            "status": "success",
            "data": {
                "total_balance":     float(d.get("totalWalletBalance", 0)),
                "available_balance": float(d.get("availableBalance", 0)),
                "total_unrealized":  float(d.get("totalUnrealizedProfit", 0)),
                "total_margin":      float(d.get("totalMarginBalance", 0)),
                "can_trade":         d.get("canTrade", False),
                "positions":         positions,
            },
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/api/v1/futures/leverage")
async def set_futures_leverage(request: Request):
    """
    Set leverage for a symbol. Max 3x enforced.
    Body: { "symbol": "BTCUSDT", "leverage": 2 }
    """
    try:
        import time
        import httpx
        body = await request.json()
        key    = settings.BINANCE_API_KEY
        secret = settings.BINANCE_SECRET_KEY
        if not key or not secret:
            return {"status": "error", "message": "API key not configured"}

        symbol   = body.get("symbol", "BTCUSDT").replace("/", "")
        leverage = min(int(body.get("leverage", 1)), MAX_LEVERAGE)  # hard cap at 3x

        ts  = int(time.time() * 1000)
        msg = f"symbol={symbol}&leverage={leverage}&timestamp={ts}"
        sig = _futures_sign(msg, secret)

        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.post(
                f"{FUTURES_BASE}/fapi/v1/leverage?{msg}&signature={sig}",
                headers={"X-MBX-APIKEY": key},
            )
        d = r.json()
        if "msg" in d and "code" in d and d.get("code", 0) < 0:
            return {"status": "error", "message": d["msg"], "code": d["code"]}

        return {
            "status": "success",
            "data": {
                "symbol":        d.get("symbol", symbol),
                "leverage":      int(d.get("leverage", leverage)),
                "max_notional":  d.get("maxNotionalValue", ""),
            },
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/api/v1/futures/order")
async def place_futures_order(request: Request):
    """
    Place a Futures USDT-M market order. Max 3x leverage enforced.
    Body: {
        "symbol": "BTCUSDT",
        "side": "BUY" | "SELL",
        "usdt_amount": 100,
        "leverage": 2,
        "position_side": "LONG" | "SHORT"  (hedge mode) or omit for one-way
    }

    BUY+LONG  = open long    | SELL+LONG  = close long
    SELL+SHORT = open short  | BUY+SHORT  = close short
    """
    try:
        import time, math
        import httpx
        body = await request.json()
        key    = settings.BINANCE_API_KEY
        secret = settings.BINANCE_SECRET_KEY
        if not key or not secret:
            return {"status": "error", "message": "API key not configured"}

        symbol      = body.get("symbol", "BTCUSDT").replace("/", "")
        side        = body.get("side", "BUY").upper()
        usdt_amount = float(body.get("usdt_amount", 0))
        leverage    = min(int(body.get("leverage", 1)), MAX_LEVERAGE)

        if usdt_amount <= 0:
            return {"status": "error", "message": "usdt_amount must be > 0"}
        if leverage < 1 or leverage > MAX_LEVERAGE:
            return {"status": "error", "message": f"Leverage must be 1-{MAX_LEVERAGE}x"}

        # 1. Set leverage first
        ts  = int(time.time() * 1000)
        lev_msg = f"symbol={symbol}&leverage={leverage}&timestamp={ts}"
        lev_sig = _futures_sign(lev_msg, secret)

        async with httpx.AsyncClient(timeout=10) as client:
            await client.post(
                f"{FUTURES_BASE}/fapi/v1/leverage?{lev_msg}&signature={lev_sig}",
                headers={"X-MBX-APIKEY": key},
            )

        # 2. Get current price
        async with httpx.AsyncClient(timeout=5) as client:
            pr = (await client.get(
                f"{FUTURES_BASE}/fapi/v1/ticker/price?symbol={symbol}"
            )).json()
        price = float(pr.get("price", 0))
        if price == 0:
            return {"status": "error", "message": f"Cannot fetch price for {symbol}"}

        # 3. Calculate quantity — leveraged notional / price
        notional = usdt_amount * leverage
        qty = math.floor(notional / price * 1000) / 1000  # 3 decimal precision

        # 4. Place market order
        ts  = int(time.time() * 1000)
        params = f"symbol={symbol}&side={side}&type=MARKET&quantity={qty}&timestamp={ts}"
        # Add positionSide if provided (hedge mode)
        pos_side = body.get("position_side", "").upper()
        if pos_side in ("LONG", "SHORT"):
            params += f"&positionSide={pos_side}"
        sig = _futures_sign(params, secret)

        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(
                f"{FUTURES_BASE}/fapi/v1/order?{params}&signature={sig}",
                headers={"X-MBX-APIKEY": key},
            )
        d = r.json()

        if "orderId" not in d:
            return {"status": "error", "message": d.get("msg", "Order failed"), "code": d.get("code")}

        executed_qty = float(d.get("executedQty", 0))
        cum_quote    = float(d.get("cumQuote", 0))
        avg_price    = cum_quote / executed_qty if executed_qty > 0 else price

        return {
            "status": "success",
            "data": {
                "order_id":     d["orderId"],
                "symbol":       d["symbol"],
                "side":         d["side"],
                "position_side":d.get("positionSide", "BOTH"),
                "status":       d["status"],
                "qty":          executed_qty,
                "avg_price":    round(avg_price, 4),
                "leverage":     leverage,
                "notional":     round(executed_qty * avg_price, 2),
                "margin_used":  round(executed_qty * avg_price / leverage, 2),
                "timestamp":    d.get("updateTime"),
            },
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/api/v1/futures/close")
async def close_futures_position(request: Request):
    """
    Close an entire futures position for a symbol.
    Body: { "symbol": "BTCUSDT" }
    """
    try:
        import time
        import httpx
        body = await request.json()
        key    = settings.BINANCE_API_KEY
        secret = settings.BINANCE_SECRET_KEY
        symbol = body.get("symbol", "BTCUSDT").replace("/", "")

        # Get current position
        ts  = int(time.time() * 1000)
        msg = f"timestamp={ts}"
        sig = _futures_sign(msg, secret)

        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                f"{FUTURES_BASE}/fapi/v2/positionRisk?{msg}&signature={sig}",
                headers={"X-MBX-APIKEY": key},
            )
        positions = r.json()
        if isinstance(positions, dict) and "msg" in positions:
            return {"status": "error", "message": positions["msg"]}

        pos = next((p for p in positions if p["symbol"] == symbol and abs(float(p["positionAmt"])) > 0), None)
        if not pos:
            return {"status": "error", "message": f"No open position for {symbol}"}

        amt = float(pos["positionAmt"])
        close_side = "SELL" if amt > 0 else "BUY"
        close_qty  = abs(amt)

        ts  = int(time.time() * 1000)
        params = f"symbol={symbol}&side={close_side}&type=MARKET&quantity={close_qty}&reduceOnly=true&timestamp={ts}"
        sig = _futures_sign(params, secret)

        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(
                f"{FUTURES_BASE}/fapi/v1/order?{params}&signature={sig}",
                headers={"X-MBX-APIKEY": key},
            )
        d = r.json()
        if "orderId" not in d:
            return {"status": "error", "message": d.get("msg", "Close failed")}

        return {
            "status": "success",
            "data": {
                "order_id":     d["orderId"],
                "symbol":       d["symbol"],
                "side":         close_side,
                "closed_qty":   close_qty,
                "status":       d["status"],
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


# ── Quantitative Analysis Endpoints ──────────────────────────────────────────

@app.post("/api/v1/analysis/confluence")
async def get_confluence(request: Request):
    """
    Full confluence analysis: AMD + OFI + Microstructure + StatArb → 0-100 score.
    Body: { "symbol": "BTC/USDT", "timeframe": "1h" }
    """
    try:
        from app.trading.confluence_engine import analyze_confluence, confluence_to_dict
        body      = await request.json()
        symbol    = body.get("symbol", "BTC/USDT")
        timeframe = body.get("timeframe", "1h")
        result    = await analyze_confluence(symbol, timeframe, amd_detector, binance_ws)
        return {"status": "success", "data": confluence_to_dict(result)}
    except Exception as e:
        logger.error(f"Confluence error: {e}")
        return {"status": "error", "message": str(e)}


@app.post("/api/v1/analysis/microstructure")
async def get_microstructure(request: Request):
    """
    Real-time microstructure: OFI (multi-level + integrated), VAMP, micro-price,
    Avellaneda-Stoikov optimal quotes.
    Body: { "symbol": "BTC/USDT", "depth": 10 }
    """
    try:
        from app.trading.market_microstructure import analyze_microstructure_live
        body   = await request.json()
        symbol = body.get("symbol", "BTC/USDT")
        depth  = int(body.get("depth", 10))
        data   = await analyze_microstructure_live(symbol, binance_ws, depth)
        return {"status": "success", "data": data}
    except Exception as e:
        logger.error(f"Microstructure error: {e}")
        return {"status": "error", "message": str(e)}


@app.post("/api/v1/analysis/statarb")
async def get_statarb(request: Request):
    """
    Statistical arbitrage: Engle-Granger cointegration + Kalman hedge ratio + Z-score signal.
    Body: { "symbol_a": "BTCUSDT", "symbol_b": "ETHUSDT", "interval": "1h" }
    or   { "scan": true, "interval": "1h" }  — scans all default pairs
    """
    try:
        from app.trading.statistical_arbitrage import analyze_stat_arb_live, scan_pairs_live
        body = await request.json()
        if body.get("scan"):
            data = await scan_pairs_live(binance_ws, interval=body.get("interval", "1h"))
        else:
            data = await analyze_stat_arb_live(
                body.get("symbol_a", "BTCUSDT"),
                body.get("symbol_b", "ETHUSDT"),
                binance_ws,
                interval=body.get("interval", "1h"),
                limit=int(body.get("limit", 200)),
            )
        return {"status": "success", "data": data}
    except Exception as e:
        logger.error(f"StatArb error: {e}")
        return {"status": "error", "message": str(e)}


@app.post("/api/v1/tune")
async def trigger_tune():
    """Manually trigger auto-tuner for all coins."""
    try:
        from app.trading.auto_tuner import tune_all_coins
        results = await tune_all_coins(binance_ws)
        # Clear signal cache so next request uses new params
        from app.core.db import get_conn
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE signal_cache")
        return {"status": "success", "data": results}
    except Exception as e:
        logger.error(f"Manual tune error: {e}")
        return {"status": "error", "message": str(e)}


@app.get("/api/v1/tune/status")
async def tune_status():
    """Get current coin parameters for all tuned coins."""
    try:
        from app.core.db import get_conn
        import psycopg2.extras
        with get_conn() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute("SELECT * FROM coin_parameters ORDER BY symbol")
                rows = cur.fetchall()
        return {
            "status": "success",
            "data": {
                "coins_tuned": len(rows),
                "parameters": [dict(r) for r in rows],
            },
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
        access_log=True,
    )
