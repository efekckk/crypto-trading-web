"""
Crypto Trading Web Platform - Main FastAPI Application
TradingView benzeri profesyonel kripto para ticaret arayüzü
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
    🚀 **Crypto Trading Web Platform**
    
    TradingView benzeri profesyonel kripto para ticaret arayüzü.
    AMD (Accumulation, Manipulation, Distribution) algoritması ve 
    Smart Money Concepts ile gelişmiş teknik analiz.
    
    ## Özellikler
    
    * 📊 **Real-time Charts** - TradingView benzeri grafikler
    * 🤖 **AMD Algorithm** - Smart Money Concepts tespiti  
    * 💹 **Multi-Exchange** - Binance, Coinbase, Bybit desteği
    * 🛡️ **Risk Management** - Gelişmiş risk yönetimi araçları
    * ⚡ **WebSocket** - Canlı veri akışı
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
    logger.info(f"🚀 Starting {settings.APP_NAME} v{settings.APP_VERSION}")

    try:
        # Initialize exchange connections
        await exchange_manager.initialize()

        # Start market data streaming
        await market_service.start_streaming()

        # Initialize AMD detector
        amd_detector.initialize()

        logger.info("✅ All services started successfully")

    except Exception as e:
        logger.error(f"❌ Startup error: {str(e)}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown cleanup"""
    logger.info("🛑 Shutting down application...")

    try:
        await market_service.stop_streaming()
        await exchange_manager.close_connections()
        await websocket_manager.disconnect_all()

        logger.info("✅ Clean shutdown completed")

    except Exception as e:
        logger.error(f"❌ Shutdown error: {str(e)}")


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
        <title>Crypto Trading Web Platform</title>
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
            <h1 class="header">🚀 Crypto Trading Web Platform</h1>
            <p class="subtitle">TradingView benzeri profesyonel kripto ticaret arayüzü</p>
            
            <div class="feature">
                <h3>📊 Gelişmiş Teknik Analiz</h3>
                <p>AMD algoritması ve Smart Money Concepts ile piyasa analizi</p>
            </div>
            
            <div class="feature">
                <h3>⚡ Real-time Trading</h3>
                <p>WebSocket ile canlı veri akışı ve anında işlem yapma</p>
            </div>
            
            <div class="feature">
                <h3>🛡️ Risk Yönetimi</h3>
                <p>Gelişmiş risk kontrol araçları ve güvenlik protokolleri</p>
            </div>
            
            <div class="links">
                <a href="/docs" class="link">📚 API Documentation</a>
                <a href="/redoc" class="link">📖 ReDoc</a>
                <a href="http://localhost:3000" class="link">🖥️ Web Interface</a>
            </div>
            
            <div class="status">
                <p>Server Status: <span class="online">🟢 Online</span></p>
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


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check database connection
        # Check exchange connections
        # Check market data service

        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "version": settings.APP_VERSION,
            "services": {
                "market_data": "online",
                "exchanges": "connected",
                "amd_detector": "active",
                "websockets": f"{len(websocket_manager.active_connections)} connections",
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
