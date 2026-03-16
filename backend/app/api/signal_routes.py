"""
Signal Engine API Routes
Generates actionable long/short signals with entry, SL, TP
using real Binance data.
"""

from fastapi import APIRouter, HTTPException
from typing import List, Optional
from datetime import datetime
from pydantic import BaseModel, Field

from app.trading.signal_engine import signal_engine, OHLCV, SignalDirection
from app.trading.strategy_selector import strategy_selector
from app.services.binance_ws import binance_ws
from app.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/signals", tags=["Trading Signals"])


class SignalRequest(BaseModel):
    symbol: str = Field(description="Trading pair (e.g. BTC/USDT)")
    interval: str = Field(default="1h", description="Candle interval")
    limit: int = Field(default=100, ge=50, le=500, description="Number of candles")


class MultiSignalRequest(BaseModel):
    symbols: List[str] = Field(
        default=[
            "BTC/USDT",
            "ETH/USDT",
            "SOL/USDT",
            "BNB/USDT",
            "LINK/USDT",
            "XRP/USDT",
            "ADA/USDT",
            "DOGE/USDT",
        ],
        description="Symbols to scan",
    )
    interval: str = Field(default="1h", description="Candle interval")


async def _fetch_candles(symbol: str, interval: str, limit: int) -> List[OHLCV]:
    """Fetch real candles from Binance REST API (no key required)"""
    raw = await binance_ws.fetch_historical_klines(symbol, interval, limit)
    candles = []
    for k in raw:
        candles.append(
            OHLCV(
                timestamp=datetime.fromisoformat(k["timestamp"]),
                open=k["open"],
                high=k["high"],
                low=k["low"],
                close=k["close"],
                volume=k["volume"],
            )
        )
    return candles


def _get_asset_tier(symbol: str) -> str:
    """Determine asset tier for weight selection"""
    normalized = symbol.replace("/", "").lower()
    tier = strategy_selector.classify_asset(normalized)
    return tier.value


def _format_signal(sig) -> dict:
    """Format TradeSignal to JSON-serializable dict"""
    return {
        "signal_id": sig.signal_id,
        "symbol": sig.symbol,
        "timestamp": sig.timestamp.isoformat(),
        "direction": sig.direction.value,
        "strength": sig.strength.value,
        "confidence": sig.confidence,
        "entry_price": sig.entry_price,
        "stop_loss": sig.stop_loss,
        "take_profits": [
            {
                "price": tp.price,
                "close_pct": int(tp.percentage * 100),
                "r_multiple": tp.r_multiple,
            }
            for tp in sig.take_profits
        ],
        "risk_pct": sig.risk_pct,
        "risk_reward_ratio": sig.risk_reward_ratio,
        "position_size_pct": sig.position_size_pct,
        "timeframe": sig.timeframe,
        "market_regime": sig.market_regime,
        "volatility_pct": sig.volatility,
        "volume_profile": sig.volume_profile,
        "source_scores": sig.individual_scores,
        "notes": sig.notes,
    }


@router.post("/generate")
async def generate_signal(request: SignalRequest):
    """
    Generate a long/short trading signal for a single symbol.
    Uses real Binance candle data with unified signal aggregation.

    Returns entry price, stop loss, 3 take profit levels,
    position sizing, and confidence scores from each analysis source.
    """
    try:
        logger.info(f"Generating signal for {request.symbol} ({request.interval})")

        candles = await _fetch_candles(request.symbol, request.interval, request.limit)
        if len(candles) < 50:
            raise HTTPException(status_code=400, detail="Not enough candle data")

        tier = _get_asset_tier(request.symbol)
        sig = signal_engine.generate_signal(
            symbol=request.symbol,
            candles=candles,
            asset_tier=tier,
            timeframe=request.interval,
        )

        if sig is None:
            return {
                "status": "success",
                "data": {
                    "symbol": request.symbol,
                    "interval": request.interval,
                    "signal": None,
                    "reason": "No actionable signal — conditions not met or R:R below threshold",
                    "current_price": candles[-1].close,
                    "asset_tier": tier,
                    "timestamp": datetime.now().isoformat(),
                },
            }

        return {
            "status": "success",
            "data": {
                "asset_tier": tier,
                "signal": _format_signal(sig),
            },
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Signal generation error for {request.symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/scan")
async def scan_signals(request: MultiSignalRequest):
    """
    Scan multiple symbols for trading signals.
    Returns only symbols with actionable long/short signals.
    """
    try:
        logger.info(f"Scanning {len(request.symbols)} symbols for signals")

        results = {"long": [], "short": [], "no_signal": []}

        for symbol in request.symbols:
            try:
                candles = await _fetch_candles(symbol, request.interval, 100)
                if len(candles) < 50:
                    continue

                tier = _get_asset_tier(symbol)
                sig = signal_engine.generate_signal(
                    symbol=symbol,
                    candles=candles,
                    asset_tier=tier,
                    timeframe=request.interval,
                )

                if sig is None:
                    results["no_signal"].append(symbol)
                elif sig.direction == SignalDirection.LONG:
                    results["long"].append(_format_signal(sig))
                elif sig.direction == SignalDirection.SHORT:
                    results["short"].append(_format_signal(sig))

            except Exception as e:
                logger.error(f"Error scanning {symbol}: {e}")
                continue

        return {
            "status": "success",
            "data": {
                "timestamp": datetime.now().isoformat(),
                "interval": request.interval,
                "total_scanned": len(request.symbols),
                "long_signals": len(results["long"]),
                "short_signals": len(results["short"]),
                "no_signal": len(results["no_signal"]),
                "signals": {
                    "long": results["long"],
                    "short": results["short"],
                },
                "no_signal_symbols": results["no_signal"],
            },
        }

    except Exception as e:
        logger.error(f"Signal scan error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
