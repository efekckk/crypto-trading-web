"""
Sentiment Analysis API Routes
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import Dict, Optional
from datetime import datetime
from pydantic import BaseModel, Field

from app.trading.sentiment_analyzer import (
    sentiment_analyzer,
    analyze_symbol_sentiment,
    get_sentiment_metrics,
)
from app.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/sentiment", tags=["Sentiment Analysis"])


# Request Models
class SentimentAnalysisRequest(BaseModel):
    symbol: str = Field(description="Trading pair symbol")
    include_history: bool = Field(
        default=False, description="Include historical sentiment data"
    )


class SentimentSignalsRequest(BaseModel):
    symbol: str = Field(description="Trading pair symbol")
    signal_types: Optional[list] = Field(
        default=None, description="Specific signal types to include"
    )


@router.post("/analyze")
async def analyze_sentiment(request: SentimentAnalysisRequest):
    """
    Analyze current market sentiment for a symbol
    """
    try:
        logger.info(f"📊 Analyzing sentiment for {request.symbol}")

        # Perform sentiment analysis
        sentiment = await analyze_symbol_sentiment(request.symbol)

        # Get sentiment summary
        summary = sentiment_analyzer.get_sentiment_summary(request.symbol)

        response_data = {
            "symbol": request.symbol,
            "timestamp": sentiment.timestamp.isoformat(),
            "current_sentiment": {
                "overall": sentiment.overall_sentiment.value,
                "score": sentiment.composite_score,
                "confidence": sentiment.confidence,
                "fear_greed_index": sentiment.fear_greed_index,
                "momentum": sentiment.sentiment_momentum,
                "sentiment_type": sentiment.overall_sentiment.value,
            },
            "breakdown": {
                "price_action": sentiment.price_sentiment,
                "social_media": sentiment.social_sentiment,
                "news": sentiment.news_sentiment,
                "options_flow": sentiment.options_sentiment,
            },
            "sources": [
                {
                    "source": source.source,
                    "score": source.score,
                    "confidence": source.confidence,
                    "sentiment_type": source.sentiment_type.value,
                }
                for source in sentiment.sources
            ],
        }

        # Add historical data if requested
        if request.include_history:
            if request.symbol in sentiment_analyzer.sentiment_history:
                history = sentiment_analyzer.sentiment_history[request.symbol][
                    -20:
                ]  # Last 20 readings
                response_data["history"] = [
                    {
                        "timestamp": h.timestamp.isoformat(),
                        "score": h.composite_score,
                        "fear_greed": h.fear_greed_index,
                        "sentiment_type": h.overall_sentiment.value,
                    }
                    for h in history
                ]

        return {"status": "success", "data": response_data}

    except Exception as e:
        logger.error(f"Error analyzing sentiment for {request.symbol}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/summary/{symbol}")
async def get_sentiment_summary(symbol: str):
    """
    Get comprehensive sentiment summary for a symbol
    """
    try:
        summary = sentiment_analyzer.get_sentiment_summary(symbol)

        if "error" in summary:
            # Perform initial analysis if no data exists
            await analyze_symbol_sentiment(symbol)
            summary = sentiment_analyzer.get_sentiment_summary(symbol)

        return {"status": "success", "data": summary}

    except Exception as e:
        logger.error(f"Error getting sentiment summary for {symbol}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/signals")
async def get_sentiment_signals(request: SentimentSignalsRequest):
    """
    Generate trading signals based on sentiment analysis
    """
    try:
        logger.info(f"🔍 Generating sentiment signals for {request.symbol}")

        # Ensure we have recent sentiment data
        await analyze_symbol_sentiment(request.symbol)

        # Get trading signals
        signals = sentiment_analyzer.get_trading_signals(request.symbol)

        if "error" in signals:
            raise HTTPException(status_code=400, detail=signals["error"])

        # Filter signals by type if specified
        if request.signal_types:
            filtered_signals = [
                signal
                for signal in signals["signals"]
                if signal["type"] in request.signal_types
            ]
            signals["signals"] = filtered_signals

        return {"status": "success", "data": signals}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            f"Error generating sentiment signals for {request.symbol}: {str(e)}"
        )
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/metrics/{symbol}")
async def get_sentiment_analysis_metrics(symbol: str):
    """
    Get detailed sentiment metrics and analysis
    """
    try:
        metrics = get_sentiment_metrics(symbol)

        if not metrics:
            # Perform analysis to generate metrics
            await analyze_symbol_sentiment(symbol)
            metrics = get_sentiment_metrics(symbol)

        if not metrics:
            return {
                "status": "error",
                "message": "Insufficient data for metrics analysis",
            }

        return {
            "status": "success",
            "data": {
                "symbol": symbol,
                "timestamp": datetime.now().isoformat(),
                "volatility_regime": metrics.volatility_regime,
                "sentiment_divergence": metrics.sentiment_divergence,
                "extreme_readings": metrics.sentiment_extremes,
                "mean_reversion_signal": metrics.mean_reversion_signal,
                "trend_confirmation": metrics.trend_confirmation,
                "contrarian_signal": metrics.contrarian_signal,
                "interpretation": {
                    "volatility_regime": {
                        "high": "High sentiment volatility - expect rapid changes",
                        "normal": "Normal sentiment patterns",
                        "low": "Low sentiment volatility - stable sentiment",
                    }[metrics.volatility_regime],
                    "sentiment_divergence": "Positive divergence"
                    if metrics.sentiment_divergence > 0.2
                    else "Negative divergence"
                    if metrics.sentiment_divergence < -0.2
                    else "No significant divergence",
                    "mean_reversion_potential": "High"
                    if abs(metrics.mean_reversion_signal) > 0.5
                    else "Medium"
                    if abs(metrics.mean_reversion_signal) > 0.2
                    else "Low",
                },
            },
        }

    except Exception as e:
        logger.error(f"Error getting sentiment metrics for {symbol}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/fear-greed-index")
async def get_fear_greed_index(symbols: str = "BTC/USDT,ETH/USDT,BNB/USDT"):
    """
    Get Fear & Greed Index for multiple symbols
    """
    try:
        symbol_list = [s.strip() for s in symbols.split(",")]
        results = {}

        for symbol in symbol_list:
            try:
                # Ensure we have recent data
                sentiment = await analyze_symbol_sentiment(symbol)
                results[symbol] = {
                    "fear_greed_index": sentiment.fear_greed_index,
                    "sentiment_score": sentiment.composite_score,
                    "sentiment_type": sentiment.overall_sentiment.value,
                    "timestamp": sentiment.timestamp.isoformat(),
                }
            except Exception as e:
                results[symbol] = {"error": str(e)}

        # Calculate market-wide fear & greed
        valid_indices = [
            data["fear_greed_index"]
            for data in results.values()
            if "fear_greed_index" in data
        ]

        market_fear_greed = (
            sum(valid_indices) / len(valid_indices) if valid_indices else 50
        )

        # Determine market sentiment
        if market_fear_greed > 75:
            market_sentiment = "Extreme Greed"
        elif market_fear_greed > 55:
            market_sentiment = "Greed"
        elif market_fear_greed < 25:
            market_sentiment = "Extreme Fear"
        elif market_fear_greed < 45:
            market_sentiment = "Fear"
        else:
            market_sentiment = "Neutral"

        return {
            "status": "success",
            "data": {
                "timestamp": datetime.now().isoformat(),
                "market_fear_greed_index": round(market_fear_greed, 1),
                "market_sentiment": market_sentiment,
                "symbol_breakdown": results,
                "interpretation": {
                    "index": market_fear_greed,
                    "description": {
                        "0-25": "Extreme Fear - Time to buy?",
                        "25-45": "Fear - Potential buying opportunity",
                        "45-55": "Neutral - Balanced market",
                        "55-75": "Greed - Caution advised",
                        "75-100": "Extreme Greed - Time to sell?",
                    },
                    "current_phase": market_sentiment,
                },
            },
        }

    except Exception as e:
        logger.error(f"Error getting fear & greed index: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sentiment-heatmap")
async def get_sentiment_heatmap():
    """
    Get sentiment heatmap for major cryptocurrencies
    """
    try:
        symbols = [
            "BTC/USDT",
            "ETH/USDT",
            "BNB/USDT",
            "ADA/USDT",
            "SOL/USDT",
            "MATIC/USDT",
            "DOT/USDT",
            "LINK/USDT",
            "UNI/USDT",
            "LTC/USDT",
        ]

        heatmap_data = {}

        for symbol in symbols:
            try:
                sentiment = await analyze_symbol_sentiment(symbol)
                heatmap_data[symbol] = {
                    "sentiment_score": sentiment.composite_score,
                    "fear_greed_index": sentiment.fear_greed_index,
                    "momentum": sentiment.sentiment_momentum,
                    "confidence": sentiment.confidence,
                    "sentiment_type": sentiment.overall_sentiment.value,
                    "color_intensity": abs(
                        sentiment.composite_score
                    ),  # For heatmap coloring
                    "direction": "positive"
                    if sentiment.composite_score > 0
                    else "negative",
                }
            except Exception as e:
                heatmap_data[symbol] = {
                    "error": str(e),
                    "sentiment_score": 0,
                    "color_intensity": 0,
                }

        return {
            "status": "success",
            "data": {
                "timestamp": datetime.now().isoformat(),
                "heatmap": heatmap_data,
                "summary": {
                    "most_bullish": max(
                        heatmap_data.keys(),
                        key=lambda x: heatmap_data[x].get("sentiment_score", -1),
                    ),
                    "most_bearish": min(
                        heatmap_data.keys(),
                        key=lambda x: heatmap_data[x].get("sentiment_score", 1),
                    ),
                    "total_symbols": len(
                        [k for k, v in heatmap_data.items() if "error" not in v]
                    ),
                    "bullish_count": len(
                        [
                            k
                            for k, v in heatmap_data.items()
                            if v.get("sentiment_score", 0) > 0.1
                        ]
                    ),
                    "bearish_count": len(
                        [
                            k
                            for k, v in heatmap_data.items()
                            if v.get("sentiment_score", 0) < -0.1
                        ]
                    ),
                },
            },
        }

    except Exception as e:
        logger.error(f"Error generating sentiment heatmap: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


class BatchAnalysisRequest(BaseModel):
    symbols: list = Field(
        default=["BTC/USDT", "ETH/USDT", "BNB/USDT"],
        description="List of symbols to analyze",
    )


@router.post("/batch-analyze")
async def batch_sentiment_analysis(
    request: BatchAnalysisRequest, background_tasks: BackgroundTasks = None
):
    """
    Perform batch sentiment analysis on multiple symbols
    """
    try:
        results = {}

        for symbol in request.symbols:
            try:
                sentiment = await analyze_symbol_sentiment(symbol)
                summary = sentiment_analyzer.get_sentiment_summary(symbol)

                results[symbol] = {
                    "sentiment_score": sentiment.composite_score,
                    "sentiment_type": sentiment.overall_sentiment.value,
                    "fear_greed_index": sentiment.fear_greed_index,
                    "confidence": sentiment.confidence,
                    "momentum": sentiment.sentiment_momentum,
                    "timestamp": sentiment.timestamp.isoformat(),
                }

            except Exception as e:
                results[symbol] = {"error": str(e)}

        return {
            "status": "success",
            "data": {
                "timestamp": datetime.now().isoformat(),
                "symbols_analyzed": len(request.symbols),
                "successful_analyses": len(
                    [r for r in results.values() if "error" not in r]
                ),
                "results": results,
            },
        }

    except Exception as e:
        logger.error(f"Error in batch sentiment analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
