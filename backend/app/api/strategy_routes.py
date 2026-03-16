"""
Strategy Recommendation API Routes
Uses real Binance data to classify assets and recommend optimal trading algorithms.
"""

from fastapi import APIRouter, HTTPException
from typing import Dict, List, Optional
from datetime import datetime
from pydantic import BaseModel, Field
from dataclasses import asdict

from app.trading.strategy_selector import (
    strategy_selector,
    AssetTier,
    StrategyType,
)
from app.services.binance_ws import binance_ws
from app.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/strategy", tags=["Strategy Recommendations"])


class StrategyAnalysisRequest(BaseModel):
    symbol: str = Field(description="Trading pair symbol (e.g. BTC/USDT)")


class MultiAnalysisRequest(BaseModel):
    symbols: List[str] = Field(
        default=["BTC/USDT", "ETH/USDT", "SOL/USDT", "LINK/USDT", "DOGE/USDT"],
        description="List of symbols to analyze",
    )


@router.post("/recommend")
async def recommend_strategy(request: StrategyAnalysisRequest):
    """
    Analyze asset and recommend optimal trading strategies.
    Uses real-time Binance data for classification.
    """
    try:
        logger.info(f"Analyzing strategies for {request.symbol}")

        # Get real-time data from Binance WebSocket cache
        ticker = binance_ws.get_ticker(request.symbol)

        if not ticker:
            # Fallback: try fetching from REST
            binance_ws.subscribed_symbols = {
                binance_ws._normalize_symbol(s) for s in binance_ws.default_symbols
            }
            await binance_ws._fetch_initial_tickers()
            ticker = binance_ws.get_ticker(request.symbol)

        if not ticker:
            raise HTTPException(
                status_code=404,
                detail=f"No market data available for {request.symbol}",
            )

        # Build asset profile from real data
        profile = strategy_selector.build_asset_profile(
            symbol=request.symbol,
            price=ticker.price,
            volume_24h=ticker.volume_24h,
            quote_volume_24h=ticker.quote_volume_24h,
            high_24h=ticker.high_24h,
            low_24h=ticker.low_24h,
            change_24h_pct=ticker.change_24h_percent,
            bid_price=ticker.bid_price,
            ask_price=ticker.ask_price,
        )

        # Generate strategy recommendations
        report = strategy_selector.recommend_strategies(profile)

        # Format response
        formatted = binance_ws.format_symbol(profile.symbol)

        return {
            "status": "success",
            "data": {
                "symbol": formatted,
                "timestamp": datetime.now().isoformat(),
                "asset_classification": {
                    "tier": profile.tier.value,
                    "tier_label": {
                        "major": "Major Asset (Tier 1)",
                        "liquid_altcoin": "Liquid Altcoin (Tier 2)",
                        "low_cap_meme": "Low-Cap / Meme Coin (Tier 3)",
                        "unknown": "Unclassified",
                    }.get(profile.tier.value, "Unknown"),
                    "daily_volume_usd": round(profile.daily_volume_usd, 2),
                    "spread_pct": round(profile.spread_pct, 4),
                    "volatility_24h_pct": round(profile.volatility_24h, 2),
                    "liquidity_score": profile.liquidity_score,
                    "manipulation_risk": round(profile.manipulation_risk, 2),
                    "institutional_flow": round(profile.institutional_flow, 2),
                    "social_sensitivity": round(profile.social_sensitivity, 2),
                    "correlation_to_btc": profile.correlation_to_btc,
                },
                "recommended_strategies": [
                    {
                        "strategy": rec.strategy.value,
                        "confidence": round(rec.confidence, 2),
                        "risk_level": rec.risk_level.value,
                        "expected_sharpe": rec.expected_sharpe,
                        "min_capital_usd": rec.min_capital_usd,
                        "description": rec.description,
                        "parameters": rec.parameters,
                        "warnings": rec.warnings,
                    }
                    for rec in report.recommended_strategies
                ],
                "avoid_strategies": report.avoid_strategies,
                "optimal_stat_arb_pairs": report.optimal_pairs,
                "risk_summary": report.risk_summary,
            },
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error recommending strategies for {request.symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/analyze-all")
async def analyze_all_symbols(request: MultiAnalysisRequest):
    """
    Analyze multiple symbols and classify them with strategy recommendations.
    Returns a comparison table across all asset tiers.
    """
    try:
        logger.info(f"Analyzing {len(request.symbols)} symbols")

        # Ensure we have data
        binance_ws.subscribed_symbols = {
            binance_ws._normalize_symbol(s) for s in binance_ws.default_symbols
        }
        if not binance_ws.tickers:
            await binance_ws._fetch_initial_tickers()

        results = {"major": [], "liquid_altcoin": [], "low_cap_meme": [], "unknown": []}

        for symbol in request.symbols:
            ticker = binance_ws.get_ticker(symbol)
            if not ticker:
                continue

            profile = strategy_selector.build_asset_profile(
                symbol=symbol,
                price=ticker.price,
                volume_24h=ticker.volume_24h,
                quote_volume_24h=ticker.quote_volume_24h,
                high_24h=ticker.high_24h,
                low_24h=ticker.low_24h,
                change_24h_pct=ticker.change_24h_percent,
                bid_price=ticker.bid_price,
                ask_price=ticker.ask_price,
            )

            report = strategy_selector.recommend_strategies(profile)
            formatted = binance_ws.format_symbol(profile.symbol)

            entry = {
                "symbol": formatted,
                "price": ticker.price,
                "change_24h_pct": round(ticker.change_24h_percent, 2),
                "volume_usd": round(ticker.quote_volume_24h, 0),
                "spread_pct": round(profile.spread_pct, 4),
                "liquidity_score": profile.liquidity_score,
                "top_strategy": report.recommended_strategies[0].strategy.value
                if report.recommended_strategies
                else "none",
                "top_strategy_confidence": round(
                    report.recommended_strategies[0].confidence, 2
                )
                if report.recommended_strategies
                else 0,
                "risk_level": report.risk_summary["overall_risk"],
            }

            results[profile.tier.value].append(entry)

        return {
            "status": "success",
            "data": {
                "timestamp": datetime.now().isoformat(),
                "total_analyzed": sum(len(v) for v in results.values()),
                "classification": {
                    "major_assets": {
                        "count": len(results["major"]),
                        "description": "Deep liquidity, tight spreads. Best for Market Making, AMD, StatArb.",
                        "assets": results["major"],
                    },
                    "liquid_altcoins": {
                        "count": len(results["liquid_altcoin"]),
                        "description": "Moderate liquidity, reactive to news. Best for Momentum, Sentiment.",
                        "assets": results["liquid_altcoin"],
                    },
                    "meme_low_cap": {
                        "count": len(results["low_cap_meme"]),
                        "description": "Low liquidity, social-driven. Only Sentiment Analysis recommended.",
                        "assets": results["low_cap_meme"],
                    },
                },
                "summary_table": {
                    "headers": ["Strategy", "Best For", "Key Requirement", "Reason"],
                    "rows": [
                        [
                            "Market Making",
                            "BTC, ETH, SOL",
                            "High Liquidity, Low Spread",
                            "Low cost per trade enables HFT",
                        ],
                        [
                            "AMD / Wyckoff",
                            "BTC, ETH, Large Alts",
                            "Institutional Volume",
                            "Tracking smart money footprints",
                        ],
                        [
                            "StatArb",
                            "BTC-ETH, ETH-LTC",
                            "Strong Correlation",
                            "Mean reversion of price imbalances",
                        ],
                        [
                            "Momentum",
                            "LINK, XRP, ADA",
                            "Trend Reactivity",
                            "Strong breakout follow-through",
                        ],
                        [
                            "Sentiment",
                            "Meme Coins, Viral Alts",
                            "Social Media Engagement",
                            "Price is community-driven",
                        ],
                        [
                            "Manipulation Detection",
                            "DOGE, PEPE, New Listings",
                            "Defensive Tool",
                            "82.8% of meme coins show manipulation",
                        ],
                    ],
                },
            },
        }

    except Exception as e:
        logger.error(f"Error in multi-symbol analysis: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/classification/{symbol}")
async def classify_asset(symbol: str):
    """Quick asset classification without full strategy analysis"""
    try:
        ticker = binance_ws.get_ticker(symbol)

        if not ticker:
            binance_ws.subscribed_symbols = {
                binance_ws._normalize_symbol(s) for s in binance_ws.default_symbols
            }
            await binance_ws._fetch_initial_tickers()
            ticker = binance_ws.get_ticker(symbol)

        if not ticker:
            raise HTTPException(status_code=404, detail=f"No data for {symbol}")

        spread_pct = 0.0
        if ticker.bid_price > 0 and ticker.ask_price > 0:
            spread_pct = ((ticker.ask_price - ticker.bid_price) / ticker.price) * 100

        tier = strategy_selector.classify_asset(
            symbol, ticker.quote_volume_24h, spread_pct, abs(ticker.change_24h_percent)
        )

        formatted = binance_ws.format_symbol(binance_ws._normalize_symbol(symbol))

        return {
            "status": "success",
            "data": {
                "symbol": formatted,
                "tier": tier.value,
                "price": ticker.price,
                "spread_pct": round(spread_pct, 4),
                "volume_24h_usd": round(ticker.quote_volume_24h, 2),
                "change_24h_pct": round(ticker.change_24h_percent, 2),
                "timestamp": datetime.now().isoformat(),
            },
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
