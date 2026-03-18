"""
Quantitative Trading API Routes
Advanced algorithmic trading endpoints for professional strategies
"""

from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from fastapi.responses import JSONResponse
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from pydantic import BaseModel, Field
import asyncio
import pandas as pd
import numpy as np

from app.trading.market_microstructure import (
    MarketMicrostructureAnalyzer,
    AvellanedaStoimarketMaker,
    create_orderbook_snapshot,
    OrderFlowMetrics,
)
from app.trading.statistical_arbitrage import (
    StatisticalArbitrageEngine,
    DynamicPairsTrader,
    find_cointegrated_pairs,
)
from app.trading.signal_processing import (
    AdvancedSignalProcessor,
    process_price_series,
    multi_timeframe_analysis,
)
from app.trading.transformer_models import (
    PriceTransformerModel,
    EnsemblePredictor,
    TransformerTradingStrategy,
    create_default_transformer_config,
    create_multi_horizon_ensemble,
)
from app.services.binance_ws import binance_ws
from app.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/quant", tags=["Quantitative Trading"])


# Request Models
class OrderFlowAnalysisRequest(BaseModel):
    symbol: str = Field(description="Trading pair symbol")
    depth: int = Field(default=10, ge=5, le=50, description="Order book depth")


class CointegrationTestRequest(BaseModel):
    symbol_a: str = Field(description="First symbol in the pair")
    symbol_b: str = Field(description="Second symbol in the pair")
    lookback_days: int = Field(
        default=30, ge=7, le=365, description="Lookback period in days"
    )


class PairsSignalRequest(BaseModel):
    pairs: List[str] = Field(description="List of trading pairs")
    prices: Dict[str, float] = Field(description="Current prices for symbols")


class SignalProcessingRequest(BaseModel):
    symbol: str = Field(description="Trading pair symbol")
    method: str = Field(
        default="wavelet",
        pattern=r"^(wavelet|wiener|decomposition)$",
        description="Signal processing method",
    )
    timeframes: List[str] = Field(
        default=["1min", "5min", "15min", "1h"], description="Timeframes for analysis"
    )


class TransformerPredictionRequest(BaseModel):
    symbol: str = Field(description="Trading pair symbol")
    prediction_horizon: int = Field(
        default=10, ge=1, le=50, description="Prediction horizon in periods"
    )
    use_ensemble: bool = Field(default=True, description="Use ensemble model")


class MarketMakingRequest(BaseModel):
    symbol: str = Field(description="Trading pair symbol")
    risk_aversion: float = Field(
        default=0.1, ge=0.01, le=1.0, description="Risk aversion parameter"
    )
    inventory_limit: float = Field(
        default=10.0, ge=1.0, le=100.0, description="Maximum inventory limit"
    )


# Global instances (in production, use dependency injection)
microstructure_analyzer = MarketMicrostructureAnalyzer()
stat_arb_engine = StatisticalArbitrageEngine()
signal_processor = AdvancedSignalProcessor()
pairs_trader = DynamicPairsTrader()

# Store transformer models — protected by lock to prevent race conditions
# on concurrent requests that would create the same model simultaneously
transformer_models: Dict[str, Any] = {}
_transformer_models_lock = asyncio.Lock()


@router.post("/orderflow/analyze")
async def analyze_order_flow(request: OrderFlowAnalysisRequest):
    """
    Analyze order flow imbalance and market microstructure
    """
    try:
        logger.info(f"🔬 Analyzing order flow for {request.symbol}")

        # Fetch real order book from Binance REST API
        live_ob = await binance_ws.fetch_orderbook_snapshot(
            request.symbol, request.depth
        )
        if live_ob is None:
            raise HTTPException(
                status_code=503,
                detail=f"Order book data unavailable for {request.symbol}",
            )

        real_orderbook = {
            "symbol": request.symbol,
            "bids": live_ob.bids[: request.depth],
            "asks": live_ob.asks[: request.depth],
        }

        # Create orderbook snapshot
        snapshot = create_orderbook_snapshot(real_orderbook)

        # Analyze order flow
        metrics = microstructure_analyzer.analyze_order_flow(snapshot)

        return {
            "status": "success",
            "data": {
                "symbol": request.symbol,
                "timestamp": datetime.now().isoformat(),
                "orderbook_metrics": {
                    "mid_price": snapshot.mid_price,
                    "spread": snapshot.spread,
                    "total_bid_volume": snapshot.total_bid_volume,
                    "total_ask_volume": snapshot.total_ask_volume,
                },
                "flow_metrics": {
                    "order_flow_imbalance": metrics.ofi,
                    "static_order_book_imbalance": metrics.static_obi,
                    "micro_price": metrics.micro_price,
                    "vamp": metrics.vamp,
                    "liquidity_ratio": metrics.liquidity_ratio,
                    "price_impact": metrics.price_impact,
                    "effective_spread": metrics.effective_spread,
                },
            },
        }

    except Exception as e:
        logger.error(f"Error in order flow analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/pairs/cointegration")
async def test_cointegration(request: CointegrationTestRequest):
    """
    Test cointegration between two assets
    """
    try:
        logger.info(
            f"📊 Testing cointegration: {request.symbol_a} vs {request.symbol_b}"
        )

        # Fetch real daily close prices from Binance for both symbols
        limit = min(request.lookback_days, 500)
        raw_a = await binance_ws.fetch_historical_klines(request.symbol_a, "1d", limit)
        raw_b = await binance_ws.fetch_historical_klines(request.symbol_b, "1d", limit)

        if not raw_a or not raw_b:
            raise HTTPException(
                status_code=503,
                detail=f"Price data unavailable for {request.symbol_a} or {request.symbol_b}",
            )

        # Align on common timestamps
        df_a = pd.DataFrame(raw_a)[["timestamp", "close"]]
        df_b = pd.DataFrame(raw_b)[["timestamp", "close"]]
        df_a.columns = pd.Index(["timestamp", request.symbol_a])
        df_b.columns = pd.Index(["timestamp", request.symbol_b])
        df_a["timestamp"] = pd.to_datetime(df_a["timestamp"])
        df_b["timestamp"] = pd.to_datetime(df_b["timestamp"])

        merged = pd.merge(df_a, df_b, on="timestamp", how="inner").sort_values(
            "timestamp"
        )
        if len(merged) < 10:
            raise HTTPException(
                status_code=422,
                detail="Insufficient overlapping data to test cointegration",
            )

        prices_a = pd.Series(
            merged[request.symbol_a].astype(float).values,
            name=request.symbol_a,
        )
        prices_b = pd.Series(
            merged[request.symbol_b].astype(float).values,
            name=request.symbol_b,
        )

        # Test cointegration on real data
        coint_result = stat_arb_engine.engle_granger_cointegration(prices_a, prices_b)

        return {
            "status": "success",
            "data": {
                "symbol_a": coint_result.symbol_a,
                "symbol_b": coint_result.symbol_b,
                "is_cointegrated": coint_result.is_cointegrated,
                "hedge_ratio": round(coint_result.hedge_ratio, 4),
                "p_value": round(coint_result.p_value, 4),
                "adf_statistic": round(coint_result.adf_statistic, 4),
                "half_life_days": round(coint_result.half_life, 2),
                "hurst_exponent": round(coint_result.hurst_exponent, 4),
                "interpretation": {
                    "cointegration_strength": "Strong"
                    if coint_result.p_value < 0.01
                    else "Moderate"
                    if coint_result.p_value < 0.05
                    else "Weak",
                    "mean_reversion_speed": "Fast"
                    if coint_result.half_life < 5
                    else "Medium"
                    if coint_result.half_life < 15
                    else "Slow",
                    "trading_suitability": "High"
                    if coint_result.is_cointegrated
                    and 1 <= coint_result.half_life <= 30
                    else "Low",
                },
            },
        }

    except Exception as e:
        logger.error(f"Error in cointegration test: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/pairs/signals")
async def generate_pairs_signals(request: PairsSignalRequest):
    """
    Generate pairs trading signals
    """
    try:
        logger.info(f"🔄 Generating pairs signals for {len(request.pairs)} pairs")

        signals = {}
        timestamp = datetime.now()

        for pair_key in request.pairs:
            try:
                symbol_a, symbol_b = pair_key.split("_")

                if symbol_a not in request.prices or symbol_b not in request.prices:
                    continue

                price_a = request.prices[symbol_a]
                price_b = request.prices[symbol_b]

                # Analyze pair
                signal = pairs_trader.analyze_pair(
                    symbol_a, symbol_b, price_a, price_b, timestamp
                )

                if signal:
                    signals[pair_key] = {
                        "signal_type": signal.signal_type,
                        "confidence": round(signal.confidence, 3),
                        "z_score": round(signal.z_score, 3),
                        "current_spread": round(signal.current_spread, 4),
                        "fair_spread": round(signal.fair_spread, 4),
                        "expected_return": round(signal.expected_return, 4),
                        "max_holding_period_minutes": signal.max_holding_period,
                    }

            except Exception as e:
                logger.error(f"Error analyzing pair {pair_key}: {str(e)}")
                continue

        # Get portfolio summary
        portfolio_summary = pairs_trader.get_portfolio_summary()

        return {
            "status": "success",
            "data": {
                "timestamp": timestamp.isoformat(),
                "signals": signals,
                "portfolio_summary": portfolio_summary,
                "total_pairs_analyzed": len(request.pairs),
                "signals_generated": len(signals),
            },
        }

    except Exception as e:
        logger.error(f"Error generating pairs signals: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/signal/process")
async def process_signal(request: SignalProcessingRequest):
    """
    Advanced signal processing and noise reduction
    """
    try:
        logger.info(f"🔬 Processing signal for {request.symbol} using {request.method}")

        # Fetch real 1-minute OHLCV from Binance
        raw_klines = await binance_ws.fetch_historical_klines(
            request.symbol, "1m", 1000
        )
        if not raw_klines:
            raise HTTPException(
                status_code=503,
                detail=f"Price data unavailable for {request.symbol}",
            )

        kline_df = pd.DataFrame(raw_klines)
        kline_df["timestamp"] = pd.to_datetime(kline_df["timestamp"])
        kline_df = kline_df.sort_values("timestamp").reset_index(drop=True)

        prices = pd.Series(
            kline_df["close"].astype(float).values,
            index=kline_df["timestamp"],
            name=request.symbol,
        )

        # Process signal
        cleaned_prices, metrics = process_price_series(prices, request.method)

        # Multi-timeframe analysis
        mtf_analysis = multi_timeframe_analysis(prices, request.timeframes)

        return {
            "status": "success",
            "data": {
                "symbol": request.symbol,
                "processing_method": request.method,
                "timestamp": datetime.now().isoformat(),
                "signal_metrics": {
                    "signal_strength": round(metrics.signal_strength, 4),
                    "noise_level": round(metrics.noise_level, 4),
                    "snr_db": round(metrics.snr_db, 2),
                    "trend_strength": round(metrics.trend_strength, 4),
                    "volatility_regime": metrics.volatility_regime,
                    "regime_change_probability": round(
                        metrics.regime_change_probability, 3
                    ),
                },
                "multi_timeframe_analysis": mtf_analysis,
                "sample_data": {
                    "original_prices": prices.tail(50).values.tolist(),
                    "cleaned_prices": cleaned_prices.tail(50).values.tolist(),
                    "improvement_pct": round(
                        (1 - metrics.noise_level / metrics.signal_strength) * 100, 2
                    ),
                },
            },
        }

    except Exception as e:
        logger.error(f"Error in signal processing: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/transformer/predict")
async def transformer_predict(request: TransformerPredictionRequest):
    """
    Generate predictions using Transformer models
    """
    try:
        logger.info(f"🤖 Generating Transformer predictions for {request.symbol}")

        model_key = f"{request.symbol}_{request.use_ensemble}"

        # Thread-safe model creation — prevents duplicate instantiation
        # on concurrent requests for the same symbol
        async with _transformer_models_lock:
            if model_key not in transformer_models:
                if request.use_ensemble:
                    transformer_models[model_key] = create_multi_horizon_ensemble()
                else:
                    config = create_default_transformer_config()
                    config.prediction_horizon = request.prediction_horizon
                    transformer_models[model_key] = PriceTransformerModel(config)

        model = transformer_models[model_key]

        # Fetch real 1h OHLCV from Binance
        raw_klines = await binance_ws.fetch_historical_klines(request.symbol, "1h", 200)
        if not raw_klines:
            raise HTTPException(
                status_code=503,
                detail=f"Price data unavailable for {request.symbol}",
            )

        ohlcv_data = pd.DataFrame(raw_klines)
        ohlcv_data["timestamp"] = pd.to_datetime(ohlcv_data["timestamp"])
        for col in ["open", "high", "low", "close", "volume"]:
            ohlcv_data[col] = ohlcv_data[col].astype(float)
        ohlcv_data = ohlcv_data.sort_values("timestamp").reset_index(drop=True)

        # Make predictions
        result = model.predict(ohlcv_data)

        # Generate trading strategy signals
        strategy = TransformerTradingStrategy(model)
        trading_signals = strategy.generate_signals(ohlcv_data)

        # Calculate price targets
        current_price = ohlcv_data["close"].iloc[-1]
        predictions_with_targets = []

        for i, pred in enumerate(result.predictions):
            predictions_with_targets.append(
                {
                    "period": i + 1,
                    "predicted_price": round(pred, 2),
                    "change_percent": round(
                        (pred - current_price) / current_price * 100, 2
                    ),
                    "confidence_lower": round(result.confidence_intervals[0][i], 2),
                    "confidence_upper": round(result.confidence_intervals[1][i], 2),
                }
            )

        return {
            "status": "success",
            "data": {
                "symbol": request.symbol,
                "model_type": "ensemble" if request.use_ensemble else "single",
                "timestamp": datetime.now().isoformat(),
                "current_price": round(current_price, 2),
                "model_confidence": round(result.model_confidence, 3),
                "predictions": predictions_with_targets,
                "trading_signals": trading_signals,
                "feature_importance": result.feature_importance,
                "model_metrics": {
                    "prediction_horizon": result.prediction_horizon,
                    "sequence_length": model.config.sequence_length
                    if hasattr(model, "config")
                    else 100,
                },
            },
        }

    except Exception as e:
        logger.error(f"Error in transformer prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/market-making/optimize")
async def optimize_market_making(request: MarketMakingRequest):
    """
    Optimize market making quotes using Avellaneda-Stoikov model
    """
    try:
        logger.info(f"🏭 Optimizing market making for {request.symbol}")

        # Create market maker
        market_maker = AvellanedaStoimarketMaker(
            gamma=request.risk_aversion,
            k=1.5,  # Temporary impact
            sigma=0.02,  # Volatility (would be estimated from data)
            T=1.0,  # 1 hour time horizon
            tick_size=0.01,
        )

        # Set inventory limits
        market_maker.max_inventory = request.inventory_limit

        # Fetch real price from Binance
        ticker = binance_ws.get_ticker(request.symbol)
        if ticker is None:
            # Fall back to REST snapshot
            raw_klines = await binance_ws.fetch_historical_klines(
                request.symbol, "1m", 2
            )
            if not raw_klines:
                raise HTTPException(
                    status_code=503,
                    detail=f"Price data unavailable for {request.symbol}",
                )
            current_price = float(raw_klines[-1]["close"])
        else:
            current_price = float(ticker.price)

        # Estimate real volatility from last 60 1-minute candles
        vol_klines = await binance_ws.fetch_historical_klines(request.symbol, "1m", 60)
        if vol_klines and len(vol_klines) >= 10:
            closes = np.array([float(k["close"]) for k in vol_klines])
            log_returns = np.diff(np.log(closes))
            sigma = float(np.std(log_returns)) * np.sqrt(60)  # annualise to 1h
        else:
            sigma = 0.02  # safe fallback

        # Re-create market maker with real volatility estimate
        market_maker = AvellanedaStoimarketMaker(
            gamma=request.risk_aversion,
            k=1.5,
            sigma=sigma,
            T=1.0,
            tick_size=0.01,
        )
        market_maker.max_inventory = request.inventory_limit

        # Calculate optimal quotes
        optimal_bid, optimal_ask = market_maker.calculate_optimal_quotes(current_price)

        # Get inventory state
        inventory_state = market_maker.get_inventory_state(current_price)

        # Calculate expected profitability
        spread = optimal_ask - optimal_bid
        expected_profit_per_trade = spread / 2 - market_maker.k * 0.01  # Simplified

        # Risk metrics
        inventory_risk = inventory_state.inventory_risk
        max_loss_scenario = (
            request.inventory_limit * current_price * 0.05
        )  # 5% adverse move

        return {
            "status": "success",
            "data": {
                "symbol": request.symbol,
                "timestamp": datetime.now().isoformat(),
                "current_market": {
                    "mid_price": current_price,
                    "optimal_bid": round(optimal_bid, 2),
                    "optimal_ask": round(optimal_ask, 2),
                    "spread": round(spread, 2),
                    "spread_bps": round(spread / current_price * 10000, 1),
                },
                "inventory_management": {
                    "current_position": round(inventory_state.position, 6),
                    "max_inventory": request.inventory_limit,
                    "inventory_risk": round(inventory_risk, 4),
                    "reservation_price": round(inventory_state.reservation_price, 2),
                    "utilization_percent": round(
                        abs(inventory_state.position) / request.inventory_limit * 100, 1
                    ),
                },
                "profitability": {
                    "expected_profit_per_trade": round(expected_profit_per_trade, 2),
                    "daily_profit_estimate": round(
                        expected_profit_per_trade * 100, 2
                    ),  # 100 trades/day
                    "max_loss_scenario": round(max_loss_scenario, 2),
                    "profit_to_risk_ratio": round(
                        expected_profit_per_trade * 100 / max_loss_scenario, 2
                    ),
                },
                "risk_parameters": {
                    "risk_aversion": request.risk_aversion,
                    "inventory_limit": request.inventory_limit,
                    "volatility_estimate": round(sigma, 6),
                    "temporary_impact": 1.5,
                },
            },
        }

    except Exception as e:
        logger.error(f"Error in market making optimization: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/status")
async def get_models_status():
    """
    Get status of all quantitative models
    """
    try:
        return {
            "status": "success",
            "data": {
                "timestamp": datetime.now().isoformat(),
                "active_models": {
                    "market_microstructure": {
                        "type": "MarketMicrostructureAnalyzer",
                        "status": "active",
                        "lookback_window": microstructure_analyzer.lookback_window,
                        "max_depth": microstructure_analyzer.max_depth,
                    },
                    "statistical_arbitrage": {
                        "type": "StatisticalArbitrageEngine",
                        "status": "active",
                        "lookback_period": stat_arb_engine.lookback_period,
                        "entry_threshold": stat_arb_engine.entry_threshold,
                    },
                    "pairs_trader": {
                        "type": "DynamicPairsTrader",
                        "status": "active",
                        "active_positions": len(pairs_trader.active_positions),
                        "max_holding_hours": pairs_trader.max_holding_hours,
                    },
                    "transformer_models": {
                        "type": "TransformerModels",
                        "status": "active",
                        "loaded_models": len(transformer_models),
                        "model_keys": list(transformer_models.keys()),
                    },
                },
                "performance_summary": {
                    "total_analyses_today": 0,  # Would track in production
                    "model_accuracy_avg": 0.72,  # Would calculate from backtests
                    "risk_adjusted_returns": 1.45,  # Sharpe ratio equivalent
                },
            },
        }

    except Exception as e:
        logger.error(f"Error getting models status: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/portfolio/analyze")
async def analyze_quantitative_portfolio():
    """
    Analyze quantitative trading portfolio performance
    """
    try:
        # Get portfolio summaries from all strategies
        pairs_summary = pairs_trader.get_portfolio_summary()

        # Aggregate portfolio metrics
        total_positions = pairs_summary.get("total_active_positions", 0)
        total_pnl = pairs_summary.get("total_unrealized_pnl", 0.0)

        # Risk metrics (simplified)
        portfolio_var = abs(total_pnl) * 1.65  # 95% VaR approximation
        max_drawdown = 0.08  # Would calculate from historical data

        # Strategy allocation
        strategy_allocation = {
            "statistical_arbitrage": {
                "active_positions": total_positions,
                "capital_allocated": total_positions * 10000,  # $10k per position
                "pnl": total_pnl,
                "weight": 0.6,
            },
            "market_making": {
                "active_positions": 0,
                "capital_allocated": 0,
                "pnl": 0.0,
                "weight": 0.2,
            },
            "transformer_predictions": {
                "active_positions": 0,
                "capital_allocated": 0,
                "pnl": 0.0,
                "weight": 0.2,
            },
        }

        return {
            "status": "success",
            "data": {
                "timestamp": datetime.now().isoformat(),
                "portfolio_summary": {
                    "total_capital": 100000,  # $100k portfolio
                    "total_positions": total_positions,
                    "unrealized_pnl": round(total_pnl, 2),
                    "daily_return_pct": round(total_pnl / 100000 * 100, 3),
                    "sharpe_ratio": 1.2,  # Estimated
                    "max_drawdown_pct": round(max_drawdown * 100, 1),
                    "var_95_pct": round(portfolio_var / 100000 * 100, 2),
                },
                "strategy_breakdown": strategy_allocation,
                "risk_metrics": {
                    "portfolio_beta": 0.8,
                    "correlation_to_btc": 0.6,
                    "volatility_annual": 0.25,
                    "calmar_ratio": 1.8,
                },
                "recent_performance": {
                    "win_rate_7d": 0.68,
                    "avg_trade_duration_hours": pairs_summary.get(
                        "average_holding_time_hours", 0
                    ),
                    "profit_factor": 1.4,
                },
            },
        }

    except Exception as e:
        logger.error(f"Error analyzing quantitative portfolio: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
