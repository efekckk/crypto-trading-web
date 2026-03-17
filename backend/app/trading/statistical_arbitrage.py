"""
Statistical Arbitrage Module
Advanced cointegration analysis, Kalman filtering, and pairs trading strategies

Real-data wrapper:
  analyze_stat_arb_live(symbol_a, symbol_b, binance_ws, interval, limit)
  → fetches real klines, runs Engle-Granger + Kalman, returns full JSON
"""

import asyncio
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

from app.core.logging import get_logger

logger = get_logger(__name__)

# Cached Kalman filters per pair so they accumulate state across calls
_kalman_cache: Dict[str, "KalmanPairsFilter"] = {}
_pairs_trader_instance: Optional["DynamicPairsTrader"] = None


def _get_pairs_trader() -> "DynamicPairsTrader":
    global _pairs_trader_instance
    if _pairs_trader_instance is None:
        _pairs_trader_instance = DynamicPairsTrader()
    return _pairs_trader_instance


@dataclass
class CointegrationResult:
    """Cointegration test results"""

    symbol_a: str
    symbol_b: str
    hedge_ratio: float
    p_value: float
    critical_value: float
    is_cointegrated: bool
    adf_statistic: float
    half_life: float  # Mean reversion speed
    hurst_exponent: float


@dataclass
class KalmanState:
    """Kalman filter state"""

    hedge_ratio: float
    hedge_ratio_variance: float
    spread_mean: float
    spread_variance: float
    kalman_gain: float


@dataclass
class SpreadSignal:
    """Spread trading signal"""

    symbol_pair: str
    timestamp: datetime
    current_spread: float
    fair_spread: float
    z_score: float
    signal_type: str  # 'LONG_A_SHORT_B', 'SHORT_A_LONG_B', 'CLOSE', 'HOLD'
    confidence: float
    expected_return: float
    max_holding_period: int  # in minutes


@dataclass
class PairPosition:
    """Pairs trading position"""

    symbol_a: str
    symbol_b: str
    hedge_ratio: float
    position_a: float  # positive = long, negative = short
    position_b: float
    entry_spread: float
    entry_time: datetime
    unrealized_pnl: float
    current_spread: float


class StatisticalArbitrageEngine:
    """
    Advanced Statistical Arbitrage Engine
    Implements cointegration analysis, Kalman filtering, and dynamic pairs trading
    """

    def __init__(
        self,
        lookback_period: int = 252,  # Trading days for analysis
        min_half_life: int = 1,  # Minimum mean reversion half-life (days)
        max_half_life: int = 30,  # Maximum mean reversion half-life (days)
        entry_threshold: float = 2.0,  # Z-score threshold for entry
        exit_threshold: float = 0.5,  # Z-score threshold for exit
        stop_loss_threshold: float = 3.5,  # Z-score for stop loss
    ):
        self.lookback_period = lookback_period
        self.min_half_life = min_half_life
        self.max_half_life = max_half_life
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.stop_loss_threshold = stop_loss_threshold

        # Kalman filter parameters
        self.delta = 1e-4  # Transition variance
        self.ve = 1e-3  # Observation variance

        # Active positions and pairs
        self.active_pairs: Dict[str, KalmanState] = {}
        self.active_positions: Dict[str, PairPosition] = {}

        logger.info("📊 Statistical Arbitrage Engine initialized")

    def engle_granger_cointegration(
        self, price_a: pd.Series, price_b: pd.Series, log_prices: bool = True
    ) -> CointegrationResult:
        """
        Perform Engle-Granger cointegration test
        """
        try:
            if log_prices:
                y = np.log(price_a).dropna()
                x = np.log(price_b).dropna()
            else:
                y = price_a.dropna()
                x = price_b.dropna()

            # Align series
            common_index = y.index.intersection(x.index)
            if len(common_index) < 30:
                raise ValueError("Insufficient overlapping data")

            y = y[common_index]
            x = x[common_index]

            # Step 1: OLS regression to find hedge ratio
            x_with_const = np.column_stack([np.ones(len(x)), x])
            coeffs = np.linalg.lstsq(x_with_const, y, rcond=None)[0]
            hedge_ratio = coeffs[1]

            # Step 2: Calculate residuals (spread)
            spread = y - coeffs[0] - hedge_ratio * x

            # Step 3: ADF test on residuals
            adf_result = self._augmented_dickey_fuller(spread)

            # Calculate half-life of mean reversion
            half_life = self._calculate_half_life(spread)

            # Calculate Hurst exponent
            hurst = self._calculate_hurst_exponent(spread)

            # Determine if cointegrated
            critical_value = -3.34  # 5% critical value for cointegration
            is_cointegrated = (
                adf_result["adf_stat"] < critical_value
                and adf_result["p_value"] < 0.05
                and self.min_half_life <= half_life <= self.max_half_life
                and hurst < 0.5  # Mean reverting
            )

            return CointegrationResult(
                symbol_a=getattr(price_a, "name", "A"),
                symbol_b=getattr(price_b, "name", "B"),
                hedge_ratio=hedge_ratio,
                p_value=adf_result["p_value"],
                critical_value=critical_value,
                is_cointegrated=is_cointegrated,
                adf_statistic=adf_result["adf_stat"],
                half_life=half_life,
                hurst_exponent=hurst,
            )

        except Exception as e:
            logger.error(f"Error in cointegration test: {str(e)}")
            raise

    def _augmented_dickey_fuller(self, series: pd.Series) -> Dict[str, float]:
        """
        Simplified ADF test implementation
        """
        try:
            y = series.values
            n = len(y)

            # First difference
            dy = np.diff(y)
            y_lag = y[:-1]

            # Create lagged differences (using 1 lag for simplicity)
            if n > 3:
                dy_lag = dy[:-1]
                y_lag = y_lag[1:]
                dy = dy[1:]

                # Regression: Δy_t = α + βy_{t-1} + γΔy_{t-1} + ε_t
                X = np.column_stack([np.ones(len(y_lag)), y_lag, dy_lag])
            else:
                # Simple case: Δy_t = α + βy_{t-1} + ε_t
                X = np.column_stack([np.ones(len(y_lag)), y_lag])

            # OLS regression
            coeffs = np.linalg.lstsq(X, dy, rcond=None)[0]
            residuals = dy - X @ coeffs

            # Calculate t-statistic for β coefficient
            mse = np.sum(residuals**2) / (len(residuals) - len(coeffs))
            var_coeff = mse * np.linalg.inv(X.T @ X)
            se_beta = np.sqrt(var_coeff[1, 1])

            adf_stat = coeffs[1] / se_beta

            # Approximate p-value (simplified)
            if adf_stat < -3.5:
                p_value = 0.01
            elif adf_stat < -3.0:
                p_value = 0.03
            elif adf_stat < -2.5:
                p_value = 0.08
            else:
                p_value = 0.15

            return {"adf_stat": adf_stat, "p_value": p_value}

        except Exception as e:
            logger.error(f"Error in ADF test: {str(e)}")
            return {"adf_stat": 0, "p_value": 1}

    def _calculate_half_life(self, spread: pd.Series) -> float:
        """
        Calculate half-life of mean reversion using Ornstein-Uhlenbeck process
        """
        try:
            # Fit AR(1) model: spread_t = α + β*spread_{t-1} + ε_t
            y = spread[1:].values
            x = spread[:-1].values

            # Add constant term
            X = np.column_stack([np.ones(len(x)), x])
            coeffs = np.linalg.lstsq(X, y, rcond=None)[0]

            # Half-life = -ln(2) / ln(β)
            beta = coeffs[1]
            if beta >= 1 or beta <= 0:
                return float("inf")

            half_life = -np.log(2) / np.log(beta)
            return max(half_life, 0.1)  # Minimum half-life of 0.1 days

        except Exception as e:
            logger.error(f"Error calculating half-life: {str(e)}")
            return float("inf")

    def _calculate_hurst_exponent(self, series: pd.Series, max_lag: int = 20) -> float:
        """
        Calculate Hurst exponent using R/S analysis
        H < 0.5: Anti-persistent (mean reverting)
        H = 0.5: Random walk
        H > 0.5: Persistent (trending)
        """
        try:
            data = series.values
            n = len(data)

            if n < max_lag * 2:
                max_lag = n // 2

            lags = range(2, max_lag + 1)
            rs_values = []

            for lag in lags:
                # Split data into subseries of length 'lag'
                subseries = [data[i : i + lag] for i in range(0, n - lag + 1, lag)]

                rs_list = []
                for sub in subseries:
                    if len(sub) == lag:
                        # Mean of subseries
                        mean_sub = np.mean(sub)

                        # Cumulative deviations from mean
                        deviations = np.cumsum(sub - mean_sub)

                        # Range and standard deviation
                        R = np.max(deviations) - np.min(deviations)
                        S = np.std(sub)

                        if S > 0:
                            rs_list.append(R / S)

                if rs_list:
                    rs_values.append(np.mean(rs_list))
                else:
                    rs_values.append(1.0)

            # Linear regression of log(R/S) vs log(lag)
            if len(rs_values) > 2:
                log_rs = np.log(rs_values)
                log_lags = np.log(lags)

                # Remove any infinite values
                valid_idx = np.isfinite(log_rs) & np.isfinite(log_lags)
                if np.sum(valid_idx) > 1:
                    hurst = np.polyfit(log_lags[valid_idx], log_rs[valid_idx], 1)[0]
                    return max(0.1, min(0.9, hurst))

            return 0.5  # Default to random walk

        except Exception as e:
            logger.error(f"Error calculating Hurst exponent: {str(e)}")
            return 0.5


class KalmanPairsFilter:
    """
    Kalman Filter for dynamic hedge ratio estimation in pairs trading
    """

    def __init__(
        self,
        delta: float = 1e-4,  # Transition variance
        ve: float = 1e-3,  # Observation variance
    ):
        self.delta = delta
        self.ve = ve

        # State variables
        self.hedge_ratio = 0.0
        self.hedge_ratio_var = 1.0
        self.spread_mean = 0.0
        self.spread_var = 1.0

        self.initialized = False

    def update(self, price_a: float, price_b: float) -> KalmanState:
        """
        Update Kalman filter with new price observation
        """
        try:
            if not self.initialized:
                # Initialize with simple ratio
                if price_b != 0:
                    self.hedge_ratio = price_a / price_b
                self.initialized = True

                return KalmanState(
                    hedge_ratio=self.hedge_ratio,
                    hedge_ratio_variance=self.hedge_ratio_var,
                    spread_mean=0.0,
                    spread_variance=1.0,
                    kalman_gain=0.0,
                )

            # Prediction step
            hedge_ratio_pred = self.hedge_ratio
            hedge_ratio_var_pred = self.hedge_ratio_var + self.delta

            # Calculate spread observation
            spread_obs = price_a - hedge_ratio_pred * price_b

            # Update step
            if price_b != 0:
                # Innovation
                innovation = spread_obs - self.spread_mean

                # Innovation variance
                innovation_var = hedge_ratio_var_pred * (price_b**2) + self.ve

                # Kalman gain
                kalman_gain = hedge_ratio_var_pred * price_b / innovation_var

                # Update hedge ratio
                self.hedge_ratio = hedge_ratio_pred + kalman_gain * innovation / price_b
                self.hedge_ratio_var = hedge_ratio_var_pred * (
                    1 - kalman_gain * price_b / innovation_var
                )

                # Update spread statistics
                self.spread_mean = 0.95 * self.spread_mean + 0.05 * spread_obs
                self.spread_var = 0.95 * self.spread_var + 0.05 * (innovation**2)
            else:
                kalman_gain = 0.0

            return KalmanState(
                hedge_ratio=self.hedge_ratio,
                hedge_ratio_variance=self.hedge_ratio_var,
                spread_mean=self.spread_mean,
                spread_variance=self.spread_var,
                kalman_gain=kalman_gain,
            )

        except Exception as e:
            logger.error(f"Error in Kalman update: {str(e)}")
            return KalmanState(
                hedge_ratio=self.hedge_ratio,
                hedge_ratio_variance=self.hedge_ratio_var,
                spread_mean=self.spread_mean,
                spread_variance=self.spread_var,
                kalman_gain=0.0,
            )


class DynamicPairsTrader:
    """
    Dynamic pairs trading with Kalman filtering and risk management
    """

    def __init__(
        self,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.5,
        stop_loss_threshold: float = 3.5,
        max_holding_hours: int = 48,
        position_size: float = 10000,  # USD
    ):
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.stop_loss_threshold = stop_loss_threshold
        self.max_holding_hours = max_holding_hours
        self.position_size = position_size

        # Kalman filters for each pair
        self.kalman_filters: Dict[str, KalmanPairsFilter] = {}

        # Position tracking
        self.active_positions: Dict[str, PairPosition] = {}

        # Spread history for Z-score calculation
        self.spread_history: Dict[str, List[float]] = {}
        self.max_history_length = 100

        logger.info("🔄 Dynamic Pairs Trader initialized")

    def analyze_pair(
        self,
        symbol_a: str,
        symbol_b: str,
        price_a: float,
        price_b: float,
        timestamp: datetime,
    ) -> Optional[SpreadSignal]:
        """
        Analyze a trading pair and generate signals
        """
        try:
            pair_key = f"{symbol_a}_{symbol_b}"

            # Initialize Kalman filter if needed
            if pair_key not in self.kalman_filters:
                self.kalman_filters[pair_key] = KalmanPairsFilter()
                self.spread_history[pair_key] = []

            # Update Kalman filter
            kalman_state = self.kalman_filters[pair_key].update(price_a, price_b)

            # Calculate current spread
            current_spread = price_a - kalman_state.hedge_ratio * price_b

            # Update spread history
            self.spread_history[pair_key].append(current_spread)
            if len(self.spread_history[pair_key]) > self.max_history_length:
                self.spread_history[pair_key].pop(0)

            # Calculate Z-score
            if len(self.spread_history[pair_key]) < 10:
                return None  # Need more history

            spread_series = np.array(self.spread_history[pair_key])
            spread_mean = np.mean(spread_series)
            spread_std = np.std(spread_series)

            if spread_std == 0:
                return None

            z_score = (current_spread - spread_mean) / spread_std

            # Generate signal
            signal_type = "HOLD"
            confidence = 0.0
            expected_return = 0.0

            # Check if we have an active position
            if pair_key in self.active_positions:
                position = self.active_positions[pair_key]

                # Exit conditions
                if (
                    abs(z_score) < self.exit_threshold
                    or abs(z_score) > self.stop_loss_threshold
                    or (timestamp - position.entry_time).total_seconds() / 3600
                    > self.max_holding_hours
                ):
                    signal_type = "CLOSE"
                    confidence = 0.8
            else:
                # Entry conditions
                if z_score > self.entry_threshold:
                    # Spread too high - short A, long B
                    signal_type = "SHORT_A_LONG_B"
                    confidence = min(0.9, abs(z_score) / self.entry_threshold)
                    expected_return = (
                        abs(z_score) * spread_std * 0.5
                    )  # Conservative estimate

                elif z_score < -self.entry_threshold:
                    # Spread too low - long A, short B
                    signal_type = "LONG_A_SHORT_B"
                    confidence = min(0.9, abs(z_score) / self.entry_threshold)
                    expected_return = abs(z_score) * spread_std * 0.5

            return SpreadSignal(
                symbol_pair=pair_key,
                timestamp=timestamp,
                current_spread=current_spread,
                fair_spread=spread_mean,
                z_score=z_score,
                signal_type=signal_type,
                confidence=confidence,
                expected_return=expected_return,
                max_holding_period=self.max_holding_hours * 60,
            )

        except Exception as e:
            logger.error(f"Error analyzing pair {symbol_a}/{symbol_b}: {str(e)}")
            return None

    def execute_signal(
        self, signal: SpreadSignal, price_a: float, price_b: float
    ) -> bool:
        """
        Execute trading signal
        """
        try:
            pair_key = signal.symbol_pair
            symbol_a, symbol_b = pair_key.split("_")

            if signal.signal_type == "CLOSE":
                if pair_key in self.active_positions:
                    position = self.active_positions[pair_key]

                    # Calculate PnL
                    current_spread = price_a - position.hedge_ratio * price_b
                    spread_change = current_spread - position.entry_spread

                    if position.position_a > 0:  # Long A, Short B
                        pnl = spread_change * abs(position.position_a) / price_a
                    else:  # Short A, Long B
                        pnl = -spread_change * abs(position.position_a) / price_a

                    position.unrealized_pnl = pnl

                    logger.info(f"💰 Closed pair position {pair_key}: PnL = ${pnl:.2f}")
                    del self.active_positions[pair_key]
                    return True

            elif signal.signal_type in ["LONG_A_SHORT_B", "SHORT_A_LONG_B"]:
                if pair_key not in self.active_positions:
                    # Calculate hedge ratio
                    kalman_state = self.kalman_filters[pair_key]
                    hedge_ratio = kalman_state.hedge_ratio

                    # Calculate position sizes
                    total_value = self.position_size

                    if signal.signal_type == "LONG_A_SHORT_B":
                        position_value_a = total_value / (
                            1 + hedge_ratio * price_b / price_a
                        )
                        position_a = position_value_a / price_a
                        position_b = -hedge_ratio * position_a
                    else:
                        position_value_a = -total_value / (
                            1 + hedge_ratio * price_b / price_a
                        )
                        position_a = position_value_a / price_a
                        position_b = -hedge_ratio * position_a

                    # Create position
                    position = PairPosition(
                        symbol_a=symbol_a,
                        symbol_b=symbol_b,
                        hedge_ratio=hedge_ratio,
                        position_a=position_a,
                        position_b=position_b,
                        entry_spread=signal.current_spread,
                        entry_time=signal.timestamp,
                        unrealized_pnl=0.0,
                        current_spread=signal.current_spread,
                    )

                    self.active_positions[pair_key] = position

                    logger.info(
                        f"📈 Opened pair position {pair_key}: {signal.signal_type}"
                    )
                    return True

            return False

        except Exception as e:
            logger.error(f"Error executing signal: {str(e)}")
            return False

    def update_positions(self, prices: Dict[str, float]) -> Dict[str, PairPosition]:
        """
        Update all active positions with current prices
        """
        updated_positions = {}

        for pair_key, position in self.active_positions.items():
            try:
                symbol_a = position.symbol_a
                symbol_b = position.symbol_b

                if symbol_a in prices and symbol_b in prices:
                    price_a = prices[symbol_a]
                    price_b = prices[symbol_b]

                    # Update spread
                    position.current_spread = price_a - position.hedge_ratio * price_b

                    # Update PnL
                    spread_change = position.current_spread - position.entry_spread

                    if position.position_a > 0:  # Long A, Short B
                        pnl = spread_change * abs(position.position_a) / price_a
                    else:  # Short A, Long B
                        pnl = -spread_change * abs(position.position_a) / price_a

                    position.unrealized_pnl = pnl

                updated_positions[pair_key] = position

            except Exception as e:
                logger.error(f"Error updating position {pair_key}: {str(e)}")

        return updated_positions

    def get_portfolio_summary(self) -> Dict[str, Any]:
        """
        Get portfolio summary statistics
        """
        try:
            total_positions = len(self.active_positions)
            total_pnl = sum(
                pos.unrealized_pnl for pos in self.active_positions.values()
            )

            avg_holding_time = 0
            if self.active_positions:
                holding_times = [
                    (datetime.now() - pos.entry_time).total_seconds() / 3600
                    for pos in self.active_positions.values()
                ]
                avg_holding_time = np.mean(holding_times)

            return {
                "total_active_positions": total_positions,
                "total_unrealized_pnl": total_pnl,
                "average_holding_time_hours": avg_holding_time,
                "position_details": {
                    pair_key: {
                        "symbols": f"{pos.symbol_a}/{pos.symbol_b}",
                        "hedge_ratio": pos.hedge_ratio,
                        "entry_spread": pos.entry_spread,
                        "current_spread": pos.current_spread,
                        "unrealized_pnl": pos.unrealized_pnl,
                        "holding_time_hours": (
                            datetime.now() - pos.entry_time
                        ).total_seconds()
                        / 3600,
                    }
                    for pair_key, pos in self.active_positions.items()
                },
            }

        except Exception as e:
            logger.error(f"Error getting portfolio summary: {str(e)}")
            return {}


# Convenience functions
def find_cointegrated_pairs(
    price_data: Dict[str, pd.Series], min_correlation: float = 0.7
) -> List[CointegrationResult]:
    """
    Find cointegrated pairs from a universe of assets
    """
    engine = StatisticalArbitrageEngine()
    results = []

    symbols = list(price_data.keys())

    for i, symbol_a in enumerate(symbols):
        for symbol_b in symbols[i + 1 :]:
            try:
                # Quick correlation filter
                corr = price_data[symbol_a].corr(price_data[symbol_b])
                if abs(corr) < min_correlation:
                    continue

                # Cointegration test
                result = engine.engle_granger_cointegration(
                    price_data[symbol_a], price_data[symbol_b]
                )

                if result.is_cointegrated:
                    results.append(result)

            except Exception as e:
                logger.error(f"Error testing {symbol_a}/{symbol_b}: {str(e)}")
                continue

    # Sort by statistical significance
    results.sort(key=lambda x: x.p_value)
    return results


# ─── Real-data async entry point ──────────────────────────────────────────────

# Well-known correlated crypto pairs to scan
DEFAULT_PAIRS = [
    ("BTCUSDT", "ETHUSDT"),
    ("ETHUSDT", "BNBUSDT"),
    ("BTCUSDT", "SOLUSDT"),
    ("ETHUSDT", "SOLUSDT"),
    ("BTCUSDT", "AVAXUSDT"),
    ("ETHUSDT", "LINKUSDT"),
    ("BTCUSDT", "DOTUSDT"),
    ("SOLUSDT", "AVAXUSDT"),
    ("BNBUSDT", "SOLUSDT"),
    ("BTCUSDT", "LTCUSDT"),
]


async def analyze_stat_arb_live(
    symbol_a: str,
    symbol_b: str,
    binance_ws,
    interval: str = "1h",
    limit: int = 200,
) -> Dict[str, Any]:
    """
    Fetch real klines for two symbols, run Engle-Granger cointegration +
    Kalman hedge-ratio estimation + live signal generation.

    Returns serialisable dict suitable for /api/v1/analysis/statarb endpoint.
    """
    sym_a = symbol_a.replace("/", "").upper()
    sym_b = symbol_b.replace("/", "").upper()
    pair_key = f"{sym_a}_{sym_b}"

    try:
        bars_a, bars_b = await asyncio.gather(
            binance_ws.fetch_historical_klines(sym_a, interval, limit),
            binance_ws.fetch_historical_klines(sym_b, interval, limit),
        )
    except Exception as exc:
        return {"error": str(exc), "pair": pair_key}

    if not bars_a or not bars_b:
        return {"error": "no_kline_data", "pair": pair_key}

    # Build close price series
    def _to_series(bars, name):
        closes = [float(b["close"]) for b in bars]
        times  = [b["timestamp"] for b in bars]
        return pd.Series(closes, index=pd.to_datetime(times), name=name)

    sa = _to_series(bars_a, sym_a)
    sb = _to_series(bars_b, sym_b)

    # Align on common timestamps
    common = sa.index.intersection(sb.index)
    if len(common) < 30:
        return {"error": "insufficient_overlap", "pair": pair_key}
    sa = sa[common]; sb = sb[common]

    # ── Cointegration ──────────────────────────────────────────────────────
    engine = StatisticalArbitrageEngine()
    try:
        coint = engine.engle_granger_cointegration(sa, sb)
    except Exception as exc:
        return {"error": f"cointegration_failed: {exc}", "pair": pair_key}

    # ── Kalman hedge ratio (running update on last N prices) ───────────────
    if pair_key not in _kalman_cache:
        _kalman_cache[pair_key] = KalmanPairsFilter()
    kf = _kalman_cache[pair_key]

    # Warm up Kalman on historical prices
    for pa, pb in zip(sa.values[-50:], sb.values[-50:]):   # type: ignore[union-attr]
        ks = kf.update(float(pa), float(pb))

    current_hedge = ks.hedge_ratio
    current_spread = float(sa.iloc[-1]) - current_hedge * float(sb.iloc[-1])

    # Z-score over last 60 bars
    spreads = np.array(sa.values[-60:], dtype=float) - current_hedge * np.array(sb.values[-60:], dtype=float)  # type: ignore[union-attr]
    z_mean  = float(np.mean(spreads))
    z_std   = float(np.std(spreads)) or 1e-9
    z_score = (current_spread - z_mean) / z_std

    # ── Signal ────────────────────────────────────────────────────────────
    pt = _get_pairs_trader()
    signal = pt.analyze_pair(sym_a, sym_b, float(sa.iloc[-1]), float(sb.iloc[-1]), datetime.now())

    signal_type = signal.signal_type if signal else "HOLD"
    confidence  = signal.confidence  if signal else 0.0

    # Cast all numpy types to Python native for JSON serialisation
    is_coint   = bool(coint.is_cointegrated)
    hedge_ols  = float(coint.hedge_ratio)
    p_val      = float(coint.p_value)
    adf_stat   = float(coint.adf_statistic)
    half_life  = float(coint.half_life)
    hurst      = float(coint.hurst_exponent)
    k_hedge    = float(current_hedge)
    k_var      = float(ks.hedge_ratio_variance)
    k_mean     = float(ks.spread_mean)
    sp_cur     = float(current_spread)
    is_trade   = bool(abs(z_score) >= 2.0 and is_coint)

    return {
        "pair":          pair_key,
        "symbol_a":      sym_a,
        "symbol_b":      sym_b,
        "timestamp":     datetime.now().isoformat(),
        "cointegration": {
            "is_cointegrated": is_coint,
            "hedge_ratio":     round(hedge_ols, 6),
            "p_value":         round(p_val, 4),
            "adf_statistic":   round(adf_stat, 4),
            "half_life_bars":  round(half_life, 2),
            "hurst_exponent":  round(hurst, 4),
            "strength":        "Strong" if p_val < 0.01 else
                               "Moderate" if p_val < 0.05 else "Weak",
        },
        "kalman": {
            "hedge_ratio":     round(k_hedge, 6),
            "hedge_ratio_var": round(k_var, 8),
            "spread_mean":     round(k_mean, 6),
        },
        "spread": {
            "current": round(sp_cur, 6),
            "mean":    round(z_mean, 6),
            "std":     round(z_std, 6),
            "z_score": round(float(z_score), 4),
        },
        "signal": {
            "type":       str(signal_type),
            "confidence": round(float(confidence), 3),
            "tradeable":  is_trade,
        },
        "prices": {
            sym_a: round(float(sa.iloc[-1]), 6),
            sym_b: round(float(sb.iloc[-1]), 6),
        },
    }


async def scan_pairs_live(
    binance_ws,
    pairs: Optional[List[Tuple[str, str]]] = None,
    interval: str = "1h",
    limit: int = 200,
) -> Dict[str, Any]:
    """Scan all default pairs and return cointegrated ones with signals."""
    pairs = pairs or DEFAULT_PAIRS
    tasks = [
        analyze_stat_arb_live(a, b, binance_ws, interval, limit)
        for a, b in pairs
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    out = []
    cointegrated = []
    for r in results:
        if isinstance(r, Exception):
            continue
        out.append(r)
        if r.get("cointegration", {}).get("is_cointegrated"):
            cointegrated.append(r)

    return {
        "timestamp":        datetime.now().isoformat(),
        "pairs_scanned":    len(pairs),
        "cointegrated":     len(cointegrated),
        "tradeable_signals": sum(1 for r in cointegrated if r.get("signal", {}).get("tradeable")),
        "results":          out,
    }
