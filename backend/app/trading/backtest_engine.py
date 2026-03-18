"""
Advanced Backtesting Engine for Crypto Trading Strategies
Supports AMD algorithm and various performance metrics
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import asyncio
from decimal import Decimal, ROUND_HALF_UP

from app.trading.amd_detector import AMDDetector, AMDSignal, AMDPhase
from app.services.binance_ws import binance_ws
from app.core.logging import get_logger

logger = get_logger(__name__)


class PositionType(Enum):
    """Position types"""

    LONG = "long"
    SHORT = "short"


class OrderStatus(Enum):
    """Order status"""

    PENDING = "pending"
    FILLED = "filled"
    CANCELLED = "cancelled"
    PARTIALLY_FILLED = "partially_filled"


@dataclass
class Position:
    """Trading position"""

    id: str
    symbol: str
    type: PositionType
    size: float
    entry_price: float
    entry_time: datetime
    stop_loss: Optional[float] = None
    take_profit: List[float] = field(default_factory=list)
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    pnl: float = 0.0
    pnl_percent: float = 0.0
    commission: float = 0.0
    status: str = "open"
    reason: str = ""
    # Signal metadata tracked from entry
    amd_phase: str = "unknown"
    signal_confidence: float = 0.0


@dataclass
class Trade:
    """Completed trade"""

    id: str
    symbol: str
    type: PositionType
    size: float
    entry_price: float
    entry_time: datetime
    exit_price: float
    exit_time: datetime
    pnl: float
    pnl_percent: float
    commission: float
    duration: timedelta
    reason: str
    amd_phase: str
    confidence: float


@dataclass
class BacktestMetrics:
    """Backtest performance metrics"""

    # Basic metrics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0

    # PnL metrics
    total_pnl: float = 0.0
    total_pnl_percent: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    profit_factor: float = 0.0

    # Risk metrics
    max_drawdown: float = 0.0
    max_drawdown_percent: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0

    # Advanced metrics
    avg_trade_duration: timedelta = field(default_factory=lambda: timedelta(hours=0))
    largest_win: float = 0.0
    largest_loss: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0

    # AMD specific metrics
    amd_accuracy_by_phase: Dict[str, float] = field(default_factory=dict)
    confidence_correlation: float = 0.0


@dataclass
class BacktestConfig:
    """Backtesting configuration"""

    initial_capital: float = 10000.0
    commission_rate: float = 0.001  # 0.1%
    slippage: float = 0.0005  # 0.05%
    max_positions: int = 5
    risk_per_trade: float = 0.02  # 2%
    position_sizing: str = "fixed_risk"  # or "fixed_amount", "kelly"


class BacktestEngine:
    """
    Professional-grade backtesting engine for crypto strategies
    """

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.amd_detector = AMDDetector()

        # Portfolio state
        self.capital = config.initial_capital
        self.available_capital = config.initial_capital
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity_curve: List[Dict[str, Any]] = []

        # Performance tracking
        self.peak_equity = config.initial_capital
        self.current_drawdown = 0.0
        self.max_drawdown = 0.0

    async def run_backtest(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        timeframe: str = "1h",
    ) -> Dict[str, Any]:
        """
        Run comprehensive backtest for AMD strategy
        """
        try:
            logger.info(
                f"🚀 Starting backtest for {symbol} from {start_date} to {end_date}"
            )

            # Fetch historical data
            df = await self._fetch_historical_data(
                symbol, start_date, end_date, timeframe
            )
            if df is None or len(df) == 0:
                raise ValueError("No historical data available")

            # Initialize
            self._reset_portfolio()

            # Process each candle
            for i in range(100, len(df)):  # Start after lookback period
                current_time = df.iloc[i]["timestamp"]
                current_data = df.iloc[max(0, i - 100) : i + 1]  # Moving window

                # Update portfolio equity
                await self._update_portfolio_equity(df.iloc[i], current_time)

                # Check for exits first
                await self._check_exits(df.iloc[i], current_time)

                # Analyze for new signals
                if len(self.positions) < self.config.max_positions:
                    signal = await self._analyze_for_signals(
                        symbol, timeframe, current_data
                    )
                    if signal and signal.confidence > 0.6:
                        await self._enter_position(signal, df.iloc[i], current_time)

                # Track progress every 100 candles
                if i % 100 == 0:
                    logger.info(
                        f"Processed {i}/{len(df)} candles, Equity: ${self.capital:.2f}"
                    )

            # Close any remaining positions
            await self._close_all_positions(df.iloc[-1], df.iloc[-1]["timestamp"])

            # Calculate final metrics
            metrics = self._calculate_metrics()

            backtest_result = {
                "symbol": symbol,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "timeframe": timeframe,
                "config": self._config_to_dict(),
                "metrics": self._metrics_to_dict(metrics),
                "trades": [self._trade_to_dict(trade) for trade in self.trades],
                "equity_curve": self.equity_curve,
                "final_capital": self.capital,
                "total_return": (self.capital - self.config.initial_capital)
                / self.config.initial_capital
                * 100,
            }

            logger.info(f"✅ Backtest completed. Final capital: ${self.capital:.2f}")
            return backtest_result

        except Exception as e:
            logger.error(f"❌ Backtest failed: {str(e)}")
            raise

    # Binance candles-per-request limit
    _BINANCE_LIMIT = 1000

    # Candles per timeframe (seconds)
    _TF_SECONDS: Dict[str, int] = {
        "1m": 60,
        "5m": 300,
        "15m": 900,
        "30m": 1800,
        "1h": 3600,
        "4h": 14400,
        "1d": 86400,
    }

    async def _fetch_historical_data(
        self, symbol: str, start_date: datetime, end_date: datetime, timeframe: str
    ) -> Optional[pd.DataFrame]:
        """
        Fetch real OHLCV data from Binance REST API for the given date range.

        Binance returns max 1000 candles per request. For longer date ranges
        we paginate automatically, advancing startTime by 1000 * tf_seconds
        on each request until end_date is covered.

        No synthetic / random data is used here.
        """
        tf_seconds = self._TF_SECONDS.get(timeframe, 3600)
        all_klines: List[Dict[str, Any]] = []

        # Binance requires timestamps in ms
        cursor_ms = int(start_date.timestamp() * 1000)
        end_ms = int(end_date.timestamp() * 1000)
        window_ms = self._BINANCE_LIMIT * tf_seconds * 1000

        logger.info(
            f"Fetching Binance klines for {symbol}/{timeframe} "
            f"from {start_date.date()} to {end_date.date()}"
        )

        page = 0
        while cursor_ms < end_ms:
            page += 1
            raw = await binance_ws.fetch_historical_klines(
                symbol, timeframe, self._BINANCE_LIMIT
            )
            # fetch_historical_klines doesn't support startTime natively in the
            # current service wrapper, so we use aiohttp directly with full params.
            raw = await self._fetch_klines_page(symbol, timeframe, cursor_ms, end_ms)

            if not raw:
                logger.warning(
                    f"Empty kline page {page} for {symbol}, stopping pagination"
                )
                break

            all_klines.extend(raw)
            logger.info(
                f"  Page {page}: fetched {len(raw)} candles (total {len(all_klines)})"
            )

            # Advance cursor past the last received candle
            last_ts_ms = int(pd.Timestamp(raw[-1]["timestamp"]).timestamp() * 1000)
            cursor_ms = last_ts_ms + tf_seconds * 1000

            # Avoid hammering the API
            await asyncio.sleep(0.1)

            if len(raw) < self._BINANCE_LIMIT:
                # Received fewer than requested — we've reached the end
                break

        if not all_klines:
            logger.error(f"No kline data fetched for {symbol}/{timeframe}")
            return None

        df = pd.DataFrame(all_klines)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

        # Filter to exact requested range and deduplicate
        mask = (df["timestamp"] >= pd.Timestamp(start_date)) & (
            df["timestamp"] <= pd.Timestamp(end_date)
        )
        df = df[mask].copy()
        df = df.drop_duplicates(subset="timestamp")  # type: ignore[call-overload]
        df = df.sort_values("timestamp").reset_index(drop=True)

        logger.info(
            f"Fetched {len(df)} candles for {symbol}/{timeframe} "
            f"({start_date.date()} → {end_date.date()})"
        )
        return df

    async def _fetch_klines_page(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int,
    ) -> List[Dict[str, Any]]:
        """
        Fetch a single page of klines from Binance REST with startTime + endTime.
        Uses aiohttp directly to pass time range parameters.
        """
        import aiohttp

        url = "https://api.binance.com/api/v3/klines"
        params = {
            "symbol": symbol.replace("/", "").upper(),
            "interval": interval,
            "startTime": start_ms,
            "endTime": min(
                end_ms,
                start_ms
                + self._BINANCE_LIMIT * self._TF_SECONDS.get(interval, 3600) * 1000,
            ),
            "limit": self._BINANCE_LIMIT,
        }
        timeout = aiohttp.ClientTimeout(total=30, connect=10)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url, params=params) as resp:
                    if resp.status != 200:
                        logger.error(f"Binance klines error: HTTP {resp.status}")
                        return []
                    raw = await resp.json()
                    return [
                        {
                            "timestamp": datetime.fromtimestamp(
                                k[0] / 1000
                            ).isoformat(),
                            "open": float(k[1]),
                            "high": float(k[2]),
                            "low": float(k[3]),
                            "close": float(k[4]),
                            "volume": float(k[5]),
                            "close_time": datetime.fromtimestamp(
                                k[6] / 1000
                            ).isoformat(),
                            "quote_volume": float(k[7]),
                            "trades": int(k[8]),
                        }
                        for k in raw
                    ]
        except Exception as e:
            logger.error(f"Error fetching klines page: {e}")
            return []

    async def _analyze_for_signals(
        self, symbol: str, timeframe: str, data: pd.DataFrame
    ) -> Optional[AMDSignal]:
        """Analyze current market for AMD signals"""
        try:
            # Use AMD detector to analyze the data
            analysis = await self.amd_detector.analyze_symbol(symbol, timeframe)

            if "signal" in analysis and analysis["signal"]:
                signal_data = analysis["signal"]

                # Create AMDSignal object
                signal = AMDSignal(
                    symbol=signal_data["symbol"],
                    timeframe=signal_data["timeframe"],
                    phase=AMDPhase(signal_data["phase"]),
                    session=signal_data.get("session", "none"),
                    confidence=signal_data["confidence"],
                    entry_price=signal_data["entry_price"],
                    stop_loss=signal_data["stop_loss"],
                    take_profit=signal_data["take_profit"],
                    direction=signal_data["direction"],
                    timestamp=datetime.fromisoformat(
                        signal_data["timestamp"].replace("Z", "+00:00")
                    ),
                    order_blocks=[],
                    fair_value_gaps=[],
                    liquidity_pools=[],
                )
                return signal

        except Exception as e:
            logger.error(f"Error analyzing signals: {str(e)}")

        return None

    async def _enter_position(
        self, signal: AMDSignal, candle: pd.Series, current_time: datetime
    ):
        """Enter a new position based on signal"""
        try:
            # Calculate position size
            position_size = self._calculate_position_size(signal)

            if position_size <= 0:
                return

            # Apply slippage
            entry_price = signal.entry_price
            if signal.direction == "long":
                entry_price *= 1 + self.config.slippage
            else:
                entry_price *= 1 - self.config.slippage

            # Calculate commission
            commission = position_size * entry_price * self.config.commission_rate

            # Check if we have enough capital
            required_capital = position_size * entry_price + commission
            if required_capital > self.available_capital:
                return

            # Create position — track AMD phase and confidence from signal
            position_id = f"{signal.symbol}_{current_time.strftime('%Y%m%d_%H%M%S')}"
            position = Position(
                id=position_id,
                symbol=signal.symbol,
                type=PositionType(signal.direction),
                size=position_size,
                entry_price=entry_price,
                entry_time=current_time,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                commission=commission,
                amd_phase=signal.phase.value,
                signal_confidence=signal.confidence,
            )

            # Update portfolio
            self.positions[position_id] = position
            self.available_capital -= required_capital

            logger.info(
                f"📈 Entered {signal.direction} position for {signal.symbol} at {entry_price:.2f}"
            )

        except Exception as e:
            logger.error(f"Error entering position: {str(e)}")

    async def _check_exits(self, candle: pd.Series, current_time: datetime):
        """Check for position exits"""
        positions_to_close = []

        for position_id, position in self.positions.items():
            current_price = candle["close"]

            # Calculate unrealized PnL
            if position.type == PositionType.LONG:
                pnl = (current_price - position.entry_price) * position.size
            else:
                pnl = (position.entry_price - current_price) * position.size

            pnl -= position.commission  # Subtract entry commission

            # Check stop loss
            if position.stop_loss:
                if (
                    position.type == PositionType.LONG
                    and current_price <= position.stop_loss
                ):
                    positions_to_close.append(
                        (position_id, position.stop_loss, "stop_loss")
                    )
                elif (
                    position.type == PositionType.SHORT
                    and current_price >= position.stop_loss
                ):
                    positions_to_close.append(
                        (position_id, position.stop_loss, "stop_loss")
                    )

            # Check take profit levels
            if position.take_profit:
                for tp in position.take_profit:
                    if position.type == PositionType.LONG and current_price >= tp:
                        positions_to_close.append((position_id, tp, "take_profit"))
                        break
                    elif position.type == PositionType.SHORT and current_price <= tp:
                        positions_to_close.append((position_id, tp, "take_profit"))
                        break

        # Close positions
        for position_id, exit_price, reason in positions_to_close:
            await self._close_position(position_id, exit_price, current_time, reason)

    async def _close_position(
        self, position_id: str, exit_price: float, exit_time: datetime, reason: str
    ):
        """Close a position"""
        try:
            position = self.positions[position_id]

            # Apply slippage on exit
            if position.type == PositionType.LONG:
                exit_price *= 1 - self.config.slippage
            else:
                exit_price *= 1 + self.config.slippage

            # Calculate final PnL
            if position.type == PositionType.LONG:
                pnl = (exit_price - position.entry_price) * position.size
            else:
                pnl = (position.entry_price - exit_price) * position.size

            # Calculate exit commission
            exit_commission = position.size * exit_price * self.config.commission_rate
            total_commission = position.commission + exit_commission

            # Final PnL after all costs
            final_pnl = pnl - total_commission
            pnl_percent = final_pnl / (position.entry_price * position.size) * 100

            # Update capital
            self.capital += final_pnl
            self.available_capital += position.size * exit_price

            # Create trade record
            trade = Trade(
                id=position_id,
                symbol=position.symbol,
                type=position.type,
                size=position.size,
                entry_price=position.entry_price,
                entry_time=position.entry_time,
                exit_price=exit_price,
                exit_time=exit_time,
                pnl=final_pnl,
                pnl_percent=pnl_percent,
                commission=total_commission,
                duration=exit_time - position.entry_time,
                reason=reason,
                amd_phase=position.amd_phase,
                confidence=position.signal_confidence,
            )

            self.trades.append(trade)
            del self.positions[position_id]

            logger.info(
                f"📉 Closed {position.type.value} position for {position.symbol} - PnL: ${final_pnl:.2f}"
            )

        except Exception as e:
            logger.error(f"Error closing position: {str(e)}")

    async def _close_all_positions(self, candle: pd.Series, current_time: datetime):
        """Close all open positions"""
        position_ids = list(self.positions.keys())
        for position_id in position_ids:
            await self._close_position(
                position_id, candle["close"], current_time, "backtest_end"
            )

    def _calculate_position_size(self, signal: AMDSignal) -> float:
        """Calculate position size based on risk management"""
        if self.config.position_sizing == "fixed_risk":
            # Risk-based position sizing
            risk_amount = self.capital * self.config.risk_per_trade

            if signal.stop_loss:
                price_diff = abs(signal.entry_price - signal.stop_loss)
                if price_diff > 0:
                    position_size = risk_amount / price_diff
                    return min(
                        position_size, self.available_capital / signal.entry_price * 0.9
                    )

            # Fallback to 10% of available capital
            return self.available_capital / signal.entry_price * 0.1

        elif self.config.position_sizing == "fixed_amount":
            # Fixed USD amount
            return 1000 / signal.entry_price

        return 0

    async def _update_portfolio_equity(self, candle: pd.Series, current_time: datetime):
        """Update portfolio equity and track drawdown"""
        # Calculate unrealized PnL from open positions
        unrealized_pnl = 0
        for position in self.positions.values():
            current_price = candle["close"]

            if position.type == PositionType.LONG:
                pnl = (current_price - position.entry_price) * position.size
            else:
                pnl = (position.entry_price - current_price) * position.size

            unrealized_pnl += pnl - position.commission

        # Total equity
        total_equity = self.capital + unrealized_pnl

        # Track peak equity and drawdown
        if total_equity > self.peak_equity:
            self.peak_equity = total_equity
            self.current_drawdown = 0
        else:
            self.current_drawdown = (self.peak_equity - total_equity) / self.peak_equity
            self.max_drawdown = max(self.max_drawdown, self.current_drawdown)

        # Record equity point
        self.equity_curve.append(
            {
                "timestamp": current_time.isoformat(),
                "equity": total_equity,
                "drawdown": self.current_drawdown,
                "unrealized_pnl": unrealized_pnl,
            }
        )

    def _calculate_metrics(self) -> BacktestMetrics:
        """Calculate comprehensive performance metrics"""
        if not self.trades:
            return BacktestMetrics()

        metrics = BacktestMetrics()

        # Basic metrics
        metrics.total_trades = len(self.trades)
        winning_trades = [t for t in self.trades if t.pnl > 0]
        losing_trades = [t for t in self.trades if t.pnl < 0]

        metrics.winning_trades = len(winning_trades)
        metrics.losing_trades = len(losing_trades)
        metrics.win_rate = (
            metrics.winning_trades / metrics.total_trades
            if metrics.total_trades > 0
            else 0
        )

        # PnL metrics
        metrics.total_pnl = sum(t.pnl for t in self.trades)
        metrics.gross_profit = sum(t.pnl for t in winning_trades)
        metrics.gross_loss = abs(sum(t.pnl for t in losing_trades))
        metrics.profit_factor = (
            metrics.gross_profit / metrics.gross_loss
            if metrics.gross_loss > 0
            else float("inf")
        )

        # Risk metrics
        metrics.max_drawdown = float(self.max_drawdown)

        # Calculate Sharpe ratio
        if len(self.equity_curve) > 1:
            returns = []
            for i in range(1, len(self.equity_curve)):
                prev_equity = self.equity_curve[i - 1]["equity"]
                curr_equity = self.equity_curve[i]["equity"]
                returns.append((curr_equity - prev_equity) / prev_equity)

            if returns:
                avg_return = float(np.mean(returns))
                std_return = float(np.std(returns))
                metrics.sharpe_ratio = (
                    avg_return / std_return if std_return > 0 else 0.0
                )

        # Trade statistics
        if winning_trades:
            metrics.largest_win = max(t.pnl for t in winning_trades)
            metrics.avg_win = float(np.mean([t.pnl for t in winning_trades]))

        if losing_trades:
            metrics.largest_loss = min(t.pnl for t in losing_trades)
            metrics.avg_loss = float(np.mean([t.pnl for t in losing_trades]))

        # Average trade duration
        durations = [t.duration.total_seconds() / 3600 for t in self.trades]
        metrics.avg_trade_duration = timedelta(hours=float(np.mean(durations)))

        return metrics

    def _reset_portfolio(self):
        """Reset portfolio to initial state"""
        self.capital = self.config.initial_capital
        self.available_capital = self.config.initial_capital
        self.positions = {}
        self.trades = []
        self.equity_curve = []
        self.peak_equity = self.config.initial_capital
        self.current_drawdown = 0
        self.max_drawdown = 0

    def _config_to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            "initial_capital": self.config.initial_capital,
            "commission_rate": self.config.commission_rate,
            "slippage": self.config.slippage,
            "max_positions": self.config.max_positions,
            "risk_per_trade": self.config.risk_per_trade,
            "position_sizing": self.config.position_sizing,
        }

    def _metrics_to_dict(self, metrics: BacktestMetrics) -> Dict[str, Any]:
        """Convert metrics to dictionary"""
        return {
            "total_trades": metrics.total_trades,
            "winning_trades": metrics.winning_trades,
            "losing_trades": metrics.losing_trades,
            "win_rate": round(metrics.win_rate * 100, 2),
            "total_pnl": round(metrics.total_pnl, 2),
            "gross_profit": round(metrics.gross_profit, 2),
            "gross_loss": round(metrics.gross_loss, 2),
            "profit_factor": round(metrics.profit_factor, 2),
            "max_drawdown": round(metrics.max_drawdown * 100, 2),
            "sharpe_ratio": round(metrics.sharpe_ratio, 2),
            "largest_win": round(metrics.largest_win, 2),
            "largest_loss": round(metrics.largest_loss, 2),
            "avg_win": round(metrics.avg_win, 2) if metrics.avg_win else 0,
            "avg_loss": round(metrics.avg_loss, 2) if metrics.avg_loss else 0,
            "avg_trade_duration_hours": round(
                metrics.avg_trade_duration.total_seconds() / 3600, 2
            ),
        }

    def _trade_to_dict(self, trade: Trade) -> Dict[str, Any]:
        """Convert trade to dictionary"""
        return {
            "id": trade.id,
            "symbol": trade.symbol,
            "type": trade.type.value,
            "size": trade.size,
            "entry_price": trade.entry_price,
            "entry_time": trade.entry_time.isoformat(),
            "exit_price": trade.exit_price,
            "exit_time": trade.exit_time.isoformat(),
            "pnl": round(trade.pnl, 2),
            "pnl_percent": round(trade.pnl_percent, 2),
            "commission": round(trade.commission, 2),
            "duration_hours": round(trade.duration.total_seconds() / 3600, 2),
            "reason": trade.reason,
            "amd_phase": trade.amd_phase,
            "confidence": trade.confidence,
        }
