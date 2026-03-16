"""
AMD (Accumulation, Manipulation, Distribution) Algorithm Implementation
Smart Money Concepts based trading algorithm
"""

import pandas as pd
import numpy as np
try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False
    talib = None  # type: ignore
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import asyncio
from dataclasses import dataclass
from enum import Enum

from app.core.logging import get_logger

# binance_ws injected at startup via set_binance_ws()
_binance_ws = None

def set_binance_ws(ws):
    global _binance_ws
    _binance_ws = ws

logger = get_logger(__name__)


class AMDPhase(Enum):
    """AMD cycle phases"""

    ACCUMULATION = "accumulation"
    MANIPULATION = "manipulation"
    DISTRIBUTION = "distribution"
    NONE = "none"


class SessionType(Enum):
    """Trading sessions"""

    ASIA = "asia"
    LONDON = "london"
    NEW_YORK = "new_york"
    NONE = "none"


@dataclass
class OrderBlock:
    """Order Block structure"""

    type: str  # 'bullish' or 'bearish'
    high: float
    low: float
    open_time: datetime
    close_time: datetime
    strength: int  # 1-5 scale
    tested: bool = False


@dataclass
class FairValueGap:
    """Fair Value Gap structure"""

    gap_high: float
    gap_low: float
    direction: str  # 'up' or 'down'
    timestamp: datetime
    filled: bool = False
    fill_percentage: float = 0.0


@dataclass
class LiquidityPool:
    """Liquidity Pool structure"""

    price: float
    type: str  # 'high' or 'low'
    timestamp: datetime
    swept: bool = False
    volume: float = 0.0


@dataclass
class AMDSignal:
    """AMD trading signal"""

    symbol: str
    timeframe: str
    phase: AMDPhase
    session: SessionType
    confidence: float  # 0.0 - 1.0
    entry_price: float
    stop_loss: float
    take_profit: List[float]
    direction: str  # 'long' or 'short'
    timestamp: datetime
    order_blocks: List[OrderBlock]
    fair_value_gaps: List[FairValueGap]
    liquidity_pools: List[LiquidityPool]


class AMDDetector:
    """
    AMD Algorithm Detector
    Implements Smart Money Concepts for crypto trading
    """

    def __init__(self):
        self.lookback_period = 100
        self.min_accumulation_candles = 5
        self.manipulation_threshold = 0.002  # 0.2%
        self.volume_threshold = 1.5
        self.session_timezones = {
            SessionType.ASIA: ("00:00", "08:00"),
            SessionType.LONDON: ("08:00", "16:00"),
            SessionType.NEW_YORK: ("13:00", "21:00"),
        }

    def initialize(self):
        """Initialize the AMD detector"""
        logger.info("🤖 AMD Detector initialized")

    async def analyze_symbol(
        self, symbol: str, timeframe: str = "1h"
    ) -> Dict[str, Any]:
        """
        Analyze a symbol for AMD patterns
        """
        try:
            logger.info(f"🔍 Analyzing {symbol} on {timeframe} for AMD patterns")

            # This would normally fetch real data from exchange
            # For now, we'll simulate the analysis
            ohlcv_data = await self._fetch_market_data(symbol, timeframe)

            if ohlcv_data is None or len(ohlcv_data) < self.lookback_period:
                return {"error": "Insufficient data for analysis"}

            # Detect AMD phases
            current_phase = self._detect_amd_phase(ohlcv_data)

            # Detect current trading session
            current_session = self._detect_trading_session()

            # Find order blocks
            order_blocks = self._find_order_blocks(ohlcv_data)

            # Find fair value gaps
            fair_value_gaps = self._find_fair_value_gaps(ohlcv_data)

            # Find liquidity pools
            liquidity_pools = self._find_liquidity_pools(ohlcv_data)

            # Generate trading signal if conditions are met
            signal = self._generate_signal(
                symbol,
                timeframe,
                current_phase,
                current_session,
                order_blocks,
                fair_value_gaps,
                liquidity_pools,
                ohlcv_data,
            )

            # Build per-candle phase history for chart rendering
            phase_history = self._build_phase_history(ohlcv_data)

            analysis_result = {
                "symbol": symbol,
                "timeframe": timeframe,
                "timestamp": datetime.now().isoformat(),
                "current_phase": current_phase.value if current_phase else "none",
                "current_session": current_session.value if current_session else "none",
                "order_blocks": [self._order_block_to_dict(ob) for ob in order_blocks],
                "fair_value_gaps": [self._fvg_to_dict(fvg) for fvg in fair_value_gaps],
                "liquidity_pools": [
                    self._liquidity_pool_to_dict(lp) for lp in liquidity_pools
                ],
                "phase_history": phase_history,
                "signal": self._signal_to_dict(signal) if signal else None,
                "market_structure": self._analyze_market_structure(ohlcv_data),
                "confidence_score": self._calculate_confidence_score(
                    current_phase, order_blocks, fair_value_gaps, liquidity_pools
                ),
            }

            return analysis_result

        except Exception as e:
            logger.error(f"❌ Error analyzing {symbol}: {str(e)}")
            return {"error": str(e)}

    async def _fetch_market_data(
        self, symbol: str, timeframe: str
    ) -> Optional[pd.DataFrame]:
        """Fetch real OHLCV data from Binance via binance_ws service"""
        global _binance_ws
        try:
            if _binance_ws is not None:
                # Convert BTC/USDT -> BTCUSDT
                binance_symbol = symbol.replace("/", "")
                # Map timeframe
                tf_map = {"1m":"1m","5m":"5m","15m":"15m","30m":"30m",
                          "1h":"1h","4h":"4h","1d":"1d"}
                interval = tf_map.get(timeframe, "1h")
                klines = await _binance_ws.fetch_historical_klines(
                    binance_symbol, interval, limit=300
                )
                if klines and len(klines) >= 20:
                    df = pd.DataFrame(klines)
                    df["timestamp"] = pd.to_datetime(df["timestamp"])
                    for col in ["open", "high", "low", "close", "volume"]:
                        df[col] = df[col].astype(float)
                    logger.info(f"✅ Real Binance data loaded: {len(df)} candles for {symbol}")
                    return df
        except Exception as e:
            logger.warning(f"⚠️ Real data fetch failed, falling back to simulation: {e}")

        # Fallback: simulated data
        logger.warning(f"⚠️ Using simulated data for {symbol}")
        dates = pd.date_range(
            start=datetime.now() - timedelta(days=self.lookback_period),
            end=datetime.now(),
            freq="H",
        )
        np.random.seed(int(datetime.now().timestamp()) % 1000)
        base_price = 70000
        price_changes = np.random.normal(0, 0.015, len(dates))
        prices = [base_price]
        for change in price_changes[1:]:
            prices.append(prices[-1] * (1 + change))
        data = []
        for i, date in enumerate(dates):
            o = prices[i]
            c = o * (1 + np.random.normal(0, 0.003))
            h = max(o, c) * (1 + abs(np.random.normal(0, 0.008)))
            l = min(o, c) * (1 - abs(np.random.normal(0, 0.008)))
            data.append({"timestamp": date, "open": o, "high": h, "low": l,
                          "close": c, "volume": np.random.uniform(100, 1000)})
        return pd.DataFrame(data)

    def _detect_amd_phase(self, df: pd.DataFrame) -> AMDPhase:
        """
        Detect AMD phase using dynamic, percentile-based thresholds.
        Works correctly with real BTC/USDT data where typical 1h volatility is 0.5-3%.
        """
        if len(df) < 20:
            return AMDPhase.NONE

        data = df.tail(20).copy()
        closes = data["close"].values.astype(float)
        highs  = data["high"].values.astype(float)
        lows   = data["low"].values.astype(float)
        vols   = data["volume"].values.astype(float)

        mean_price = float(np.mean(closes))
        if mean_price == 0:
            return AMDPhase.NONE

        # ── Candle ranges (high-low / close) ──────────────────────────────────
        candle_ranges = (highs - lows) / closes

        # Dynamic percentile thresholds based on this window
        p25_range = float(np.percentile(candle_ranges, 25))
        p75_range = float(np.percentile(candle_ranges, 75))
        p90_range = float(np.percentile(candle_ranges, 90))

        last_range  = float(candle_ranges[-1])
        avg_range   = float(np.mean(candle_ranges))

        # ── Volume trend ──────────────────────────────────────────────────────
        vol_short = float(np.mean(vols[-5:]))
        vol_long  = float(np.mean(vols[-15:]))
        vol_ratio = vol_short / vol_long if vol_long > 0 else 1.0

        # ── Price range over the window ───────────────────────────────────────
        window_range = (float(np.max(highs)) - float(np.min(lows))) / mean_price

        # ── Momentum (close change over last 5 candles) ───────────────────────
        momentum = (closes[-1] - closes[-5]) / closes[-5] if closes[-5] > 0 else 0.0

        # ── Price compression (std of closes / mean) ─────────────────────────
        close_std = float(np.std(closes[-10:])) / mean_price

        # ── ACCUMULATION ─────────────────────────────────────────────────────
        # Tight range, low momentum, low-medium volume
        # window_range < 2% AND close_std < 0.8% AND |momentum| < 1.5%
        if (window_range < 0.025
                and close_std < 0.008
                and abs(momentum) < 0.015
                and vol_ratio < 1.3):
            return AMDPhase.ACCUMULATION

        # ── MANIPULATION ─────────────────────────────────────────────────────
        # Last candle is a large spike above p75 range AND volume surge
        # OR sudden strong directional move after accumulation
        if (last_range > p75_range * 1.3
                and vol_ratio > 1.2):
            return AMDPhase.MANIPULATION

        # ── DISTRIBUTION ─────────────────────────────────────────────────────
        # Wide swings (volatility), volume higher than average
        # Many candles above p50 range AND volume elevated
        wide_candles = int(np.sum(candle_ranges > p25_range * 1.5))
        if (wide_candles >= 6
                and vol_ratio > 1.1
                and window_range > 0.02):
            return AMDPhase.DISTRIBUTION

        return AMDPhase.NONE

    def _build_phase_history(self, df: pd.DataFrame) -> List[Dict]:
        """
        Sliding-window AMD phase detection for every candle.
        Returns a list of {timestamp, phase, price} events — only phase-change points.
        """
        if len(df) < 25:
            return []

        window = 20
        # Step 1: collect (index, phase) for every candle
        raw: list = []
        for i in range(window, len(df)):
            window_df = df.iloc[i - window: i + 1]
            phase = self._detect_amd_phase(window_df)
            raw.append((i, phase))

        # Step 2: group consecutive same-phase runs into zones
        zones = []
        if not raw:
            return zones

        cur_phase = raw[0][1]
        zone_start = raw[0][0]

        def _ts(row) -> str:
            ts = row["timestamp"]
            return ts.isoformat() if hasattr(ts, "isoformat") else str(ts)

        def _commit(start_i: int, end_i: int, phase: "AMDPhase"):
            if phase == AMDPhase.NONE:
                return
            seg = df.iloc[start_i: end_i + 1]
            zones.append({
                "phase":      phase.value,
                "start_time": _ts(df.iloc[start_i]),
                "end_time":   _ts(df.iloc[end_i]),
                "zone_high":  float(seg["high"].max()),
                "zone_low":   float(seg["low"].min()),
                "price":      float((seg["high"].max() + seg["low"].min()) / 2),
            })

        for idx, (i, phase) in enumerate(raw[1:], start=1):
            if phase != cur_phase:
                _commit(zone_start, raw[idx - 1][0], cur_phase)
                cur_phase  = phase
                zone_start = i

        # last zone
        _commit(zone_start, raw[-1][0], cur_phase)

        return zones

    def _detect_trading_session(self) -> SessionType:
        """Detect current trading session based on UTC time"""
        current_hour = datetime.now().hour

        # Asia session: 00:00 - 08:00 UTC
        if 0 <= current_hour < 8:
            return SessionType.ASIA
        # London session: 08:00 - 16:00 UTC
        elif 8 <= current_hour < 16:
            return SessionType.LONDON
        # New York session: 13:00 - 21:00 UTC (overlaps with London)
        elif 13 <= current_hour < 21:
            return SessionType.NEW_YORK

        return SessionType.NONE

    def _find_order_blocks(self, df: pd.DataFrame) -> List[OrderBlock]:
        """Find order blocks in the data"""
        order_blocks = []

        if len(df) < 10:
            return order_blocks

        # Look for significant candles followed by strong moves
        for i in range(5, len(df) - 5):
            current_candle = df.iloc[i]

            # Check if this is a strong candle
            candle_body = abs(current_candle["close"] - current_candle["open"])
            candle_range = current_candle["high"] - current_candle["low"]

            if candle_range == 0:
                continue

            body_ratio = candle_body / candle_range

            # Strong bullish candle followed by upward movement
            if (
                current_candle["close"] > current_candle["open"]
                and body_ratio > 0.7
                and df.iloc[i + 1 : i + 6]["close"].min() > current_candle["low"]
            ):
                order_blocks.append(
                    OrderBlock(
                        type="bullish",
                        high=current_candle["high"],
                        low=current_candle["low"],
                        open_time=current_candle["timestamp"],
                        close_time=current_candle["timestamp"],
                        strength=min(5, int(body_ratio * 5) + 1),
                    )
                )

            # Strong bearish candle followed by downward movement
            elif (
                current_candle["close"] < current_candle["open"]
                and body_ratio > 0.7
                and df.iloc[i + 1 : i + 6]["close"].max() < current_candle["high"]
            ):
                order_blocks.append(
                    OrderBlock(
                        type="bearish",
                        high=current_candle["high"],
                        low=current_candle["low"],
                        open_time=current_candle["timestamp"],
                        close_time=current_candle["timestamp"],
                        strength=min(5, int(body_ratio * 5) + 1),
                    )
                )

        # Return only the most recent and strongest order blocks
        return sorted(
            order_blocks, key=lambda x: (x.strength, x.open_time), reverse=True
        )[:5]

    def _find_fair_value_gaps(self, df: pd.DataFrame) -> List[FairValueGap]:
        """Find fair value gaps in the data"""
        fvgs = []

        if len(df) < 3:
            return fvgs

        for i in range(1, len(df) - 1):
            prev_candle = df.iloc[i - 1]
            current_candle = df.iloc[i]
            next_candle = df.iloc[i + 1]

            # Upward FVG: Gap between previous high and next low
            if (
                prev_candle["high"] < next_candle["low"]
                and current_candle["close"] > current_candle["open"]
            ):
                fvgs.append(
                    FairValueGap(
                        gap_high=next_candle["low"],
                        gap_low=prev_candle["high"],
                        direction="up",
                        timestamp=current_candle["timestamp"],
                    )
                )

            # Downward FVG: Gap between previous low and next high
            elif (
                prev_candle["low"] > next_candle["high"]
                and current_candle["close"] < current_candle["open"]
            ):
                fvgs.append(
                    FairValueGap(
                        gap_high=prev_candle["low"],
                        gap_low=next_candle["high"],
                        direction="down",
                        timestamp=current_candle["timestamp"],
                    )
                )

        return fvgs[-10:]  # Return last 10 FVGs

    def _find_liquidity_pools(self, df: pd.DataFrame) -> List[LiquidityPool]:
        """Find liquidity pools (swing highs and lows)"""
        pools = []

        if len(df) < 10:
            return pools

        # Find swing highs and lows
        highs = df["high"].rolling(window=5, center=True).max()
        lows = df["low"].rolling(window=5, center=True).min()

        for i in range(5, len(df) - 5):
            # Swing high
            if df.iloc[i]["high"] == highs.iloc[i]:
                pools.append(
                    LiquidityPool(
                        price=df.iloc[i]["high"],
                        type="high",
                        timestamp=df.iloc[i]["timestamp"],
                        volume=df.iloc[i]["volume"],
                    )
                )

            # Swing low
            if df.iloc[i]["low"] == lows.iloc[i]:
                pools.append(
                    LiquidityPool(
                        price=df.iloc[i]["low"],
                        type="low",
                        timestamp=df.iloc[i]["timestamp"],
                        volume=df.iloc[i]["volume"],
                    )
                )

        # Return most recent and significant pools
        pools.sort(key=lambda x: x.timestamp, reverse=True)
        return pools[:10]

    def _generate_signal(
        self,
        symbol: str,
        timeframe: str,
        phase: AMDPhase,
        session: SessionType,
        order_blocks: List[OrderBlock],
        fvgs: List[FairValueGap],
        liquidity_pools: List[LiquidityPool],
        df: pd.DataFrame,
    ) -> Optional[AMDSignal]:
        """Generate trading signal based on AMD analysis"""

        if phase == AMDPhase.NONE or len(df) == 0:
            return None

        current_price = df.iloc[-1]["close"]

        # Look for high-probability setups
        confidence = 0.0
        entry_price = current_price
        direction = "none"

        # Bullish setup: Manipulation phase + bullish order block + unfilled FVG
        bullish_ob = [
            ob for ob in order_blocks if ob.type == "bullish" and not ob.tested
        ]
        unfilled_up_fvg = [
            fvg for fvg in fvgs if fvg.direction == "up" and not fvg.filled
        ]

        if (
            phase == AMDPhase.MANIPULATION
            and len(bullish_ob) > 0
            and len(unfilled_up_fvg) > 0
        ):
            confidence = 0.7
            direction = "long"
            entry_price = bullish_ob[0].low

        # Bearish setup: Manipulation phase + bearish order block + unfilled FVG
        bearish_ob = [
            ob for ob in order_blocks if ob.type == "bearish" and not ob.tested
        ]
        unfilled_down_fvg = [
            fvg for fvg in fvgs if fvg.direction == "down" and not fvg.filled
        ]

        if (
            phase == AMDPhase.MANIPULATION
            and len(bearish_ob) > 0
            and len(unfilled_down_fvg) > 0
        ):
            confidence = 0.7
            direction = "short"
            entry_price = bearish_ob[0].high

        # Increase confidence during optimal sessions
        if session in [SessionType.LONDON, SessionType.NEW_YORK]:
            confidence += 0.1

        if confidence < 0.5 or direction == "none":
            return None

        # Calculate stop loss and take profit
        atr = self._calculate_atr(df)

        if direction == "long":
            stop_loss = entry_price - (2 * atr)
            take_profit = [
                entry_price + (1.5 * atr),  # TP1
                entry_price + (3 * atr),  # TP2
                entry_price + (5 * atr),  # TP3
            ]
        else:
            stop_loss = entry_price + (2 * atr)
            take_profit = [
                entry_price - (1.5 * atr),  # TP1
                entry_price - (3 * atr),  # TP2
                entry_price - (5 * atr),  # TP3
            ]

        return AMDSignal(
            symbol=symbol,
            timeframe=timeframe,
            phase=phase,
            session=session,
            confidence=min(confidence, 1.0),
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            direction=direction,
            timestamp=datetime.now(),
            order_blocks=order_blocks,
            fair_value_gaps=fvgs,
            liquidity_pools=liquidity_pools,
        )

    def _analyze_market_structure(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze overall market structure"""
        if len(df) < 20:
            return {"trend": "unknown", "structure": "unclear"}

        # Calculate trend using multiple timeframes
        ma_20 = df["close"].rolling(20).mean()
        ma_50 = df["close"].rolling(50).mean()

        current_price = df.iloc[-1]["close"]

        trend = "sideways"
        if len(ma_20) > 0 and len(ma_50) > 0:
            if ma_20.iloc[-1] > ma_50.iloc[-1] and current_price > ma_20.iloc[-1]:
                trend = "bullish"
            elif ma_20.iloc[-1] < ma_50.iloc[-1] and current_price < ma_20.iloc[-1]:
                trend = "bearish"

        # Calculate structure breaks
        highs = df["high"].rolling(window=10, center=True).max()
        lows = df["low"].rolling(window=10, center=True).min()

        structure_breaks = 0
        for i in range(10, len(df) - 10):
            if df.iloc[i]["high"] == highs.iloc[i] or df.iloc[i]["low"] == lows.iloc[i]:
                structure_breaks += 1

        return {
            "trend": trend,
            "structure": "strong" if structure_breaks > 5 else "weak",
            "volatility": df["close"].rolling(20).std().iloc[-1] / current_price,
            "momentum": (current_price - ma_20.iloc[-1]) / ma_20.iloc[-1]
            if len(ma_20) > 0
            else 0,
        }

    def _calculate_confidence_score(
        self,
        phase: AMDPhase,
        order_blocks: List[OrderBlock],
        fvgs: List[FairValueGap],
        liquidity_pools: List[LiquidityPool],
    ) -> float:
        """Calculate overall confidence score"""
        score = 0.0

        # Phase scoring
        phase_scores = {
            AMDPhase.ACCUMULATION: 0.3,
            AMDPhase.MANIPULATION: 0.7,
            AMDPhase.DISTRIBUTION: 0.5,
            AMDPhase.NONE: 0.0,
        }
        score += phase_scores.get(phase, 0.0)

        # Order blocks scoring
        if order_blocks:
            avg_strength = sum(ob.strength for ob in order_blocks) / len(order_blocks)
            score += (avg_strength / 5.0) * 0.2

        # FVG scoring
        unfilled_fvgs = len([fvg for fvg in fvgs if not fvg.filled])
        score += min(unfilled_fvgs * 0.1, 0.2)

        # Liquidity pools scoring
        recent_pools = [lp for lp in liquidity_pools if not lp.swept]
        score += min(len(recent_pools) * 0.05, 0.1)

        return min(score, 1.0)

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate Average True Range"""
        if len(df) < period:
            return (df["high"] - df["low"]).mean()

        tr_list = []
        for i in range(1, len(df)):
            current = df.iloc[i]
            previous = df.iloc[i - 1]

            tr = max(
                current["high"] - current["low"],
                abs(current["high"] - previous["close"]),
                abs(current["low"] - previous["close"]),
            )
            tr_list.append(tr)

        return np.mean(tr_list[-period:])

    def _order_block_to_dict(self, ob: OrderBlock) -> Dict[str, Any]:
        """Convert OrderBlock to dictionary"""
        return {
            "type": ob.type,
            "high": ob.high,
            "low": ob.low,
            "open_time": ob.open_time.isoformat(),
            "close_time": ob.close_time.isoformat(),
            "strength": ob.strength,
            "tested": ob.tested,
        }

    def _fvg_to_dict(self, fvg: FairValueGap) -> Dict[str, Any]:
        """Convert FairValueGap to dictionary"""
        return {
            "gap_high": fvg.gap_high,
            "gap_low": fvg.gap_low,
            "direction": fvg.direction,
            "timestamp": fvg.timestamp.isoformat(),
            "filled": fvg.filled,
            "fill_percentage": fvg.fill_percentage,
        }

    def _liquidity_pool_to_dict(self, lp: LiquidityPool) -> Dict[str, Any]:
        """Convert LiquidityPool to dictionary"""
        return {
            "price": lp.price,
            "type": lp.type,
            "timestamp": lp.timestamp.isoformat(),
            "swept": lp.swept,
            "volume": lp.volume,
        }

    def _signal_to_dict(self, signal: AMDSignal) -> Dict[str, Any]:
        """Convert AMDSignal to dictionary"""
        return {
            "symbol": signal.symbol,
            "timeframe": signal.timeframe,
            "phase": signal.phase.value,
            "session": signal.session.value,
            "confidence": signal.confidence,
            "entry_price": signal.entry_price,
            "stop_loss": signal.stop_loss,
            "take_profit": signal.take_profit,
            "direction": signal.direction,
            "timestamp": signal.timestamp.isoformat(),
        }
