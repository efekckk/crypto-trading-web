"""
AMD (Accumulation, Manipulation, Distribution) Algorithm Implementation
Smart Money Concepts based trading algorithm
"""

import pandas as pd
import numpy as np
try:
    import talib  # type: ignore[import-untyped]
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False
    talib = None  # type: ignore[assignment]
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

    def _detect_accumulation_range(self, df: pd.DataFrame) -> Optional[Dict]:
        """
        PDF Rule: Accumulation = price ranging between two points, collecting
        orders on both sides. At least 8 candles in a tight range.
        Returns: { high, low, start_idx, candle_count } or None
        """
        if len(df) < 8:
            return None

        atr = self._calculate_atr(df)
        if atr == 0:
            return None

        # Scan last 60 candles for the longest tight range
        best = None
        for start in range(max(0, len(df) - 60), len(df) - 8):
            seg = df.iloc[start:]
            rng_high = float(seg["high"].max())
            rng_low  = float(seg["low"].min())
            rng_size = rng_high - rng_low

            # Accumulation range must be < 3x ATR (tight)
            if rng_size > atr * 3:
                continue

            # Must have at least 8 candles
            if len(seg) < 8:
                continue

            # Check price stayed within range (no breakout > 0.5 ATR outside)
            violations = sum(
                1 for i in range(len(seg))
                if float(seg.iloc[i]["high"]) > rng_high + atr * 0.5
                or float(seg.iloc[i]["low"])  < rng_low  - atr * 0.5
            )
            if violations > len(seg) * 0.15:  # max 15% violations
                continue

            if best is None or len(seg) > best["candle_count"]:
                best = {
                    "high":         rng_high,
                    "low":          rng_low,
                    "mid":          (rng_high + rng_low) / 2,
                    "start_idx":    start,
                    "candle_count": len(seg),
                    "atr_ratio":    rng_size / atr,
                }

        return best

    def _detect_manipulation_sweep(
        self, df: pd.DataFrame, accum: Dict
    ) -> Optional[Dict]:
        """
        PDF Rule: Manipulation = price breaks OUTSIDE the accumulation range
        sweeping retail stop losses, then RETURNS inside.
        This is the entry trigger.
        Returns: { direction, sweep_low/high, sweep_candle_idx, poi_touched }
        """
        if not accum or len(df) < 3:
            return None

        last   = df.iloc[-1]
        prev   = df.iloc[-2]
        atr    = self._calculate_atr(df)
        a_high = accum["high"]
        a_low  = accum["low"]

        # Bearish manipulation: price swept BELOW accumulation low
        # then closed back above (bull trap → LONG setup)
        if (float(prev["low"]) < a_low - atr * 0.1        # swept below
                and float(last["close"]) > a_low):         # closed back inside
            return {
                "direction":        "long",
                "sweep_level":      float(prev["low"]),
                "sweep_candle_idx": len(df) - 2,
                "accum_high":       a_high,
                "accum_low":        a_low,
            }

        # Bullish manipulation: price swept ABOVE accumulation high
        # then closed back below (bear trap → SHORT setup)
        if (float(prev["high"]) > a_high + atr * 0.1      # swept above
                and float(last["close"]) < a_high):        # closed back inside
            return {
                "direction":        "short",
                "sweep_level":      float(prev["high"]),
                "sweep_candle_idx": len(df) - 2,
                "accum_high":       a_high,
                "accum_low":        a_low,
            }

        return None

    def _find_poi_hit(
        self,
        df: pd.DataFrame,
        direction: str,
        order_blocks: List[OrderBlock],
        fvgs: List[FairValueGap],
    ) -> Optional[Dict]:
        """
        PDF Rule: Manipulation MUST sweep into a POI (Order Block / FVG / Demand Zone).
        If price touched a POI during the manipulation sweep → high confidence signal.
        """
        if len(df) == 0:
            return None

        last  = df.iloc[-1]
        prev  = df.iloc[-2] if len(df) > 1 else last
        cp    = float(last["close"])
        sweep_low  = min(float(prev["low"]),  float(last["low"]))
        sweep_high = max(float(prev["high"]), float(last["high"]))

        if direction == "long":
            # Look for bullish OB or upward FVG below current price
            for ob in order_blocks:
                if ob.type == "bullish" and not ob.tested:
                    if sweep_low <= ob.high and sweep_low >= ob.low * 0.98:
                        return {"poi_type": "OB_bullish", "poi_high": ob.high, "poi_low": ob.low, "entry": ob.high}
            for fvg in fvgs:
                if fvg.direction == "up" and not fvg.filled:
                    if sweep_low <= fvg.gap_high and sweep_low >= fvg.gap_low * 0.98:
                        return {"poi_type": "FVG_bullish", "poi_high": fvg.gap_high, "poi_low": fvg.gap_low, "entry": fvg.gap_high}
            # No POI found but sweep valid — use nearest OB
            bull_obs = sorted([ob for ob in order_blocks if ob.type == "bullish"], key=lambda o: abs((o.high+o.low)/2 - cp))
            if bull_obs:
                ob = bull_obs[0]
                return {"poi_type": "OB_bullish_nearest", "poi_high": ob.high, "poi_low": ob.low, "entry": ob.high}
        else:
            for ob in order_blocks:
                if ob.type == "bearish" and not ob.tested:
                    if sweep_high >= ob.low and sweep_high <= ob.high * 1.02:
                        return {"poi_type": "OB_bearish", "poi_high": ob.high, "poi_low": ob.low, "entry": ob.low}
            for fvg in fvgs:
                if fvg.direction == "down" and not fvg.filled:
                    if sweep_high >= fvg.gap_low and sweep_high <= fvg.gap_high * 1.02:
                        return {"poi_type": "FVG_bearish", "poi_high": fvg.gap_high, "poi_low": fvg.gap_low, "entry": fvg.gap_low}
            bear_obs = sorted([ob for ob in order_blocks if ob.type == "bearish"], key=lambda o: abs((o.high+o.low)/2 - cp))
            if bear_obs:
                ob = bear_obs[0]
                return {"poi_type": "OB_bearish_nearest", "poi_high": ob.high, "poi_low": ob.low, "entry": ob.low}

        return None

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
        """
        PDF-accurate AMD signal generation:
        Accumulation (range) → Manipulation (sweep of stops into POI) → Entry Signal
        Distribution = profit target zone
        """
        if len(df) < 20:
            return None

        atr = self._calculate_atr(df)
        if atr == 0:
            return None

        cp = float(df.iloc[-1]["close"])

        # ── Step 1: Detect Accumulation range ────────────────────────────────
        accum = self._detect_accumulation_range(df)

        # ── Step 2: Detect Manipulation sweep ────────────────────────────────
        sweep = self._detect_manipulation_sweep(df, accum) if accum else None

        # ── Step 3: Find POI that was touched ────────────────────────────────
        poi = self._find_poi_hit(df, sweep["direction"], order_blocks, fvgs) if sweep else None

        # If full AMD pattern found → highest confidence
        if accum and sweep and poi:
            direction  = sweep["direction"]
            entry      = poi["entry"]
            confidence = 0.85

            if session in [SessionType.LONDON, SessionType.NEW_YORK]:
                confidence += 0.1

            # TP target: opposite side of accumulation range for TP1
            # PDF: distribute into opposite POI / HTF liquidity
            if direction == "long":
                sl      = poi["poi_low"] - atr * 0.5
                sl_dist = entry - sl
                tp1     = accum["high"] + sl_dist * 0.5   # above accum high
                tp2     = accum["high"] + sl_dist * 1.5
                tp3     = accum["high"] + sl_dist * 3.0
            else:
                sl      = poi["poi_high"] + atr * 0.5
                sl_dist = sl - entry
                tp1     = accum["low"]  - sl_dist * 0.5
                tp2     = accum["low"]  - sl_dist * 1.5
                tp3     = accum["low"]  - sl_dist * 3.0

        # ── Fallback: partial pattern (sweep detected, no confirmed POI) ─────
        elif sweep:
            direction  = sweep["direction"]
            confidence = 0.60
            if session in [SessionType.LONDON, SessionType.NEW_YORK]:
                confidence += 0.1

            if direction == "long":
                obs_bull = [o for o in order_blocks if o.type == "bullish"]
                entry    = float(obs_bull[0].high) if obs_bull else cp
                sl       = entry - atr * 1.5
                sl_dist  = entry - sl
                tp1      = entry + sl_dist * 1.5
                tp2      = entry + sl_dist * 3.0
                tp3      = entry + sl_dist * 5.0
            else:
                obs_bear = [o for o in order_blocks if o.type == "bearish"]
                entry    = float(obs_bear[0].low) if obs_bear else cp
                sl       = entry + atr * 1.5
                sl_dist  = sl - entry
                tp1      = entry - sl_dist * 1.5
                tp2      = entry - sl_dist * 3.0
                tp3      = entry - sl_dist * 5.0

        # ── Fallback 2: Accumulation range + nearest OB ──────────────────────
        # Picks the single closest OB (bull or bear) within 2×ATR
        elif accum:
            # All untested OBs sorted by distance to current price
            all_obs = sorted(
                [o for o in order_blocks if not o.tested],
                key=lambda o: abs((o.high + o.low) / 2 - cp)
            )
            nearest = next(
                (o for o in all_obs if abs((o.high + o.low) / 2 - cp) <= atr * 2),
                None
            )
            if nearest is None:
                return None

            ob_mid = (nearest.high + nearest.low) / 2
            if nearest.type == "bullish":
                direction  = "long"
                entry      = float(nearest.high)
                sl         = float(nearest.low) - atr * 0.5
                sl_dist    = entry - sl
                tp1        = entry + sl_dist * 1.5
                tp2        = entry + sl_dist * 3.0
                tp3        = entry + sl_dist * 5.0
                confidence = 0.52
            else:  # bearish
                direction  = "short"
                entry      = float(nearest.low)
                sl         = float(nearest.high) + atr * 0.5
                sl_dist    = sl - entry
                tp1        = entry - sl_dist * 1.5
                tp2        = entry - sl_dist * 3.0
                tp3        = entry - sl_dist * 5.0
                confidence = 0.52

        # ── Fallback 3: Phase-based (legacy) ─────────────────────────────────
        elif phase in [AMDPhase.ACCUMULATION, AMDPhase.MANIPULATION]:
            bull_obs = [o for o in order_blocks if o.type == "bullish" and not o.tested]
            bear_obs = [o for o in order_blocks if o.type == "bearish" and not o.tested]

            if bull_obs and cp <= float(bull_obs[0].high) * 1.02:
                direction  = "long"
                entry      = float(bull_obs[0].high)
                sl         = float(bull_obs[0].low) - atr * 0.5
                sl_dist    = entry - sl
                tp1, tp2, tp3 = entry+sl_dist*1.5, entry+sl_dist*3, entry+sl_dist*5
                confidence = 0.55
            elif bear_obs and cp >= float(bear_obs[0].low) * 0.98:
                direction  = "short"
                entry      = float(bear_obs[0].low)
                sl         = float(bear_obs[0].high) + atr * 0.5
                sl_dist    = sl - entry
                tp1, tp2, tp3 = entry-sl_dist*1.5, entry-sl_dist*3, entry-sl_dist*5
                confidence = 0.55
            else:
                return None
        else:
            return None

        if confidence < 0.5:
            return None

        # Build signal metadata
        sources = []
        if accum:  sources.append(f"Accumulation range ({accum['candle_count']}c, ATR ratio {accum['atr_ratio']:.2f}x)")
        if sweep:  sources.append(f"Manipulation sweep @ {sweep['sweep_level']:.2f}")
        if poi:    sources.append(f"POI touched: {poi['poi_type']}")
        if not sweep and not poi:
            sources.append(f"OB proximity signal (conf {confidence:.2f})")
        if session in [SessionType.LONDON, SessionType.NEW_YORK]:
            sources.append(f"Session boost: {session.value}")

        return AMDSignal(
            symbol=symbol,
            timeframe=timeframe,
            phase=phase,
            session=session,
            confidence=min(confidence, 1.0),
            entry_price=entry,
            stop_loss=sl,
            take_profit=[tp1, tp2, tp3],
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
            ma20_last = float(ma_20.iloc[-1])  # type: ignore[arg-type]
            ma50_last = float(ma_50.iloc[-1])  # type: ignore[arg-type]
            if ma20_last > ma50_last and float(current_price) > ma20_last:
                trend = "bullish"
            elif ma20_last < ma50_last and float(current_price) < ma20_last:
                trend = "bearish"

        # Calculate structure breaks
        highs = df["high"].rolling(window=10, center=True).max()
        lows = df["low"].rolling(window=10, center=True).min()

        structure_breaks = 0
        for i in range(10, len(df) - 10):
            if df.iloc[i]["high"] == highs.iloc[i] or df.iloc[i]["low"] == lows.iloc[i]:
                structure_breaks += 1

        volatility = float(df["close"].rolling(20).std().iloc[-1]) / float(current_price)  # type: ignore[arg-type]
        momentum   = float((float(current_price) - float(ma_20.iloc[-1])) / float(ma_20.iloc[-1])) if len(ma_20) > 0 else 0.0  # type: ignore[arg-type]
        return {
            "trend":     trend,
            "structure": "strong" if structure_breaks > 5 else "weak",
            "volatility": volatility,
            "momentum":   momentum,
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

        return float(np.mean(tr_list[-period:]))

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
