"""
AMD (Accumulation, Manipulation, Distribution) Algorithm Implementation
Smart Money Concepts / ICT Power of 3 based trading algorithm

Key Concepts (per ICT documentation):
  - Accumulation : Low-volatility consolidation (Asia session builds liquidity)
  - Manipulation  : Judas Swing — false breakout of Asia range to hunt stops
  - Distribution  : Real trend move after CHoCH / MSS confirmation

Session Killzones (UTC):
  - Asia          : 01:00 – 09:00 UTC
  - London KZ     : 07:00 – 10:00 UTC  (highest manipulation probability)
  - New York KZ   : 12:00 – 15:00 UTC  (highest distribution probability)
  - Midnight Open : 00:00 UTC daily reference price

OB Definition (correct per ICT):
  - Bullish OB : Last BEARISH candle before a strong bullish impulse
  - Bearish OB : Last BULLISH candle before a strong bearish impulse

All market data is fetched from Binance REST API via binance_ws service.
No synthetic / random data is used anywhere in this module.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, cast
from datetime import datetime, timezone
import asyncio
from dataclasses import dataclass, field
from enum import Enum

from app.core.logging import get_logger
from app.services.binance_ws import binance_ws

logger = get_logger(__name__)


# ─── Enums ────────────────────────────────────────────────────────────────────


class AMDPhase(Enum):
    ACCUMULATION = "accumulation"
    MANIPULATION = "manipulation"
    DISTRIBUTION = "distribution"
    NONE = "none"


class SessionType(Enum):
    ASIA = "asia"
    LONDON = "london"
    NEW_YORK = "new_york"
    NONE = "none"


# ─── Data Classes ─────────────────────────────────────────────────────────────


@dataclass
class OrderBlock:
    type: str  # 'bullish' or 'bearish'
    high: float
    low: float
    open_time: datetime
    close_time: datetime
    strength: int  # 1–5
    tested: bool = False


@dataclass
class FairValueGap:
    gap_high: float
    gap_low: float
    direction: str  # 'up' or 'down'
    timestamp: datetime
    filled: bool = False
    fill_percentage: float = 0.0


@dataclass
class LiquidityPool:
    price: float
    type: str  # 'bsl' (buy-side) or 'ssl' (sell-side)
    timestamp: datetime
    swept: bool = False
    volume: float = 0.0


@dataclass
class AsiaRange:
    high: float
    low: float
    mid: float
    range_size: float  # high - low


@dataclass
class JudasSwing:
    direction: str  # 'up' (swept BSL) or 'down' (swept SSL)
    sweep_price: float
    sweep_time: datetime
    confirmed: bool = False  # True once price returns inside Asia range


@dataclass
class CHoCH:
    """Change of Character / Market Structure Shift"""

    direction: str  # 'bullish' or 'bearish'
    break_price: float  # The swing high/low that was broken
    timestamp: datetime


@dataclass
class PowerOf3:
    """ICT Power of 3 — OLHC (bull) or OHLC (bear) candle sequence"""

    bias: str  # 'bull' or 'bear'
    midnight_open: float
    judas_extreme: float  # Low of day (bull) or High of day (bear)
    distribution_high: float
    distribution_low: float
    detected: bool = False


@dataclass
class AMDSignal:
    symbol: str
    timeframe: str
    phase: AMDPhase
    session: SessionType
    confidence: float
    entry_price: float
    stop_loss: float
    take_profit: List[float]
    direction: str  # 'long' or 'short'
    timestamp: datetime
    order_blocks: List[OrderBlock]
    fair_value_gaps: List[FairValueGap]
    liquidity_pools: List[LiquidityPool]
    asia_range: Optional[AsiaRange] = None
    judas_swing: Optional[JudasSwing] = None
    choch: Optional[CHoCH] = None
    power_of_3: Optional[PowerOf3] = None
    midnight_open: Optional[float] = None
    notes: List[str] = field(default_factory=list)


# ─── AMD Detector ─────────────────────────────────────────────────────────────


class AMDDetector:
    """
    AMD Algorithm Detector — ICT Smart Money Concepts implementation.

    Uses real Binance market data exclusively (no synthetic data).

    Detection pipeline:
      1. Fetch real OHLCV from Binance REST via binance_ws service
      2. Identify Asia session range (Accumulation)
      3. Detect Judas Swing (Manipulation — false break of Asia range)
      4. Confirm CHoCH / MSS (Change of Character)
      5. Find Order Blocks (correct ICT definition)
      6. Find Fair Value Gaps
      7. Map Liquidity Pools (BSL / SSL)
      8. Generate signal only inside Killzone windows
    """

    # ── Killzone windows (UTC hours) ──────────────────────────────
    ASIA_START_UTC = 1  # 01:00 UTC
    ASIA_END_UTC = 9  # 09:00 UTC
    LONDON_KZ_START = 7  # 07:00 UTC
    LONDON_KZ_END = 10  # 10:00 UTC
    NY_KZ_START = 12  # 12:00 UTC
    NY_KZ_END = 15  # 15:00 UTC
    MIDNIGHT_OPEN_HOUR = 0  # 00:00 UTC

    # ── Thresholds ────────────────────────────────────────────────
    MIN_JUDAS_BREAK_PCT = 0.001  # Asia range must be broken by ≥ 0.1%
    MIN_IMPULSE_BODY_PCT = 0.55  # OB impulse candle: body / range ≥ 55%
    MIN_IMPULSE_ATR_MULT = 0.8  # OB impulse candle: body ≥ 0.8 × ATR
    MIN_FVG_SIZE_ATR = 0.08  # FVG must be ≥ 8% of ATR
    MIN_CONFIDENCE = 0.45

    def __init__(self):
        self.lookback_period = 200  # candles to fetch

    def initialize(self):
        logger.info("AMD Detector initialized (production mode — real Binance data)")

    # ── Public entry point ────────────────────────────────────────

    async def analyze_symbol(
        self, symbol: str, timeframe: str = "1h"
    ) -> Dict[str, Any]:
        """
        Full AMD analysis for a symbol using real Binance data.

        Returns a structured dict with phase, session, OBs, FVGs,
        liquidity pools, Judas Swing, CHoCH, PO3 and a trade signal
        if conditions are met inside a Killzone.
        """
        try:
            logger.info(f"Analyzing {symbol} / {timeframe} for AMD patterns")

            # ── 1. Fetch real OHLCV ───────────────────────────────
            df = await self._fetch_market_data(symbol, timeframe)
            if df is None or len(df) < 50:
                return {"error": "Insufficient market data", "symbol": symbol}

            # ── 2. Core calculations ──────────────────────────────
            atr = self._calculate_atr(df)
            current_price = df["close"].iloc[-1]
            now_utc = datetime.now(timezone.utc)

            midnight_open = self._get_midnight_open(df)
            asia_range = self._get_asia_range(df)
            current_session = self._detect_trading_session(now_utc)

            # ── 3. AMD phase detection ────────────────────────────
            judas_swing = (
                self._detect_judas_swing(df, asia_range) if asia_range else None
            )
            choch = self._detect_choch(df)
            current_phase = self._detect_amd_phase(df, asia_range, judas_swing, choch)
            power_of_3 = self._detect_power_of_3(df, midnight_open, asia_range)

            # ── 4. Market structure structures ────────────────────
            order_blocks = self._find_order_blocks(df, atr)
            fair_value_gaps = self._find_fair_value_gaps(df, atr)
            fair_value_gaps = self._update_fvg_fill_status(df, fair_value_gaps)
            liquidity_pools = self._find_liquidity_pools(df)
            liquidity_pools = self._update_swept_status(df, liquidity_pools)
            order_blocks = self._update_ob_tested_status(df, order_blocks)

            # ── 5. Signal generation ──────────────────────────────
            signal = self._generate_signal(
                symbol,
                timeframe,
                current_phase,
                current_session,
                order_blocks,
                fair_value_gaps,
                liquidity_pools,
                df,
                atr,
                asia_range,
                judas_swing,
                choch,
                midnight_open,
            )

            # ── 6. Market structure summary ───────────────────────
            market_structure = self._analyze_market_structure(df)
            confidence_score = self._calculate_confidence_score(
                current_phase,
                order_blocks,
                fair_value_gaps,
                liquidity_pools,
                judas_swing,
                choch,
            )

            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "timestamp": now_utc.isoformat(),
                "current_price": round(current_price, 8),
                "midnight_open": round(midnight_open, 8) if midnight_open else None,
                "current_phase": current_phase.value,
                "current_session": current_session.value,
                "asia_range": self._asia_range_to_dict(asia_range)
                if asia_range
                else None,
                "judas_swing": self._judas_swing_to_dict(judas_swing)
                if judas_swing
                else None,
                "choch": self._choch_to_dict(choch) if choch else None,
                "power_of_3": self._po3_to_dict(power_of_3) if power_of_3 else None,
                "order_blocks": [self._order_block_to_dict(ob) for ob in order_blocks],
                "fair_value_gaps": [self._fvg_to_dict(fvg) for fvg in fair_value_gaps],
                "liquidity_pools": [
                    self._liquidity_pool_to_dict(lp) for lp in liquidity_pools
                ],
                "signal": self._signal_to_dict(signal) if signal else None,
                "market_structure": market_structure,
                "confidence_score": round(confidence_score, 3),
            }

        except Exception as e:
            logger.error(f"Error analyzing {symbol}: {e}")
            return {"error": str(e), "symbol": symbol}

    # ── Data fetching (real Binance data only) ─────────────────────

    async def _fetch_market_data(
        self, symbol: str, timeframe: str
    ) -> Optional[pd.DataFrame]:
        """
        Fetch real OHLCV from Binance REST API via binance_ws service.
        Returns a DataFrame with columns: timestamp, open, high, low, close, volume.
        """
        raw = await binance_ws.fetch_historical_klines(
            symbol, timeframe, self.lookback_period
        )
        if not raw:
            logger.warning(f"No kline data returned for {symbol} / {timeframe}")
            return None

        df = pd.DataFrame(raw)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)

        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

        return df

    # ── Session & time helpers ─────────────────────────────────────

    def _detect_trading_session(self, now_utc: datetime) -> SessionType:
        """Identify current session based on UTC hour."""
        h = now_utc.hour
        # Overlap: London KZ and NY KZ can overlap — NY takes priority
        if self.NY_KZ_START <= h < self.NY_KZ_END:
            return SessionType.NEW_YORK
        if self.LONDON_KZ_START <= h < self.LONDON_KZ_END:
            return SessionType.LONDON
        if self.ASIA_START_UTC <= h < self.ASIA_END_UTC:
            return SessionType.ASIA
        return SessionType.NONE

    def _is_in_killzone(self, now_utc: datetime) -> bool:
        """Return True if current UTC time is inside London or NY Killzone."""
        h = now_utc.hour
        return (self.LONDON_KZ_START <= h < self.LONDON_KZ_END) or (
            self.NY_KZ_START <= h < self.NY_KZ_END
        )

    def _get_midnight_open(self, df: pd.DataFrame) -> Optional[float]:
        """
        Return the 00:00 UTC candle open price (Midnight Open).
        This is the primary daily reference price in ICT methodology.
        """
        today_utc = datetime.now(timezone.utc).date()
        midnight_candles = df[
            (df["timestamp"].dt.date == today_utc)
            & (df["timestamp"].dt.hour == self.MIDNIGHT_OPEN_HOUR)
        ]
        if midnight_candles.empty:
            # Fall back to first candle of today
            today_candles = cast(pd.DataFrame, df[df["timestamp"].dt.date == today_utc])
            if today_candles.empty:
                return float(df["open"].values[-1])
            return float(today_candles["open"].values[0])
        mc = cast(pd.DataFrame, midnight_candles)
        return float(mc["open"].values[0])

    def _get_asia_range(self, df: pd.DataFrame) -> Optional[AsiaRange]:
        """
        Calculate the Asia session high/low for today.
        Asia session = 01:00 – 09:00 UTC.
        Returns None if there are fewer than 3 Asia candles.
        """
        today_utc = datetime.now(timezone.utc).date()
        asia = df[
            (df["timestamp"].dt.date == today_utc)
            & (df["timestamp"].dt.hour >= self.ASIA_START_UTC)
            & (df["timestamp"].dt.hour < self.ASIA_END_UTC)
        ]
        if len(asia) < 3:
            # Try yesterday's Asia range as fallback
            from datetime import timedelta

            yesterday = today_utc - timedelta(days=1)
            asia = df[
                (df["timestamp"].dt.date == yesterday)
                & (df["timestamp"].dt.hour >= self.ASIA_START_UTC)
                & (df["timestamp"].dt.hour < self.ASIA_END_UTC)
            ]
        if len(asia) < 3:
            return None

        high = float(asia["high"].max())
        low = float(asia["low"].min())
        return AsiaRange(
            high=high,
            low=low,
            mid=(high + low) / 2,
            range_size=high - low,
        )

    # ── Phase detection ────────────────────────────────────────────

    def _detect_amd_phase(
        self,
        df: pd.DataFrame,
        asia_range: Optional[AsiaRange],
        judas_swing: Optional[JudasSwing],
        choch: Optional[CHoCH],
    ) -> AMDPhase:
        """
        Determine current AMD phase:
          ACCUMULATION  — price inside Asia range, low volatility
          MANIPULATION  — Judas Swing detected (Asia range broken, not yet CHoCH)
          DISTRIBUTION  — CHoCH confirmed after Judas Swing
          NONE          — conditions unclear
        """
        if asia_range is None:
            return AMDPhase.NONE

        current_price = float(df["close"].iloc[-1])

        # DISTRIBUTION: CHoCH confirmed after a Judas Swing
        if choch is not None and judas_swing is not None and judas_swing.confirmed:
            return AMDPhase.DISTRIBUTION

        # MANIPULATION: Judas Swing detected (Asia range broken)
        if judas_swing is not None:
            return AMDPhase.MANIPULATION

        # ACCUMULATION: price inside Asia range, tight range
        inside_asia = asia_range.low <= current_price <= asia_range.high
        if inside_asia:
            recent_ranges = [(c.high - c.low) for _, c in df.tail(10).iterrows()]
            older_ranges = [(c.high - c.low) for _, c in df.iloc[-30:-10].iterrows()]
            avg_recent = sum(recent_ranges) / len(recent_ranges) if recent_ranges else 1
            avg_older = sum(older_ranges) / len(older_ranges) if older_ranges else 1
            if avg_recent < avg_older * 0.80:  # range contracted ≥ 20%
                return AMDPhase.ACCUMULATION

        return AMDPhase.NONE

    def _detect_judas_swing(
        self,
        df: pd.DataFrame,
        asia_range: AsiaRange,
    ) -> Optional[JudasSwing]:
        """
        Detect a Judas Swing: price temporarily breaks outside the Asia range
        and then returns inside (stop hunt / liquidity grab).

        Looks at the last 8 candles for a break + return pattern.
        """
        if asia_range.range_size <= 0:
            return None

        recent = df.tail(8).reset_index(drop=True)
        current_price = float(df["close"].iloc[-1])

        for i in range(len(recent) - 1):
            candle = recent.iloc[i]

            # Upward Judas (sweep of BSL above Asia high)
            if candle["high"] > asia_range.high:
                breakout_pct = (
                    candle["high"] - asia_range.high
                ) / asia_range.range_size
                if breakout_pct >= self.MIN_JUDAS_BREAK_PCT:
                    confirmed = current_price < asia_range.high  # price returned inside
                    return JudasSwing(
                        direction="up",
                        sweep_price=float(candle["high"]),
                        sweep_time=candle["timestamp"],
                        confirmed=confirmed,
                    )

            # Downward Judas (sweep of SSL below Asia low)
            if candle["low"] < asia_range.low:
                breakout_pct = (asia_range.low - candle["low"]) / asia_range.range_size
                if breakout_pct >= self.MIN_JUDAS_BREAK_PCT:
                    confirmed = current_price > asia_range.low  # price returned inside
                    return JudasSwing(
                        direction="down",
                        sweep_price=float(candle["low"]),
                        sweep_time=candle["timestamp"],
                        confirmed=confirmed,
                    )

        return None

    def _detect_choch(self, df: pd.DataFrame) -> Optional[CHoCH]:
        """
        Detect Change of Character (CHoCH) / Market Structure Shift (MSS).

        Bullish CHoCH : current close breaks above the most recent swing high
        Bearish CHoCH : current close breaks below the most recent swing low

        Uses a 5-bar swing pivot to define swing highs/lows.
        """
        if len(df) < 15:
            return None

        closes = df["close"].values
        highs = df["high"].values
        lows = df["low"].values
        current_close = closes[-1]

        # Find most recent swing high (local max with 5-bar window)
        recent_swing_high: Optional[float] = None
        recent_swing_low: Optional[float] = None

        for i in range(len(df) - 2, max(len(df) - 30, 4), -1):
            # Swing high: higher than 2 bars on each side
            if highs[i] == max(highs[max(0, i - 2) : i + 3]):
                recent_swing_high = float(highs[i])
                break

        for i in range(len(df) - 2, max(len(df) - 30, 4), -1):
            if lows[i] == min(lows[max(0, i - 2) : i + 3]):
                recent_swing_low = float(lows[i])
                break

        if recent_swing_high and current_close > recent_swing_high:
            return CHoCH(
                direction="bullish",
                break_price=recent_swing_high,
                timestamp=df["timestamp"].iloc[-1],
            )

        if recent_swing_low and current_close < recent_swing_low:
            return CHoCH(
                direction="bearish",
                break_price=recent_swing_low,
                timestamp=df["timestamp"].iloc[-1],
            )

        return None

    def _detect_power_of_3(
        self,
        df: pd.DataFrame,
        midnight_open: Optional[float],
        asia_range: Optional[AsiaRange],
    ) -> Optional[PowerOf3]:
        """
        ICT Power of 3 — detect OLHC (bullish day) or OHLC (bearish day) pattern.

        Bullish PO3 (OLHC):
          Open → price drops below midnight open (Judas low) → rallies to HoD → closes near high

        Bearish PO3 (OHLC):
          Open → price rises above midnight open (Judas high) → sells to LoD → closes near low

        Uses today's candles only.
        """
        if midnight_open is None:
            return None

        today_utc = datetime.now(timezone.utc).date()
        today_df = df[df["timestamp"].dt.date == today_utc]
        if len(today_df) < 3:
            return None

        tdf = cast(pd.DataFrame, today_df)
        today_high = float(tdf["high"].max())
        today_low = float(tdf["low"].min())
        current_close = float(tdf["close"].values[-1])

        # Use positional index to determine which extreme formed first
        today_reset = tdf.reset_index(drop=True)
        low_arr = today_reset["low"].to_numpy(dtype=float)
        high_arr = today_reset["high"].to_numpy(dtype=float)
        low_pos = int(low_arr.argmin())
        high_pos = int(high_arr.argmax())
        last_low = float(low_arr[-1])
        last_high = float(high_arr[-1])

        # Bullish PO3: low formed first (before high), current close > midnight_open
        if low_pos < high_pos and current_close > midnight_open:
            return PowerOf3(
                bias="bull",
                midnight_open=midnight_open,
                judas_extreme=today_low,
                distribution_high=today_high,
                distribution_low=last_low,
                detected=True,
            )

        # Bearish PO3: high formed first (before low), current close < midnight_open
        if high_pos < low_pos and current_close < midnight_open:
            return PowerOf3(
                bias="bear",
                midnight_open=midnight_open,
                judas_extreme=today_high,
                distribution_high=last_high,
                distribution_low=today_low,
                detected=True,
            )

        # Bearish PO3: high formed first (before low), current close < midnight_open
        if high_pos < low_pos and current_close < midnight_open:
            return PowerOf3(
                bias="bear",
                midnight_open=midnight_open,
                judas_extreme=today_high,
                distribution_high=last_high,
                distribution_low=today_low,
                detected=True,
            )

        return None

    # ── Order Blocks (correct ICT definition) ─────────────────────

    def _find_order_blocks(self, df: pd.DataFrame, atr: float) -> List[OrderBlock]:
        """
        ICT Order Block detection:
          Bullish OB  = the last BEARISH candle immediately before a strong
                        bullish impulse (≥ MIN_IMPULSE_BODY_PCT body ratio AND
                        body ≥ MIN_IMPULSE_ATR_MULT × ATR)
          Bearish OB  = the last BULLISH candle immediately before a strong
                        bearish impulse

        Returns up to 5 most recent OBs sorted by recency desc.
        """
        order_blocks: List[OrderBlock] = []
        if len(df) < 10:
            return order_blocks

        lookback = min(len(df) - 2, 50)

        for i in range(1, lookback):
            impulse = df.iloc[-(i)]  # candidate impulse candle
            ob_cand = df.iloc[-(i + 1)]  # the candle just before impulse

            imp_body = abs(impulse["close"] - impulse["open"])
            imp_range = impulse["high"] - impulse["low"]
            if imp_range == 0:
                continue

            is_strong_impulse = (
                imp_body / imp_range >= self.MIN_IMPULSE_BODY_PCT
                and imp_body >= atr * self.MIN_IMPULSE_ATR_MULT
            )
            if not is_strong_impulse:
                continue

            # Bullish OB: impulse is bullish, preceding candle is bearish
            if (
                impulse["close"] > impulse["open"]
                and ob_cand["close"] < ob_cand["open"]
            ):
                strength = min(5, max(1, int((imp_body / atr) * 2)))
                order_blocks.append(
                    OrderBlock(
                        type="bullish",
                        high=float(ob_cand["high"]),
                        low=float(ob_cand["low"]),
                        open_time=ob_cand["timestamp"],
                        close_time=impulse["timestamp"],
                        strength=strength,
                    )
                )

            # Bearish OB: impulse is bearish, preceding candle is bullish
            elif (
                impulse["close"] < impulse["open"]
                and ob_cand["close"] > ob_cand["open"]
            ):
                strength = min(5, max(1, int((imp_body / atr) * 2)))
                order_blocks.append(
                    OrderBlock(
                        type="bearish",
                        high=float(ob_cand["high"]),
                        low=float(ob_cand["low"]),
                        open_time=ob_cand["timestamp"],
                        close_time=impulse["timestamp"],
                        strength=strength,
                    )
                )

        # Most recent first, cap at 5
        return order_blocks[:5]

    def _update_ob_tested_status(
        self, df: pd.DataFrame, obs: List[OrderBlock]
    ) -> List[OrderBlock]:
        """Mark OBs that price has re-entered (tested)."""
        current_price = float(df["close"].iloc[-1])
        for ob in obs:
            if ob.low <= current_price <= ob.high:
                ob.tested = True
        return obs

    # ── Fair Value Gaps ────────────────────────────────────────────

    def _find_fair_value_gaps(self, df: pd.DataFrame, atr: float) -> List[FairValueGap]:
        """
        ICT Fair Value Gap (FVG / Imbalance):
          Bullish FVG : candle[i-1].high < candle[i+1].low  (gap up)
          Bearish FVG : candle[i+1].high < candle[i-1].low  (gap down)

        Minimum gap size: MIN_FVG_SIZE_ATR × ATR to filter noise.
        Returns last 10 FVGs (most recent first).
        """
        fvgs: List[FairValueGap] = []
        if len(df) < 3:
            return fvgs

        min_gap = atr * self.MIN_FVG_SIZE_ATR

        for i in range(1, len(df) - 1):
            c1 = df.iloc[i - 1]
            c3 = df.iloc[i + 1]

            # Bullish FVG
            gap = c3["low"] - c1["high"]
            if gap > min_gap:
                fvgs.append(
                    FairValueGap(
                        gap_high=float(c3["low"]),
                        gap_low=float(c1["high"]),
                        direction="up",
                        timestamp=df.iloc[i]["timestamp"],
                    )
                )

            # Bearish FVG
            gap = c1["low"] - c3["high"]
            if gap > min_gap:
                fvgs.append(
                    FairValueGap(
                        gap_high=float(c1["low"]),
                        gap_low=float(c3["high"]),
                        direction="down",
                        timestamp=df.iloc[i]["timestamp"],
                    )
                )

        # Most recent first, cap at 10
        fvgs.reverse()
        return fvgs[:10]

    def _update_fvg_fill_status(
        self, df: pd.DataFrame, fvgs: List[FairValueGap]
    ) -> List[FairValueGap]:
        """Mark FVGs that have been fully or partially filled by subsequent price action."""
        for fvg in fvgs:
            later = df[df["timestamp"] > fvg.timestamp]
            if later.empty:
                continue
            gap_size = fvg.gap_high - fvg.gap_low
            if gap_size <= 0:
                fvg.filled = True
                continue

            if fvg.direction == "up":
                deepest_fill = later["low"].min()
                if deepest_fill <= fvg.gap_low:
                    fvg.filled = True
                    fvg.fill_percentage = 100.0
                else:
                    fill = max(0.0, fvg.gap_high - deepest_fill) / gap_size * 100
                    fvg.fill_percentage = round(fill, 1)
            else:
                highest_fill = later["high"].max()
                if highest_fill >= fvg.gap_high:
                    fvg.filled = True
                    fvg.fill_percentage = 100.0
                else:
                    fill = max(0.0, highest_fill - fvg.gap_low) / gap_size * 100
                    fvg.fill_percentage = round(fill, 1)
        return fvgs

    # ── Liquidity Pools ────────────────────────────────────────────

    def _find_liquidity_pools(self, df: pd.DataFrame) -> List[LiquidityPool]:
        """
        Identify Buy-Side Liquidity (BSL) at swing highs and
        Sell-Side Liquidity (SSL) at swing lows.

        A swing high/low requires it to be the extreme within a 5-bar window.
        """
        pools: List[LiquidityPool] = []
        if len(df) < 10:
            return pools

        for i in range(2, len(df) - 2):
            # Swing high (BSL above it)
            if df.iloc[i]["high"] == df.iloc[i - 2 : i + 3]["high"].max():
                pools.append(
                    LiquidityPool(
                        price=float(df.iloc[i]["high"]),
                        type="bsl",
                        timestamp=df.iloc[i]["timestamp"],
                        volume=float(df.iloc[i]["volume"]),
                    )
                )

            # Swing low (SSL below it)
            if df.iloc[i]["low"] == df.iloc[i - 2 : i + 3]["low"].min():
                pools.append(
                    LiquidityPool(
                        price=float(df.iloc[i]["low"]),
                        type="ssl",
                        timestamp=df.iloc[i]["timestamp"],
                        volume=float(df.iloc[i]["volume"]),
                    )
                )

        pools.sort(key=lambda x: x.timestamp, reverse=True)
        return pools[:15]

    def _update_swept_status(
        self, df: pd.DataFrame, pools: List[LiquidityPool]
    ) -> List[LiquidityPool]:
        """Mark liquidity pools that price has swept (taken out)."""
        for pool in pools:
            later = df[df["timestamp"] > pool.timestamp]
            if later.empty:
                continue
            if pool.type == "bsl" and later["high"].max() > pool.price:
                pool.swept = True
            elif pool.type == "ssl" and later["low"].min() < pool.price:
                pool.swept = True
        return pools

    # ── Signal generation ──────────────────────────────────────────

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
        atr: float,
        asia_range: Optional[AsiaRange],
        judas_swing: Optional[JudasSwing],
        choch: Optional[CHoCH],
        midnight_open: Optional[float],
    ) -> Optional[AMDSignal]:
        """
        Generate a trade signal strictly following ICT AMD rules:

        1. Must be inside Killzone (London 07-10 UTC or NY 12-15 UTC)
        2. Judas Swing must have been confirmed (price returned inside Asia range)
        3. CHoCH must confirm the bias direction
        4. Entry from closest untested OB or unfilled FVG in trade direction
        5. SL behind Judas Swing extreme
        6. TP1 = Asia range opposite extreme, TP2 = next liquidity pool
        """
        now_utc = datetime.now(timezone.utc)
        current_price = float(df["close"].iloc[-1])

        # ── Killzone kontrolü — kesme değil, confidence ayarı ────
        # AMD tespiti her zaman yapılır; Killzone dışında sinyal
        # daha düşük güvenle üretilir ve kullanıcı uyarılır.
        in_killzone = self._is_in_killzone(now_utc)
        killzone_penalty = 0.0 if in_killzone else 0.15  # confidence'tan düşülecek

        # ── Gate 2: Need at least Manipulation phase ──────────────
        if phase not in (AMDPhase.MANIPULATION, AMDPhase.DISTRIBUTION):
            return None

        # ── Gate 3: Judas Swing must be confirmed ─────────────────
        if judas_swing is None or not judas_swing.confirmed:
            return None

        # ── Gate 4: CHoCH must be present ─────────────────────────
        if choch is None:
            return None

        # ── Determine bias from CHoCH + Judas Swing ───────────────
        # Bullish bias: Judas swept SSL (down), CHoCH bullish
        # Bearish bias: Judas swept BSL (up),  CHoCH bearish
        if judas_swing.direction == "down" and choch.direction == "bullish":
            bias = "long"
        elif judas_swing.direction == "up" and choch.direction == "bearish":
            bias = "short"
        else:
            return None  # Judas and CHoCH contradict each other

        confidence = 0.50
        notes: List[str] = []
        notes.append(f"Judas Swing {'SSL' if bias == 'long' else 'BSL'} confirmed")
        notes.append(f"CHoCH {choch.direction} at {round(choch.break_price, 4)}")

        # ── Entry: prefer FVG, fall back to OB ────────────────────
        entry_price: Optional[float] = None

        if bias == "long":
            unfilled_fvgs = [
                f
                for f in fvgs
                if f.direction == "up" and not f.filled and f.gap_high < current_price
            ]
            if unfilled_fvgs:
                entry_price = unfilled_fvgs[0].gap_low
                confidence += 0.10
                notes.append("Entry: bullish FVG")

            if entry_price is None:
                bull_obs = [
                    o
                    for o in order_blocks
                    if o.type == "bullish" and not o.tested and o.high < current_price
                ]
                if bull_obs:
                    entry_price = bull_obs[0].low
                    confidence += 0.08
                    notes.append(f"Entry: bullish OB (str={bull_obs[0].strength})")
        else:
            unfilled_fvgs = [
                f
                for f in fvgs
                if f.direction == "down" and not f.filled and f.gap_low > current_price
            ]
            if unfilled_fvgs:
                entry_price = unfilled_fvgs[0].gap_high
                confidence += 0.10
                notes.append("Entry: bearish FVG")

            if entry_price is None:
                bear_obs = [
                    o
                    for o in order_blocks
                    if o.type == "bearish" and not o.tested and o.low > current_price
                ]
                if bear_obs:
                    entry_price = bear_obs[0].high
                    confidence += 0.08
                    notes.append(f"Entry: bearish OB (str={bear_obs[0].strength})")

        # Fall back to current price if no structure found
        if entry_price is None:
            entry_price = current_price
            notes.append("Entry: market price (no OB/FVG available)")

        # ── Stop Loss: behind Judas Swing extreme + buffer ────────
        sl_buffer = atr * 0.25
        if bias == "long":
            stop_loss = judas_swing.sweep_price - sl_buffer
        else:
            stop_loss = judas_swing.sweep_price + sl_buffer

        # ── Take Profits ──────────────────────────────────────────
        # TP1: Asia range opposite extreme
        # TP2: next unswept liquidity pool beyond TP1
        # TP3: 2× Asia range projected from entry
        take_profit: List[float] = []
        if asia_range:
            tp1 = asia_range.high if bias == "long" else asia_range.low
            take_profit.append(round(tp1, 8))

            # TP2: nearest unswept BSL (long) or SSL (short) beyond TP1
            if bias == "long":
                tp2_pools = sorted(
                    [
                        p
                        for p in liquidity_pools
                        if p.type == "bsl" and p.price > tp1 and not p.swept
                    ],
                    key=lambda x: x.price,
                )
            else:
                tp2_pools = sorted(
                    [
                        p
                        for p in liquidity_pools
                        if p.type == "ssl" and p.price < tp1 and not p.swept
                    ],
                    key=lambda x: x.price,
                    reverse=True,
                )
            if tp2_pools:
                take_profit.append(round(tp2_pools[0].price, 8))

            # TP3: projected extension
            asia_size = asia_range.range_size
            if bias == "long":
                take_profit.append(round(tp1 + asia_size, 8))
            else:
                take_profit.append(round(tp1 - asia_size, 8))
        else:
            # Fallback ATR-based TPs
            mult = 1 if bias == "long" else -1
            take_profit = [
                round(entry_price + mult * atr * 1.5, 8),
                round(entry_price + mult * atr * 3.0, 8),
                round(entry_price + mult * atr * 5.0, 8),
            ]

        # ── Confidence adjustments ─────────────────────────────────
        if session == SessionType.NEW_YORK:
            confidence += 0.08
            notes.append("NY Killzone active — high probability window")
        elif session == SessionType.LONDON:
            confidence += 0.05
            notes.append("London Killzone active — high probability window")
        else:
            # Killzone dışında: sinyal üretilir ama kullanıcı uyarılır
            confidence -= killzone_penalty
            notes.append(
                "Outside Killzone — signal valid but lower probability; "
                "wait for London (07-10 UTC) or NY (12-15 UTC) confirmation"
            )

        if phase == AMDPhase.DISTRIBUTION:
            confidence += 0.07
            notes.append("Distribution phase confirmed")

        # Risk/reward gate
        risk = abs(entry_price - stop_loss)
        if risk == 0 or not take_profit:
            return None
        rr = abs(take_profit[0] - entry_price) / risk
        if rr < 1.5:
            notes.append(f"Warning: R:R = {round(rr, 2)} (below 1.5 threshold)")

        confidence = min(round(confidence, 3), 1.0)
        if confidence < self.MIN_CONFIDENCE:
            return None

        return AMDSignal(
            symbol=symbol,
            timeframe=timeframe,
            phase=phase,
            session=session,
            confidence=confidence,
            entry_price=round(entry_price, 8),
            stop_loss=round(stop_loss, 8),
            take_profit=take_profit,
            direction=bias,
            timestamp=now_utc,
            order_blocks=order_blocks,
            fair_value_gaps=fvgs,
            liquidity_pools=liquidity_pools,
            asia_range=asia_range,
            judas_swing=judas_swing,
            choch=choch,
            midnight_open=midnight_open,
            notes=notes,
        )

    # ── Market structure helpers ───────────────────────────────────

    def _analyze_market_structure(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Overall trend and structure summary."""
        if len(df) < 20:
            return {"trend": "unknown", "structure": "unclear"}

        close_arr = df["close"].to_numpy(dtype=float)
        ma20 = float(
            np.convolve(close_arr, np.ones(20) / 20, mode="full")[len(close_arr) - 1]
        )
        ma50 = (
            float(
                np.convolve(close_arr, np.ones(50) / 50, mode="full")[
                    len(close_arr) - 1
                ]
            )
            if len(close_arr) >= 50
            else ma20
        )
        price = float(close_arr[-1])
        std20 = float(np.std(close_arr[-20:]))
        mom = (price - ma20) / ma20 if ma20 else 0.0

        if ma20 > ma50 and price > ma20:
            trend = "bullish"
        elif ma20 < ma50 and price < ma20:
            trend = "bearish"
        else:
            trend = "sideways"

        return {
            "trend": trend,
            "ma20": round(float(ma20), 4),
            "ma50": round(float(ma50), 4),
            "volatility": round(std20 / price, 5) if price else 0,
            "momentum": round(float(mom), 5),
        }

    def _calculate_confidence_score(
        self,
        phase: AMDPhase,
        order_blocks: List[OrderBlock],
        fvgs: List[FairValueGap],
        liquidity_pools: List[LiquidityPool],
        judas_swing: Optional[JudasSwing],
        choch: Optional[CHoCH],
    ) -> float:
        """Composite confidence score for the current AMD setup."""
        score = 0.0

        phase_scores = {
            AMDPhase.DISTRIBUTION: 0.40,
            AMDPhase.MANIPULATION: 0.30,
            AMDPhase.ACCUMULATION: 0.15,
            AMDPhase.NONE: 0.00,
        }
        score += phase_scores.get(phase, 0.0)

        if judas_swing and judas_swing.confirmed:
            score += 0.20
        elif judas_swing:
            score += 0.10

        if choch:
            score += 0.15

        if order_blocks:
            avg_str = sum(ob.strength for ob in order_blocks) / len(order_blocks)
            score += (avg_str / 5.0) * 0.15

        unfilled = [f for f in fvgs if not f.filled]
        score += min(len(unfilled) * 0.03, 0.09)

        unswept = [p for p in liquidity_pools if not p.swept]
        score += min(len(unswept) * 0.01, 0.05)

        return min(round(score, 3), 1.0)

    # ── ATR ───────────────────────────────────────────────────────

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Average True Range."""
        if len(df) < 2:
            return float((df["high"] - df["low"]).mean())

        tr_list = []
        for i in range(1, len(df)):
            cur = df.iloc[i]
            prev = df.iloc[i - 1]
            tr = max(
                cur["high"] - cur["low"],
                abs(cur["high"] - prev["close"]),
                abs(cur["low"] - prev["close"]),
            )
            tr_list.append(tr)

        return float(np.mean(tr_list[-period:]))

    # ── Serialization helpers ─────────────────────────────────────

    def _asia_range_to_dict(self, ar: AsiaRange) -> Dict:
        return {
            "high": round(ar.high, 8),
            "low": round(ar.low, 8),
            "mid": round(ar.mid, 8),
            "range_size": round(ar.range_size, 8),
        }

    def _judas_swing_to_dict(self, js: JudasSwing) -> Dict:
        return {
            "direction": js.direction,
            "sweep_price": round(js.sweep_price, 8),
            "sweep_time": js.sweep_time.isoformat()
            if hasattr(js.sweep_time, "isoformat")
            else str(js.sweep_time),
            "confirmed": js.confirmed,
        }

    def _choch_to_dict(self, c: CHoCH) -> Dict:
        return {
            "direction": c.direction,
            "break_price": round(c.break_price, 8),
            "timestamp": c.timestamp.isoformat()
            if hasattr(c.timestamp, "isoformat")
            else str(c.timestamp),
        }

    def _po3_to_dict(self, p: PowerOf3) -> Dict:
        return {
            "bias": p.bias,
            "midnight_open": round(p.midnight_open, 8),
            "judas_extreme": round(p.judas_extreme, 8),
            "distribution_high": round(p.distribution_high, 8),
            "distribution_low": round(p.distribution_low, 8),
            "detected": p.detected,
        }

    def _order_block_to_dict(self, ob: OrderBlock) -> Dict:
        return {
            "type": ob.type,
            "high": round(ob.high, 8),
            "low": round(ob.low, 8),
            "open_time": ob.open_time.isoformat()
            if hasattr(ob.open_time, "isoformat")
            else str(ob.open_time),
            "close_time": ob.close_time.isoformat()
            if hasattr(ob.close_time, "isoformat")
            else str(ob.close_time),
            "strength": ob.strength,
            "tested": ob.tested,
        }

    def _fvg_to_dict(self, fvg: FairValueGap) -> Dict:
        return {
            "gap_high": round(fvg.gap_high, 8),
            "gap_low": round(fvg.gap_low, 8),
            "direction": fvg.direction,
            "timestamp": fvg.timestamp.isoformat()
            if hasattr(fvg.timestamp, "isoformat")
            else str(fvg.timestamp),
            "filled": fvg.filled,
            "fill_percentage": fvg.fill_percentage,
        }

    def _liquidity_pool_to_dict(self, lp: LiquidityPool) -> Dict:
        return {
            "price": round(lp.price, 8),
            "type": lp.type,
            "timestamp": lp.timestamp.isoformat()
            if hasattr(lp.timestamp, "isoformat")
            else str(lp.timestamp),
            "swept": lp.swept,
            "volume": round(lp.volume, 4),
        }

    def _signal_to_dict(self, sig: AMDSignal) -> Dict:
        return {
            "symbol": sig.symbol,
            "timeframe": sig.timeframe,
            "phase": sig.phase.value,
            "session": sig.session.value,
            "confidence": round(sig.confidence, 3),
            "entry_price": round(sig.entry_price, 8),
            "stop_loss": round(sig.stop_loss, 8),
            "take_profit": [round(tp, 8) for tp in sig.take_profit],
            "direction": sig.direction,
            "timestamp": sig.timestamp.isoformat(),
            "midnight_open": round(sig.midnight_open, 8) if sig.midnight_open else None,
            "asia_range": self._asia_range_to_dict(sig.asia_range)
            if sig.asia_range
            else None,
            "judas_swing": self._judas_swing_to_dict(sig.judas_swing)
            if sig.judas_swing
            else None,
            "choch": self._choch_to_dict(sig.choch) if sig.choch else None,
            "notes": sig.notes,
        }


# ─── Singleton ────────────────────────────────────────────────────────────────

amd_detector = AMDDetector()
