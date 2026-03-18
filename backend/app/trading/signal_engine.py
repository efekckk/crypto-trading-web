"""
Unified Signal Engine
Connects real Binance WebSocket data to all signal generators
and produces actionable long/short signals with entry, SL, TP.

Signal Pipeline:
  Binance WS (live data)
       │
       ▼
  ┌────────────────────────────┐
  │  Signal Sources            │
  │  ├─ Technical (RSI, MACD)  │
  │  ├─ Momentum (Breakout)    │
  │  ├─ AMD / Smart Money      │
  │  ├─ Sentiment              │
  │  └─ StatArb (Pairs)        │
  └────────────────────────────┘
       │
       ▼
  ┌────────────────────────────┐
  │  Signal Aggregator         │
  │  Weighted voting + filters │
  └────────────────────────────┘
       │
       ▼
  ┌────────────────────────────┐
  │  Risk Manager              │
  │  Entry / SL / TP / Size    │
  └────────────────────────────┘
       │
       ▼
  Actionable TradeSignal
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

from app.core.logging import get_logger

logger = get_logger(__name__)


# ─── Enums ────────────────────────────────────────────────────


class SignalDirection(Enum):
    LONG = "long"
    SHORT = "short"
    NEUTRAL = "neutral"


class SignalSource(Enum):
    TECHNICAL = "technical"
    MOMENTUM = "momentum"
    AMD_SMC = "amd_smc"
    SENTIMENT = "sentiment"
    STAT_ARB = "stat_arb"
    AGGREGATED = "aggregated"


class SignalStrength(Enum):
    WEAK = "weak"  # 0.3 - 0.5
    MODERATE = "moderate"  # 0.5 - 0.7
    STRONG = "strong"  # 0.7 - 0.85
    VERY_STRONG = "very_strong"  # 0.85+


# ─── Data Classes ─────────────────────────────────────────────


@dataclass
class OHLCV:
    """Single candlestick"""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class TakeProfit:
    """Take profit level with partial close"""

    price: float
    percentage: float  # % of position to close at this level (e.g. 0.33)
    r_multiple: float  # Risk/reward ratio


@dataclass
class TradeSignal:
    """
    Actionable trade signal with complete execution parameters.
    This is the final output of the signal engine.
    """

    # Identity
    signal_id: str
    symbol: str
    timestamp: datetime

    # Direction
    direction: SignalDirection
    source: SignalSource
    strength: SignalStrength

    # Execution levels
    entry_price: float
    stop_loss: float
    take_profits: List[TakeProfit]

    # Risk
    risk_pct: float  # Risk as % of entry (distance to SL)
    risk_reward_ratio: float  # Average R:R across TPs
    position_size_pct: float  # Recommended % of portfolio

    # Confidence
    confidence: float  # 0-1 composite confidence
    individual_scores: Dict[str, float]  # Score from each source

    # Context
    timeframe: str
    volatility: float  # Current ATR-based volatility
    volume_profile: str  # "high", "normal", "low"
    market_regime: str  # "trending", "ranging", "volatile"
    notes: List[str] = field(default_factory=list)


@dataclass
class SourceSignal:
    """Signal from a single source before aggregation"""

    source: SignalSource
    direction: SignalDirection
    score: float  # -1 (strong short) to +1 (strong long)
    confidence: float  # 0-1
    metadata: Dict = field(default_factory=dict)


# ─── Technical Analysis Helpers ───────────────────────────────


def calc_ema(prices: List[float], period: int) -> float:
    """Calculate EMA of last N prices"""
    if len(prices) < period:
        return prices[-1] if prices else 0
    multiplier = 2 / (period + 1)
    ema = prices[0]
    for price in prices[1:]:
        ema = (price - ema) * multiplier + ema
    return ema


def calc_rsi(prices: List[float], period: int = 14) -> float:
    """Calculate RSI using Wilder's smoothing (standard method)"""
    if len(prices) < period + 1:
        return 50.0
    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]

    # Initial average gain/loss over first `period` deltas
    first = deltas[:period]
    avg_gain = sum(d for d in first if d > 0) / period
    avg_loss = sum(-d for d in first if d < 0) / period

    # Wilder's smoothing for remaining deltas
    for d in deltas[period:]:
        gain = d if d > 0 else 0.0
        loss = -d if d < 0 else 0.0
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def calc_atr(candles: List[OHLCV], period: int = 14) -> float:
    """Calculate Average True Range"""
    if len(candles) < 2:
        return 0
    trs = []
    for i in range(1, len(candles)):
        tr = max(
            candles[i].high - candles[i].low,
            abs(candles[i].high - candles[i - 1].close),
            abs(candles[i].low - candles[i - 1].close),
        )
        trs.append(tr)
    return sum(trs[-period:]) / min(len(trs), period)


def calc_macd(prices: List[float]) -> Tuple[float, float, float]:
    """Calculate MACD line, signal line (EMA of MACD), and histogram.
    Uses proper incremental EMA to avoid O(n²) recomputation."""
    if len(prices) < 26:
        return 0.0, 0.0, 0.0

    mult12 = 2 / (12 + 1)
    mult26 = 2 / (26 + 1)
    mult9 = 2 / (9 + 1)

    # Seed EMAs with SMA of first window
    ema12 = sum(prices[:12]) / 12
    ema26 = sum(prices[:26]) / 26

    # Walk forward, build MACD line values (index 25 onward)
    macd_values: List[float] = []
    for i, p in enumerate(prices):
        ema12 = (p - ema12) * mult12 + ema12
        if i >= 25:
            ema26 = (p - ema26) * mult26 + ema26
            macd_values.append(ema12 - ema26)

    macd_line = macd_values[-1]

    # Build signal line (9-period EMA of MACD values)
    if len(macd_values) < 9:
        signal = macd_line * 0.9
    else:
        signal = sum(macd_values[:9]) / 9
        for mv in macd_values[9:]:
            signal = (mv - signal) * mult9 + signal

    histogram = macd_line - signal
    return macd_line, signal, histogram


def detect_market_regime(candles: List[OHLCV], atr: float) -> str:
    """Detect if market is trending, ranging, or volatile"""
    if len(candles) < 20:
        return "unknown"
    closes = [c.close for c in candles[-20:]]
    price_range = max(closes) - min(closes)
    avg_price = sum(closes) / len(closes)
    range_pct = (price_range / avg_price) * 100

    # Directional movement
    net_move = abs(closes[-1] - closes[0]) / avg_price * 100

    if range_pct > 8 and net_move < range_pct * 0.3:
        return "volatile"
    elif net_move > range_pct * 0.5:
        return "trending"
    else:
        return "ranging"


# ─── Signal Engine ────────────────────────────────────────────


class SignalEngine:
    """
    Unified signal engine that processes real market data
    through multiple analysis modules and outputs actionable
    trade signals with entry, stop loss, and take profit levels.
    """

    def __init__(self):
        # Source weights per asset tier
        self.weights = {
            "major": {
                SignalSource.TECHNICAL: 0.25,
                SignalSource.MOMENTUM: 0.15,
                SignalSource.AMD_SMC: 0.30,
                SignalSource.SENTIMENT: 0.10,
                SignalSource.STAT_ARB: 0.20,
            },
            "liquid_altcoin": {
                SignalSource.TECHNICAL: 0.20,
                SignalSource.MOMENTUM: 0.30,
                SignalSource.AMD_SMC: 0.10,
                SignalSource.SENTIMENT: 0.25,
                SignalSource.STAT_ARB: 0.15,
            },
            "low_cap_meme": {
                SignalSource.TECHNICAL: 0.10,
                SignalSource.MOMENTUM: 0.15,
                SignalSource.AMD_SMC: 0.05,
                SignalSource.SENTIMENT: 0.60,
                SignalSource.STAT_ARB: 0.10,
            },
        }

        # Risk parameters
        self.default_risk_per_trade = 0.02  # 2% of portfolio
        self.min_confidence = 0.35
        self.min_risk_reward = 1.5

        # Signal counter
        self._signal_counter = 0

        logger.info("Signal Engine initialized")

    # ─── Main Entry Point ─────────────────────────────────────

    def generate_signal(
        self,
        symbol: str,
        candles: List[OHLCV],
        asset_tier: str = "major",
        timeframe: str = "1h",
    ) -> Optional[TradeSignal]:
        """
        Generate a unified trade signal from real market data.

        Args:
            symbol: Trading pair (e.g., "BTC/USDT")
            candles: List of OHLCV candles (newest last)
            asset_tier: "major", "liquid_altcoin", or "low_cap_meme"
            timeframe: Candle timeframe

        Returns:
            TradeSignal if conditions met, None otherwise
        """
        if len(candles) < 50:
            return None

        closes = [c.close for c in candles]
        current_price = closes[-1]
        atr = calc_atr(candles)
        regime = detect_market_regime(candles, atr)

        if atr == 0:
            return None

        # Collect signals from all sources
        source_signals = []

        tech_signal = self._analyze_technical(candles, closes, atr)
        source_signals.append(tech_signal)

        momentum_signal = self._analyze_momentum(candles, closes, atr)
        source_signals.append(momentum_signal)

        amd_signal = self._analyze_amd(candles, closes, atr)
        source_signals.append(amd_signal)

        sentiment_signal = self._analyze_sentiment_proxy(candles, closes)
        source_signals.append(sentiment_signal)

        stat_arb_signal = self._analyze_stat_arb_proxy(candles, closes)
        source_signals.append(stat_arb_signal)

        # Aggregate signals
        weights = self.weights.get(asset_tier, self.weights["major"])
        direction, confidence, individual_scores = self._aggregate(
            source_signals, weights
        )

        if direction == SignalDirection.NEUTRAL or confidence < self.min_confidence:
            return None

        # Calculate risk management levels
        entry, sl, tps = self._calculate_levels(direction, current_price, atr, regime)

        risk_pct = abs(entry - sl) / entry * 100
        avg_tp = sum(tp.price for tp in tps) / len(tps) if tps else entry
        rr = abs(avg_tp - entry) / abs(entry - sl) if abs(entry - sl) > 0 else 0

        if rr < self.min_risk_reward:
            return None

        # Volume profile
        recent_volumes = [c.volume for c in candles[-20:]]
        avg_vol = sum(recent_volumes) / len(recent_volumes)
        last_vol = candles[-1].volume
        if last_vol > avg_vol * 1.5:
            volume_profile = "high"
        elif last_vol < avg_vol * 0.5:
            volume_profile = "low"
        else:
            volume_profile = "normal"

        # Position sizing based on tier
        max_sizes = {"major": 10.0, "liquid_altcoin": 5.0, "low_cap_meme": 2.0}
        base_size = (
            self.default_risk_per_trade / (risk_pct / 100) if risk_pct > 0 else 1.0
        )
        position_size_pct = min(base_size * 100, max_sizes.get(asset_tier, 5.0))

        # Signal strength
        if confidence >= 0.85:
            strength = SignalStrength.VERY_STRONG
        elif confidence >= 0.70:
            strength = SignalStrength.STRONG
        elif confidence >= 0.50:
            strength = SignalStrength.MODERATE
        else:
            strength = SignalStrength.WEAK

        # Build notes
        notes = []
        if regime == "trending" and direction == SignalDirection.LONG:
            notes.append("Trending market supports long bias")
        elif regime == "trending" and direction == SignalDirection.SHORT:
            notes.append("Counter-trend short - use tighter stops")
        if volume_profile == "high":
            notes.append("High volume confirms signal strength")
        if asset_tier == "low_cap_meme":
            notes.append("CAUTION: Meme coin - high manipulation risk")

        self._signal_counter += 1
        _now_utc = datetime.now(timezone.utc)
        signal_id = (
            f"SIG-{_now_utc.strftime('%Y%m%d%H%M%S')}-{self._signal_counter:04d}"
        )

        return TradeSignal(
            signal_id=signal_id,
            symbol=symbol,
            timestamp=_now_utc,
            direction=direction,
            source=SignalSource.AGGREGATED,
            strength=strength,
            entry_price=round(entry, 8),
            stop_loss=round(sl, 8),
            take_profits=tps,
            risk_pct=round(risk_pct, 2),
            risk_reward_ratio=round(rr, 2),
            position_size_pct=round(position_size_pct, 2),
            confidence=round(confidence, 3),
            individual_scores=individual_scores,
            timeframe=timeframe,
            volatility=round(atr / current_price * 100, 4),
            volume_profile=volume_profile,
            market_regime=regime,
            notes=notes,
        )

    # ─── Source Analyzers ─────────────────────────────────────

    def _analyze_technical(
        self, candles: List[OHLCV], closes: List[float], atr: float
    ) -> SourceSignal:
        """RSI + MACD + EMA crossover analysis"""
        rsi = calc_rsi(closes)
        macd_line, macd_signal, macd_hist = calc_macd(closes)
        ema9 = calc_ema(closes, 9)
        ema21 = calc_ema(closes, 21)
        ema50 = calc_ema(closes, 50)
        current = closes[-1]

        score = 0.0
        confidence = 0.5

        # RSI
        if rsi < 30:
            score += 0.3
            confidence += 0.1
        elif rsi > 70:
            score -= 0.3
            confidence += 0.1
        elif rsi < 45:
            score += 0.1
        elif rsi > 55:
            score -= 0.1

        # MACD
        if macd_hist > 0 and macd_line > macd_signal:
            score += 0.25
            confidence += 0.05
        elif macd_hist < 0 and macd_line < macd_signal:
            score -= 0.25
            confidence += 0.05

        # EMA alignment
        if ema9 > ema21 > ema50:
            score += 0.25
            confidence += 0.1
        elif ema9 < ema21 < ema50:
            score -= 0.25
            confidence += 0.1

        # Price vs EMAs
        if current > ema21:
            score += 0.1
        else:
            score -= 0.1

        score = max(-1.0, min(1.0, score))
        confidence = min(confidence, 0.95)

        direction = (
            SignalDirection.LONG
            if score > 0.15
            else SignalDirection.SHORT
            if score < -0.15
            else SignalDirection.NEUTRAL
        )

        return SourceSignal(
            source=SignalSource.TECHNICAL,
            direction=direction,
            score=score,
            confidence=confidence,
            metadata={
                "rsi": round(rsi, 1),
                "macd_hist": round(macd_hist, 4),
                "ema_aligned": ema9 > ema21 > ema50,
            },
        )

    def _analyze_momentum(
        self, candles: List[OHLCV], closes: List[float], atr: float
    ) -> SourceSignal:
        """Breakout and momentum analysis"""
        if len(closes) < 20:
            return SourceSignal(SignalSource.MOMENTUM, SignalDirection.NEUTRAL, 0, 0.3)

        current = closes[-1]
        high_20 = max(c.high for c in candles[-20:])
        low_20 = min(c.low for c in candles[-20:])
        range_20 = high_20 - low_20

        # Rate of change
        roc_5 = (current - closes[-6]) / closes[-6] * 100 if len(closes) > 5 else 0
        roc_10 = (current - closes[-11]) / closes[-11] * 100 if len(closes) > 10 else 0

        # Volume momentum
        recent_vol = sum(c.volume for c in candles[-5:]) / 5
        avg_vol = sum(c.volume for c in candles[-20:]) / 20
        vol_ratio = recent_vol / avg_vol if avg_vol > 0 else 1

        score = 0.0
        confidence = 0.4

        # Breakout detection
        if range_20 > 0:
            position_in_range = (current - low_20) / range_20
            if position_in_range > 0.9:  # Near highs - potential breakout
                score += 0.3
                if vol_ratio > 1.3:
                    score += 0.2
                    confidence += 0.15
            elif position_in_range < 0.1:  # Near lows
                score -= 0.3
                if vol_ratio > 1.3:
                    score -= 0.2
                    confidence += 0.15

        # ROC momentum
        if roc_5 > 2:
            score += 0.2
        elif roc_5 < -2:
            score -= 0.2

        if roc_10 > 3 and roc_5 > 0:
            score += 0.15
            confidence += 0.1
        elif roc_10 < -3 and roc_5 < 0:
            score -= 0.15
            confidence += 0.1

        score = max(-1.0, min(1.0, score))
        confidence = min(confidence, 0.95)

        direction = (
            SignalDirection.LONG
            if score > 0.2
            else SignalDirection.SHORT
            if score < -0.2
            else SignalDirection.NEUTRAL
        )

        return SourceSignal(
            source=SignalSource.MOMENTUM,
            direction=direction,
            score=score,
            confidence=confidence,
            metadata={
                "roc_5": round(roc_5, 2),
                "roc_10": round(roc_10, 2),
                "vol_ratio": round(vol_ratio, 2),
            },
        )

    def _analyze_amd(
        self, candles: List[OHLCV], closes: List[float], atr: float
    ) -> SourceSignal:
        """AMD / Smart Money Concepts analysis — enhanced version.

        Detects:
        - Order Blocks (last bearish candle before bullish impulse / vice versa)
        - Fair Value Gaps (imbalance between 3 consecutive candles)
        - Liquidity sweeps (stop hunt below/above recent structure)
        - Market structure: Higher Highs/Lower Lows
        - Range contraction (accumulation/distribution phase)
        """
        if len(candles) < 30:
            return SourceSignal(SignalSource.AMD_SMC, SignalDirection.NEUTRAL, 0, 0.3)

        current = closes[-1]
        score = 0.0
        confidence = 0.4
        meta: Dict = {}

        # ── ICT Killzone filter (UTC) ────────────────────────────
        # London KZ: 07:00–10:00 UTC | NY KZ: 12:00–15:00 UTC
        # Outside Killzones AMD signals are structurally weaker — penalise.
        utc_hour = datetime.now(timezone.utc).hour
        in_london_kz = 7 <= utc_hour < 10
        in_ny_kz = 12 <= utc_hour < 15
        in_killzone = in_london_kz or in_ny_kz

        if not in_killzone:
            # Asia session or off-hours: range contraction is useful info
            # but manipulation + distribution haven't fired yet — reduce weight
            score *= 0.50
            confidence *= 0.80
            meta["killzone"] = "outside"
        else:
            meta["killzone"] = "london" if in_london_kz else "new_york"

        # ── Range contraction (AMD phase detection) ──────────────
        recent_ranges = [(c.high - c.low) for c in candles[-10:]]
        older_ranges = [(c.high - c.low) for c in candles[-30:-10]]
        avg_recent = sum(recent_ranges) / len(recent_ranges)
        avg_older = (
            sum(older_ranges) / len(older_ranges) if older_ranges else avg_recent
        )
        range_contraction = avg_recent / avg_older if avg_older > 0 else 1.0
        meta["range_contraction"] = round(range_contraction, 2)

        in_consolidation = range_contraction < 0.75
        if in_consolidation:
            confidence += 0.08

        # ── Order Block detection ─────────────────────────────────
        # Bullish OB: last bearish candle before a strong bullish impulse (3-bar look-back window)
        # Bearish OB: last bullish candle before a strong bearish impulse
        bullish_ob_count = 0
        bearish_ob_count = 0
        lookback = min(len(candles) - 2, 15)
        for i in range(1, lookback):
            prev = candles[-(i + 1)]
            curr = candles[-i]
            # Strong impulse = body > 0.6 * (high - low) AND body > 1.5 * ATR
            curr_body = abs(curr.close - curr.open)
            curr_range = curr.high - curr.low
            is_strong = (
                curr_range > 0
                and curr_body / curr_range > 0.55
                and curr_body > atr * 0.8
            )

            if is_strong:
                if curr.close > curr.open and prev.close < prev.open:
                    # Last bearish candle before bullish impulse → bullish OB
                    bullish_ob_count += 1
                elif curr.close < curr.open and prev.close > prev.open:
                    # Last bullish candle before bearish impulse → bearish OB
                    bearish_ob_count += 1

        meta["bullish_ob"] = bullish_ob_count > 0
        meta["bearish_ob"] = bearish_ob_count > 0

        if bullish_ob_count > 0:
            score += 0.25 + min(bullish_ob_count - 1, 2) * 0.05
            confidence += 0.1
        if bearish_ob_count > 0:
            score -= 0.25 + min(bearish_ob_count - 1, 2) * 0.05
            confidence += 0.1

        # ── Fair Value Gap detection ──────────────────────────────
        fvg_bullish_count = 0
        fvg_bearish_count = 0
        for i in range(2, min(len(candles), 20)):
            c1 = candles[-(i + 1)]
            c3 = candles[-(i - 1)]
            # Bullish FVG: gap between c1.high and c3.low (c3.low > c1.high)
            if c3.low > c1.high and (c3.low - c1.high) > atr * 0.1:
                fvg_bullish_count += 1
            # Bearish FVG: gap between c3.high and c1.low (c1.low > c3.high)
            elif c1.low > c3.high and (c1.low - c3.high) > atr * 0.1:
                fvg_bearish_count += 1

        meta["fvg_bullish"] = fvg_bullish_count > 0
        meta["fvg_bearish"] = fvg_bearish_count > 0

        if fvg_bullish_count > 0:
            score += 0.15 + min(fvg_bullish_count - 1, 3) * 0.03
            confidence += 0.05
        if fvg_bearish_count > 0:
            score -= 0.15 + min(fvg_bearish_count - 1, 3) * 0.03
            confidence += 0.05

        # ── Liquidity sweep ───────────────────────────────────────
        structure_window = candles[-25:-4]
        if structure_window:
            struct_low = min(c.low for c in structure_window)
            struct_high = max(c.high for c in structure_window)
            recent_5 = candles[-4:-1]

            sweep_low = (
                any(c.low < struct_low for c in recent_5) and current > struct_low
            )
            sweep_high = (
                any(c.high > struct_high for c in recent_5) and current < struct_high
            )
        else:
            sweep_low = sweep_high = False

        meta["sweep_low"] = sweep_low
        meta["sweep_high"] = sweep_high

        if sweep_low:
            score += 0.35  # Stop hunt below → expect reversal up
            confidence += 0.12
        if sweep_high:
            score -= 0.35  # Stop hunt above → expect reversal down
            confidence += 0.12

        # ── Market structure: HH/HL vs LH/LL ─────────────────────
        swing_highs = [candles[-i].high for i in range(1, min(len(candles), 20), 3)]
        swing_lows = [candles[-i].low for i in range(1, min(len(candles), 20), 3)]

        if len(swing_highs) >= 3:
            hh = swing_highs[0] > swing_highs[1] > swing_highs[2]  # Higher highs
            ll = swing_lows[0] < swing_lows[1] < swing_lows[2]  # Lower lows
            hl = swing_lows[0] > swing_lows[1]  # Higher low (bullish)
            lh = swing_highs[0] < swing_highs[1]  # Lower high (bearish)

            if hh and hl:
                score += 0.15
                confidence += 0.05
                meta["structure"] = "bullish"
            elif ll and lh:
                score -= 0.15
                confidence += 0.05
                meta["structure"] = "bearish"
            else:
                meta["structure"] = "mixed"

        score = max(-1.0, min(1.0, score))
        confidence = min(confidence, 0.95)

        direction = (
            SignalDirection.LONG
            if score > 0.2
            else SignalDirection.SHORT
            if score < -0.2
            else SignalDirection.NEUTRAL
        )

        return SourceSignal(
            source=SignalSource.AMD_SMC,
            direction=direction,
            score=score,
            confidence=confidence,
            metadata=meta,
        )

    def _analyze_sentiment_proxy(
        self, candles: List[OHLCV], closes: List[float]
    ) -> SourceSignal:
        """
        Enhanced price-action sentiment proxy using:
        - Volume Delta (buy vs sell pressure via candle close position)
        - CVD-proxy (cumulative volume delta trend)
        - Wick analysis (rejection pressure)
        - Candle body ratio & streak
        """
        if len(candles) < 20:
            return SourceSignal(SignalSource.SENTIMENT, SignalDirection.NEUTRAL, 0, 0.3)

        score = 0.0
        confidence = 0.35
        recent = candles[-15:]
        cvd_trend: float = 0.0
        avg_upper: float = 0.0
        avg_lower: float = 0.0

        # ── Volume Delta proxy ────────────────────────────────────
        # Estimate buy/sell volume by close position within candle range
        # close near high → mostly buying; close near low → mostly selling
        delta_values = []
        for c in recent:
            rng = c.high - c.low
            if rng > 0:
                buy_ratio = (c.close - c.low) / rng  # 0 = all sell, 1 = all buy
                delta = (buy_ratio - 0.5) * 2 * c.volume  # -vol to +vol
            else:
                delta = 0.0
            delta_values.append(delta)

        total_delta = sum(delta_values)
        total_vol = sum(c.volume for c in recent)
        norm_delta = total_delta / total_vol if total_vol > 0 else 0.0  # -1 to +1

        if norm_delta > 0.2:
            score += 0.3
            confidence += 0.08
        elif norm_delta > 0.1:
            score += 0.15
            confidence += 0.04
        elif norm_delta < -0.2:
            score -= 0.3
            confidence += 0.08
        elif norm_delta < -0.1:
            score -= 0.15
            confidence += 0.04

        # ── CVD trend (last 5 vs previous 10) ────────────────────
        cvd_recent = sum(delta_values[-5:])
        cvd_older = sum(delta_values[-15:-5]) if len(delta_values) >= 15 else 0
        if total_vol > 0:
            cvd_trend = (cvd_recent - cvd_older / 2) / total_vol
            if cvd_trend > 0.1:
                score += 0.15
                confidence += 0.05
            elif cvd_trend < -0.1:
                score -= 0.15
                confidence += 0.05

        # ── Wick analysis (rejection pressure) ───────────────────
        upper_wicks = []
        lower_wicks = []
        for c in recent:
            rng = c.high - c.low
            if rng > 0:
                upper_wicks.append((c.high - max(c.open, c.close)) / rng)
                lower_wicks.append((min(c.open, c.close) - c.low) / rng)

        if upper_wicks and lower_wicks:
            avg_upper = sum(upper_wicks) / len(upper_wicks)
            avg_lower = sum(lower_wicks) / len(lower_wicks)
            wick_diff = avg_lower - avg_upper  # positive = more lower wicks = bullish
            if wick_diff > 0.1:
                score += 0.1
                confidence += 0.03
            elif wick_diff < -0.1:
                score -= 0.1
                confidence += 0.03

        # ── Candle body streak ────────────────────────────────────
        streak = 0
        for c in reversed(recent[-8:]):
            if c.close > c.open:
                if streak >= 0:
                    streak += 1
                else:
                    break
            else:
                if streak <= 0:
                    streak -= 1
                else:
                    break

        if abs(streak) >= 4:
            score += 0.1 * (1 if streak > 0 else -1)
            confidence += 0.04

        score = max(-1.0, min(1.0, score))
        confidence = min(confidence, 0.88)

        direction = (
            SignalDirection.LONG
            if score > 0.15
            else SignalDirection.SHORT
            if score < -0.15
            else SignalDirection.NEUTRAL
        )

        return SourceSignal(
            source=SignalSource.SENTIMENT,
            direction=direction,
            score=score,
            confidence=confidence,
            metadata={
                "norm_delta": round(norm_delta, 3),
                "cvd_trend": round(cvd_trend, 3),
                "wick_diff": round(avg_lower - avg_upper, 3),
                "streak": streak,
            },
        )

    def _analyze_stat_arb_proxy(
        self, candles: List[OHLCV], closes: List[float]
    ) -> SourceSignal:
        """
        Mean reversion / z-score based analysis.
        Acts as a simplified stat arb signal for single assets.
        """
        if len(closes) < 50:
            return SourceSignal(SignalSource.STAT_ARB, SignalDirection.NEUTRAL, 0, 0.3)

        current = closes[-1]
        mean = sum(closes[-50:]) / 50
        std = (sum((p - mean) ** 2 for p in closes[-50:]) / 50) ** 0.5

        if std == 0:
            return SourceSignal(SignalSource.STAT_ARB, SignalDirection.NEUTRAL, 0, 0.3)

        z_score = (current - mean) / std

        score = 0.0
        confidence = 0.4

        # Mean reversion signals
        if z_score < -2.0:
            score = 0.4
            confidence = 0.65
        elif z_score < -1.5:
            score = 0.25
            confidence = 0.55
        elif z_score > 2.0:
            score = -0.4
            confidence = 0.65
        elif z_score > 1.5:
            score = -0.25
            confidence = 0.55
        elif abs(z_score) < 0.5:
            score = 0.0
            confidence = 0.3

        direction = (
            SignalDirection.LONG
            if score > 0.15
            else SignalDirection.SHORT
            if score < -0.15
            else SignalDirection.NEUTRAL
        )

        return SourceSignal(
            source=SignalSource.STAT_ARB,
            direction=direction,
            score=score,
            confidence=confidence,
            metadata={
                "z_score": round(z_score, 2),
                "mean_50": round(mean, 2),
                "std_50": round(std, 2),
            },
        )

    # ─── Aggregation ──────────────────────────────────────────

    def _aggregate(
        self,
        signals: List[SourceSignal],
        weights: Dict[SignalSource, float],
    ) -> Tuple[SignalDirection, float, Dict[str, float]]:
        """
        Weighted signal aggregation with agreement bonus.
        """
        weighted_score = 0.0
        total_weight = 0.0
        individual_scores = {}

        for sig in signals:
            w = weights.get(sig.source, 0.1)
            weighted_score += sig.score * sig.confidence * w
            total_weight += w
            individual_scores[sig.source.value] = round(sig.score, 3)

        if total_weight == 0:
            return SignalDirection.NEUTRAL, 0, individual_scores

        composite = weighted_score / total_weight

        # Agreement bonus: if most sources agree, boost confidence
        directions = [
            s.direction for s in signals if s.direction != SignalDirection.NEUTRAL
        ]
        if directions:
            dominant = max(set(directions), key=directions.count)
            agreement_ratio = directions.count(dominant) / len(directions)
        else:
            agreement_ratio = 0
            dominant = SignalDirection.NEUTRAL

        # Confidence = weighted average of per-source confidences (not synthetic)
        weighted_conf = 0.0
        for sig in signals:
            w = weights.get(sig.source, 0.1)
            weighted_conf += sig.confidence * w
        base_confidence = weighted_conf / total_weight if total_weight > 0 else 0.0

        # Agreement bonus: unanimous sources get +10%, majority get +5%
        if agreement_ratio == 1.0 and len(directions) >= 3:
            base_confidence = min(base_confidence + 0.10, 0.95)
        elif agreement_ratio >= 0.75:
            base_confidence = min(base_confidence + 0.05, 0.95)
        # Disagreement penalty: if sources are split, reduce confidence
        elif agreement_ratio < 0.5:
            base_confidence *= 0.85

        # Direction from composite score — require stronger threshold to avoid noise
        if abs(composite) < 0.12:
            direction = SignalDirection.NEUTRAL
        elif composite > 0:
            direction = SignalDirection.LONG
        else:
            direction = SignalDirection.SHORT

        return direction, round(base_confidence, 3), individual_scores

    # ─── Risk Management / Level Calculation ──────────────────

    def _calculate_levels(
        self,
        direction: SignalDirection,
        price: float,
        atr: float,
        regime: str,
    ) -> Tuple[float, float, List[TakeProfit]]:
        """
        Calculate entry, stop loss, and take profit levels.

        SL uses ATR-based distance:
          - Trending: 1.5x ATR (tighter, riding the trend)
          - Ranging:  2.0x ATR (wider, allow for noise)
          - Volatile: 2.5x ATR (widest, avoid whipsaws)

        TP uses multi-level partial close:
          - TP1: 1.5x risk distance (close 40%)
          - TP2: 3.0x risk distance (close 35%)
          - TP3: 5.0x risk distance (close 25%)
        """
        sl_multipliers = {
            "trending": 1.5,
            "ranging": 2.0,
            "volatile": 2.5,
            "unknown": 2.0,
        }
        sl_mult = sl_multipliers.get(regime, 2.0)
        sl_distance = atr * sl_mult

        if direction == SignalDirection.LONG:
            entry = price
            sl = price - sl_distance
            tps = [
                TakeProfit(
                    price=round(price + sl_distance * 1.5, 8),
                    percentage=0.40,
                    r_multiple=1.5,
                ),
                TakeProfit(
                    price=round(price + sl_distance * 3.0, 8),
                    percentage=0.35,
                    r_multiple=3.0,
                ),
                TakeProfit(
                    price=round(price + sl_distance * 5.0, 8),
                    percentage=0.25,
                    r_multiple=5.0,
                ),
            ]
        elif direction == SignalDirection.SHORT:
            entry = price
            sl = price + sl_distance
            tps = [
                TakeProfit(
                    price=round(price - sl_distance * 1.5, 8),
                    percentage=0.40,
                    r_multiple=1.5,
                ),
                TakeProfit(
                    price=round(price - sl_distance * 3.0, 8),
                    percentage=0.35,
                    r_multiple=3.0,
                ),
                TakeProfit(
                    price=round(price - sl_distance * 5.0, 8),
                    percentage=0.25,
                    r_multiple=5.0,
                ),
            ]
        else:
            entry = price
            sl = price
            tps = []

        return entry, round(sl, 8), tps


# ─── Singleton ────────────────────────────────────────────────

signal_engine = SignalEngine()
