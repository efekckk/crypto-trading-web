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
from datetime import datetime, timedelta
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
    """Calculate RSI"""
    if len(prices) < period + 1:
        return 50.0
    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    recent = deltas[-period:]
    gains = [d for d in recent if d > 0]
    losses = [-d for d in recent if d < 0]
    avg_gain = sum(gains) / period if gains else 0.0001
    avg_loss = sum(losses) / period if losses else 0.0001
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
    """Calculate MACD line, signal, histogram"""
    ema12 = calc_ema(prices, 12)
    ema26 = calc_ema(prices, 26)
    macd_line = ema12 - ema26
    # Simplified signal line
    if len(prices) >= 35:
        macd_values = []
        for i in range(26, len(prices)):
            e12 = calc_ema(prices[: i + 1], 12)
            e26 = calc_ema(prices[: i + 1], 26)
            macd_values.append(e12 - e26)
        signal = calc_ema(macd_values, 9)
    else:
        signal = macd_line * 0.9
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
        signal_id = (
            f"SIG-{datetime.now().strftime('%Y%m%d%H%M%S')}-{self._signal_counter:04d}"
        )

        return TradeSignal(
            signal_id=signal_id,
            symbol=symbol,
            timestamp=datetime.now(),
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
        """AMD / Smart Money Concepts analysis"""
        if len(candles) < 30:
            return SourceSignal(SignalSource.AMD_SMC, SignalDirection.NEUTRAL, 0, 0.3)

        current = closes[-1]
        score = 0.0
        confidence = 0.4

        # Phase detection: look for consolidation then breakout pattern
        # Consolidation = low ATR relative to recent history
        recent_ranges = [(c.high - c.low) for c in candles[-10:]]
        older_ranges = [(c.high - c.low) for c in candles[-30:-10]]
        avg_recent_range = sum(recent_ranges) / len(recent_ranges)
        avg_older_range = (
            sum(older_ranges) / len(older_ranges) if older_ranges else avg_recent_range
        )

        # Accumulation: decreasing range (consolidation)
        range_contraction = (
            avg_recent_range / avg_older_range if avg_older_range > 0 else 1
        )

        # Order block detection (simplified): look for strong reversal candles
        bullish_ob = False
        bearish_ob = False
        for i in range(-5, -1):
            if i + 1 < 0 and abs(i) <= len(candles):
                c = candles[i]
                c_next = candles[i + 1]
                body = abs(c.close - c.open)
                wick = c.high - c.low
                if wick > 0 and body / wick > 0.6:
                    if c.close > c.open and c_next.close > c.high:
                        bullish_ob = True
                    elif c.close < c.open and c_next.close < c.low:
                        bearish_ob = True

        # Fair Value Gap detection (simplified)
        fvg_bullish = False
        fvg_bearish = False
        for i in range(-4, -1):
            if abs(i) + 2 <= len(candles):
                c1, c2, c3 = candles[i - 1], candles[i], candles[i + 1]
                if c3.low > c1.high:  # Bullish FVG
                    fvg_bullish = True
                elif c3.high < c1.low:  # Bearish FVG
                    fvg_bearish = True

        # Liquidity sweep: price briefly breaks a level then reverses
        prev_low = min(c.low for c in candles[-20:-5])
        prev_high = max(c.high for c in candles[-20:-5])
        sweep_low = any(c.low < prev_low for c in candles[-5:-1]) and current > prev_low
        sweep_high = (
            any(c.high > prev_high for c in candles[-5:-1]) and current < prev_high
        )

        # Score building
        if range_contraction < 0.7:  # Accumulation detected
            confidence += 0.1
            if bullish_ob or fvg_bullish:
                score += 0.35
                confidence += 0.15
            if bearish_ob or fvg_bearish:
                score -= 0.35
                confidence += 0.15

        if sweep_low:
            score += 0.3  # Liquidity grab below, expect reversal up
            confidence += 0.1
        if sweep_high:
            score -= 0.3  # Liquidity grab above, expect reversal down
            confidence += 0.1

        if bullish_ob and not sweep_high:
            score += 0.15
        if bearish_ob and not sweep_low:
            score -= 0.15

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
            metadata={
                "range_contraction": round(range_contraction, 2),
                "bullish_ob": bullish_ob,
                "bearish_ob": bearish_ob,
                "fvg_bullish": fvg_bullish,
                "fvg_bearish": fvg_bearish,
                "sweep_low": sweep_low,
                "sweep_high": sweep_high,
            },
        )

    def _analyze_sentiment_proxy(
        self, candles: List[OHLCV], closes: List[float]
    ) -> SourceSignal:
        """
        Price-action based sentiment proxy.
        Uses volume patterns and candle structure as sentiment indicators
        when real sentiment data is unavailable.
        """
        if len(candles) < 20:
            return SourceSignal(SignalSource.SENTIMENT, SignalDirection.NEUTRAL, 0, 0.3)

        score = 0.0
        confidence = 0.35

        # Buy/sell pressure from candle bodies
        recent = candles[-10:]
        bullish_candles = sum(1 for c in recent if c.close > c.open)
        bearish_candles = len(recent) - bullish_candles

        if bullish_candles >= 7:
            score += 0.3
            confidence += 0.1
        elif bearish_candles >= 7:
            score -= 0.3
            confidence += 0.1

        # Volume on up vs down candles
        up_volume = sum(c.volume for c in recent if c.close >= c.open)
        down_volume = sum(c.volume for c in recent if c.close < c.open)
        total_vol = up_volume + down_volume

        if total_vol > 0:
            vol_ratio = up_volume / total_vol
            if vol_ratio > 0.65:
                score += 0.2
                confidence += 0.05
            elif vol_ratio < 0.35:
                score -= 0.2
                confidence += 0.05

        # Consecutive candle direction (momentum of sentiment)
        streak = 0
        for c in reversed(recent):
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
            score += 0.15 * np.sign(streak)
            confidence += 0.05

        score = max(-1.0, min(1.0, score))
        confidence = min(confidence, 0.85)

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
                "bullish_ratio": round(bullish_candles / 10, 1),
                "vol_up_ratio": round(
                    up_volume / total_vol if total_vol > 0 else 0.5, 2
                ),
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

        # Base confidence from composite strength + agreement
        base_confidence = min(abs(composite), 1.0) * 0.6 + agreement_ratio * 0.4

        # Direction from composite score
        if abs(composite) < 0.1:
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
