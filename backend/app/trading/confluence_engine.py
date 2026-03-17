"""
Confluence Engine
=================
Combines signals from four independent engines into a single 0–100 score:

  1. AMD  (Accumulation / Manipulation / Distribution)          — weight 40 pts
  2. OFI  (Multi-level Order Flow Imbalance, Cont et al. 2021)  — weight 25 pts
  3. Microstructure (VAMP spread, A-S reservation price)         — weight 20 pts
  4. StatArb  (Engle-Granger cointegration + Kalman Z-score)    — weight 15 pts

Score interpretation:
  ≥ 75 : High-confidence signal  → push notification threshold
  50–74: Moderate signal
  25–49: Weak signal
  < 25 : Noise / no signal
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from app.core.logging import get_logger
from app.trading.market_microstructure import analyze_microstructure_live
from app.trading.statistical_arbitrage import (
    DEFAULT_PAIRS,
    analyze_stat_arb_live,
)

logger = get_logger(__name__)

# ── Weights (must sum to 100) ─────────────────────────────────────────────────
W_AMD          = 40
W_OFI          = 25
W_MICRO        = 20
W_STAT_ARB     = 15

PUSH_THRESHOLD = 75   # score ≥ this triggers push notification


@dataclass
class EngineContribution:
    name:        str
    score:       float          # 0–100 within its own engine
    weighted:    float          # contribution to final 0–100
    direction:   str            # 'long' | 'short' | 'neutral'
    sources:     List[str]      # human-readable reasons
    raw:         Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConfluenceResult:
    symbol:          str
    timestamp:       str
    confluence_score: float          # 0–100
    direction:       str             # 'long' | 'short' | 'neutral'
    signal_strength: str             # 'strong' | 'moderate' | 'weak' | 'noise'
    should_notify:   bool
    engines:         List[EngineContribution]
    sources:         List[str]       # aggregated from all engines
    entry_price:     Optional[float]
    stop_loss:       Optional[float]
    take_profit_1:   Optional[float]
    take_profit_2:   Optional[float]


# ── Score helpers ─────────────────────────────────────────────────────────────

def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def _strength_label(score: float) -> str:
    if score >= 75: return "strong"
    if score >= 50: return "moderate"
    if score >= 25: return "weak"
    return "noise"


def _majority_direction(contributions: List[EngineContribution]) -> str:
    weights = {"long": 0.0, "short": 0.0, "neutral": 0.0}
    for c in contributions:
        weights[c.direction] = weights.get(c.direction, 0.0) + c.weighted
    return max(weights, key=lambda k: weights[k])


# ── AMD scorer ────────────────────────────────────────────────────────────────

def _score_amd(amd_data: Dict[str, Any]) -> EngineContribution:
    """
    Extract score from AMD analysis result.
    AMD already returns a confidence (0–1) and a signal dict.
    """
    sources: List[str] = []
    direction = "neutral"
    raw_score = 0.0

    try:
        signal    = amd_data.get("signal") or {}
        phase     = amd_data.get("current_phase", "none")
        conf      = float(signal.get("confidence", 0.0))
        sig_type  = signal.get("type", "")         # 'long' | 'short'
        conf_score= int(amd_data.get("confluence_score") or 0)

        # Base: AMD confidence → 0-60, confluence_score → 0-40, combined 0-100
        raw_score = _clamp(conf * 60 + conf_score * 0.4)

        if sig_type in ("long", "short"):
            direction = sig_type
            sources.append(f"AMD {sig_type.upper()} signal (conf {conf:.2f})")

        if phase not in ("none", ""):
            sources.append(f"AMD phase: {phase}")

        # OBs & FVGs boost
        obs  = amd_data.get("order_blocks", [])
        fvgs = amd_data.get("fair_value_gaps", [])
        if obs:
            sources.append(f"{len(obs)} order block(s)")
            raw_score = _clamp(raw_score + min(len(obs) * 3, 12))
        if fvgs:
            unfilled = [f for f in fvgs if not f.get("filled")]
            if unfilled:
                sources.append(f"{len(unfilled)} unfilled FVG(s)")
                raw_score = _clamp(raw_score + min(len(unfilled) * 2, 8))

        # Liquidity pools
        pools = amd_data.get("liquidity_pools", [])
        unswept = [p for p in pools if not p.get("swept")]
        if unswept:
            sources.append(f"{len(unswept)} unswept liquidity pool(s)")

    except Exception as exc:
        logger.debug("AMD scoring error: %s", exc)

    weighted = raw_score * W_AMD / 100
    return EngineContribution(
        name="AMD", score=raw_score, weighted=weighted,
        direction=direction, sources=sources, raw=amd_data,
    )


# ── OFI scorer ────────────────────────────────────────────────────────────────

def _score_ofi(micro_data: Dict[str, Any]) -> EngineContribution:
    """
    OFI sub-score — works with a single orderbook snapshot.
    Primary signal: static OBI (bid_vol - ask_vol) / total
    Secondary:      integrated OFI (if history available, else 0)
    Tertiary:       micro_price vs mid_price divergence
    """
    sources: List[str] = []
    direction = "neutral"
    raw_score = 50.0   # neutral baseline

    try:
        ofi      = micro_data.get("ofi", {})
        obi      = float(micro_data.get("static_obi", 0.0))      # −1 … +1, always available
        ofi_I    = float(ofi.get("integrated", 0.0))             # 0 until PCA warms up
        ofi_best = float(ofi.get("best_level", 0.0))             # single-snapshot delta
        mid      = float(micro_data.get("mid_price", 1.0))
        micro_p  = float(micro_data.get("micro_price", mid))

        # ── Primary: static OBI ──────────────────────────────────────
        # OBI > 0 → more bids → buy pressure; < 0 → more asks → sell pressure
        raw_score = _clamp(50.0 + obi * 50)   # maps −1…+1 → 0…100

        if obi > 0.15:
            direction = "long"
            sources.append(f"OBI {obi:+.3f} — bid-side dominance")
        elif obi < -0.15:
            direction = "short"
            sources.append(f"OBI {obi:+.3f} — ask-side dominance")
        else:
            direction = "neutral"
            sources.append(f"OBI {obi:+.3f} — balanced book")

        # ── Secondary: integrated OFI (if meaningful) ─────────────────
        if abs(ofi_I) > 0.1:
            boost = np.sign(ofi_I) * min(abs(ofi_I) * 15, 15)
            raw_score = _clamp(raw_score + boost)
            sources.append(f"Integrated OFI {ofi_I:+.4f} (PCA)")

        # ── Tertiary: micro-price bias ─────────────────────────────────
        if mid > 0:
            micro_diff = (micro_p - mid) / mid
            if abs(micro_diff) > 1e-5:
                bias = np.sign(micro_diff) * min(abs(micro_diff) * 100000, 10)
                raw_score = _clamp(raw_score + bias)
                if micro_diff > 0:
                    sources.append(f"Micro-price {micro_p:.4f} > mid (buy)")
                else:
                    sources.append(f"Micro-price {micro_p:.4f} < mid (sell)")

        raw_score = _clamp(raw_score)

    except Exception as exc:
        logger.debug("OFI scoring error: %s", exc)

    weighted = raw_score * W_OFI / 100
    return EngineContribution(
        name="OFI", score=raw_score, weighted=weighted,
        direction=direction, sources=sources, raw=micro_data,
    )


# ── Microstructure scorer ─────────────────────────────────────────────────────

def _score_microstructure(micro_data: Dict[str, Any]) -> EngineContribution:
    """
    Uses VAMP vs mid-price divergence and Avellaneda-Stoikov quotes.
    """
    sources: List[str] = []
    direction = "neutral"
    raw_score = 50.0   # start neutral

    try:
        mid   = float(micro_data.get("mid_price", 0.0))
        vamp  = float(micro_data.get("vamp", mid))
        micro = float(micro_data.get("micro_price", mid))
        as_   = micro_data.get("avellaneda_stoikov", {})
        a_bid = float(as_.get("optimal_bid", mid))
        a_ask = float(as_.get("optimal_ask", mid))
        liq   = float(micro_data.get("liquidity_ratio", 0.0))

        if mid <= 0:
            raise ValueError("zero mid price")

        vamp_diff = (vamp - mid) / mid   # positive = VAMP above mid → buy signal
        micro_diff= (micro - mid) / mid

        # VAMP bias
        if abs(vamp_diff) > 0.0002:
            if vamp_diff > 0:
                direction = "long"
                raw_score = _clamp(50 + vamp_diff * 50000)
                sources.append(f"VAMP {vamp:.2f} > mid {mid:.2f} (buy bias)")
            else:
                direction = "short"
                raw_score = _clamp(50 + vamp_diff * 50000)
                sources.append(f"VAMP {vamp:.2f} < mid {mid:.2f} (sell bias)")

        # A-S reservation: if mid above ask → overpriced → short
        if mid > a_ask * 1.001:
            direction = "short"
            raw_score = _clamp(raw_score + 15)
            sources.append("Price above A-S optimal ask (short bias)")
        elif mid < a_bid * 0.999:
            direction = "long"
            raw_score = _clamp(raw_score + 15)
            sources.append("Price below A-S optimal bid (long bias)")

        # Tight spread → high liquidity → higher confidence
        if liq < 0.0005:
            raw_score = _clamp(raw_score + 10)
            sources.append(f"Tight spread ({liq:.5f}) → high liquidity")

    except Exception as exc:
        logger.debug("Microstructure scoring error: %s", exc)

    weighted = raw_score * W_MICRO / 100
    return EngineContribution(
        name="Microstructure", score=raw_score, weighted=weighted,
        direction=direction, sources=sources, raw=micro_data,
    )


# ── StatArb scorer ────────────────────────────────────────────────────────────

def _score_stat_arb(stat_arb_results: List[Dict[str, Any]], symbol: str) -> EngineContribution:
    """
    Scan statarb results for the target symbol and score based on z-score,
    cointegration strength, and Kalman hedge ratio stability.
    """
    sources: List[str] = []
    direction = "neutral"
    raw_score = 20.0   # baseline — statarb is supplementary

    sym = symbol.replace("/", "").upper()
    relevant = [r for r in stat_arb_results
                if sym in (r.get("symbol_a", ""), r.get("symbol_b", ""))]

    try:
        if not relevant:
            sources.append("No cointegrated pair found for this symbol")
            return EngineContribution(
                name="StatArb", score=raw_score, weighted=raw_score * W_STAT_ARB / 100,
                direction=direction, sources=sources,
            )

        # Use best pair (strongest cointegration)
        best = min(relevant, key=lambda r: r.get("cointegration", {}).get("p_value", 1.0))
        coint = best.get("cointegration", {})
        spread= best.get("spread", {})
        sig   = best.get("signal", {})
        z     = float(spread.get("z_score", 0.0))

        if coint.get("is_cointegrated"):
            sources.append(f"Cointegrated with {best.get('symbol_b') if sym == best.get('symbol_a') else best.get('symbol_a')} "
                           f"(p={coint.get('p_value', 1.0):.3f})")
            half = float(coint.get("half_life_bars", 999))
            if half <= 20:
                raw_score += 30
                sources.append(f"Fast mean reversion (t½={half:.1f} bars)")
            elif half <= 50:
                raw_score += 15

        # Z-score signal
        if abs(z) >= 2.0:
            raw_score = _clamp(raw_score + min(abs(z) * 8, 40))
            if z > 2.0:   # spread above mean → short spread → direction depends on which leg
                sig_type = sig.get("type", "SHORT_A_LONG_B")
                direction = "short" if sym == best.get("symbol_a") else "long"
                sources.append(f"StatArb z-score {z:+.2f} → {sig_type}")
            elif z < -2.0:
                direction = "long" if sym == best.get("symbol_a") else "short"
                sources.append(f"StatArb z-score {z:+.2f} → LONG_A_SHORT_B")

        raw_score = _clamp(raw_score)

    except Exception as exc:
        logger.debug("StatArb scoring error: %s", exc)

    weighted = raw_score * W_STAT_ARB / 100
    return EngineContribution(
        name="StatArb", score=raw_score, weighted=weighted,
        direction=direction, sources=sources,
    )


# ── Main async entry point ────────────────────────────────────────────────────

async def analyze_confluence(
    symbol: str,
    timeframe: str,
    amd_detector,
    binance_ws,
) -> ConfluenceResult:
    """
    Run all four engines in parallel, combine into one ConfluenceResult.

    Parameters
    ----------
    symbol      : e.g. 'BTC/USDT'
    timeframe   : e.g. '1h'
    amd_detector: instance of AMDDetector
    binance_ws  : instance of BinanceWebSocketService
    """
    sym_slash = symbol if "/" in symbol else symbol.replace("USDT", "/USDT")
    sym_plain = symbol.replace("/", "").upper()

    # ── Run engines in parallel ────────────────────────────────────────────
    amd_task   = asyncio.create_task(amd_detector.analyze_symbol(sym_slash, timeframe))
    micro_task = asyncio.create_task(analyze_microstructure_live(sym_slash, binance_ws))
    stat_task  = asyncio.create_task(
        _scan_relevant_pairs(sym_plain, binance_ws, timeframe)
    )

    amd_data, micro_data, stat_results = await asyncio.gather(
        amd_task, micro_task, stat_task, return_exceptions=True
    )

    # Default fallbacks on error
    if isinstance(amd_data, Exception):
        logger.warning("AMD failed: %s", amd_data)
        amd_data = {}
    if isinstance(micro_data, Exception):
        logger.warning("Microstructure failed: %s", micro_data)
        micro_data = {}
    if isinstance(stat_results, Exception):
        logger.warning("StatArb failed: %s", stat_results)
        stat_results = []

    # ── Score each engine ──────────────────────────────────────────────────
    c_amd   = _score_amd(amd_data)
    c_ofi   = _score_ofi(micro_data)
    c_micro = _score_microstructure(micro_data)
    c_stat  = _score_stat_arb(stat_results, symbol)

    contributions = [c_amd, c_ofi, c_micro, c_stat]

    # ── Aggregate ──────────────────────────────────────────────────────────
    total_score = _clamp(sum(c.weighted for c in contributions))
    direction   = _majority_direction(contributions)
    strength    = _strength_label(total_score)
    should_push = total_score >= PUSH_THRESHOLD

    all_sources: List[str] = []
    for c in contributions:
        for s in c.sources:
            all_sources.append(f"[{c.name}] {s}")

    # Entry / SL / TP from AMD signal (most precise levels)
    amd_sig    = amd_data.get("signal") or {}
    entry      = amd_sig.get("entry_price")
    sl         = amd_sig.get("stop_loss")
    tps        = amd_sig.get("take_profit", [None, None])
    tp1        = tps[0] if tps else None
    tp2        = tps[1] if len(tps) > 1 else None

    return ConfluenceResult(
        symbol           = symbol,
        timestamp        = datetime.now().isoformat(),
        confluence_score = round(total_score, 1),
        direction        = direction,
        signal_strength  = strength,
        should_notify    = should_push,
        engines          = contributions,
        sources          = all_sources,
        entry_price      = entry,
        stop_loss        = sl,
        take_profit_1    = tp1,
        take_profit_2    = tp2,
    )


async def _scan_relevant_pairs(
    sym: str, binance_ws, interval: str
) -> List[Dict[str, Any]]:
    """Only scan pairs that include the target symbol."""
    relevant = [(a, b) for a, b in DEFAULT_PAIRS if sym in (a, b)]
    if not relevant:
        relevant = DEFAULT_PAIRS[:3]   # fallback: always scan top-3
    tasks = [analyze_stat_arb_live(a, b, binance_ws, interval, 200) for a, b in relevant]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return [r for r in results if isinstance(r, dict)]


def confluence_to_dict(result: ConfluenceResult) -> Dict[str, Any]:
    """Serialise ConfluenceResult → JSON-safe dict."""
    return {
        "symbol":           result.symbol,
        "timestamp":        result.timestamp,
        "confluence_score": result.confluence_score,
        "direction":        result.direction,
        "signal_strength":  result.signal_strength,
        "should_notify":    result.should_notify,
        "sources":          result.sources,
        "entry_price":      result.entry_price,
        "stop_loss":        result.stop_loss,
        "take_profit_1":    result.take_profit_1,
        "take_profit_2":    result.take_profit_2,
        "engines": [
            {
                "name":      c.name,
                "score":     round(c.score, 1),
                "weighted":  round(c.weighted, 1),
                "direction": c.direction,
                "sources":   c.sources,
            }
            for c in result.engines
        ],
    }
