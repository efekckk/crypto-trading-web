"""
Market Microstructure Analysis — Cont, Cucuringu & Zhang (2021)
"Price Impact of Order Flow Imbalance: Multi-level, Cross-sectional and Forecasting"

Implements:
  - Multi-level OFI  (Eq. 2 in paper)
  - Integrated OFI via PCA  (Eq. 10 — first principal component)
  - Normalized OFI  (Eq. 3)
  - VAMP  (volume-adjusted mid price, multi-level weighted)
  - Micro-price  (best-level volume-weighted mid)
  - Static OBI  (static order book imbalance)
  - Price-impact signal  (PI[1] model: r ~ β × ofi¹)
  - Avellaneda-Stoikov reservation price & optimal spread
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from app.core.logging import get_logger

logger = get_logger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
MAX_LEVELS     = 10          # Number of LOB levels used (paper uses M=10)
PCA_WINDOW     = 180         # 30 min × 6 buckets / min  (paper: 30-min window, 10s buckets)
OFI_HISTORY    = 500         # Rolling window for OFI series
BETA_WINDOW    = 30          # Buckets for rolling PI[1] regression


# ─── Data-classes ─────────────────────────────────────────────────────────────

@dataclass
class LOBSnapshot:
    """Single limit-order-book snapshot."""
    timestamp:        datetime
    symbol:           str
    bids:             List[Tuple[float, float]]   # [(price, qty), …] best-first
    asks:             List[Tuple[float, float]]   # [(price, qty), …] best-first
    mid_price:        float
    spread:           float
    total_bid_volume: float
    total_ask_volume: float


@dataclass
class MultiLevelOFI:
    """Per-level OFI values and derived integrated OFI."""
    levels:       List[float]          # ofi¹ … ofi^M (raw, un-normalized)
    normalized:   List[float]          # ofi^m / Q_M  (Eq. 3)
    integrated:   float                # ofi^I = w₁ᵀ × [ofi¹…ofi^M] / ‖w₁‖₁  (Eq. 10)
    best_level:   float                # ofi¹  (convenience)
    timestamp:    datetime             = field(default_factory=datetime.now)


@dataclass
class MicrostructureMetrics:
    """All microstructure metrics for one snapshot."""
    ofi:              MultiLevelOFI
    static_obi:       float            # (bid_vol − ask_vol) / (bid_vol + ask_vol)
    micro_price:      float            # volume-weighted mid (best level)
    vamp:             float            # multi-level volume-adjusted mid price
    liquidity_ratio:  float            # spread / mid
    price_impact_est: float            # β̂ × ofi^I  (forward return estimate)
    effective_spread: float
    pressure:         str              # 'buy' | 'sell' | 'neutral'
    pressure_score:   float            # −1 … +1


@dataclass
class InventoryState:
    position:          float
    cash:              float
    reservation_price: float
    optimal_bid:       float
    optimal_ask:       float
    inventory_risk:    float


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _build_snapshot(raw: Dict[str, Any]) -> LOBSnapshot:
    """Convert raw exchange order-book dict → LOBSnapshot."""
    bids = [(float(p), float(q)) for p, q in (raw.get("bids") or [])[:MAX_LEVELS]]
    asks = [(float(p), float(q)) for p, q in (raw.get("asks") or [])[:MAX_LEVELS]]
    if not bids or not asks:
        raise ValueError("Empty order book")
    mid   = (bids[0][0] + asks[0][0]) / 2
    sprd  = asks[0][0] - bids[0][0]
    return LOBSnapshot(
        timestamp        = datetime.now(),
        symbol           = raw.get("symbol", ""),
        bids             = bids,
        asks             = asks,
        mid_price        = mid,
        spread           = sprd,
        total_bid_volume = sum(q for _, q in bids),
        total_ask_volume = sum(q for _, q in asks),
    )

# keep old name for backward compat
create_orderbook_snapshot = _build_snapshot


# ─── Core OFI calculator ──────────────────────────────────────────────────────

def _level_ofi(prev: LOBSnapshot, curr: LOBSnapshot, level: int) -> float:
    """
    OFI^m  (Eq. 2, Cont et al. 2021)

    ΔBid contribution:
        +q^b_m   if P^b_m ≥ P^b_m(prev)
        −q^b_m(prev)  if P^b_m < P^b_m(prev)

    ΔAsk contribution:
        −q^a_m   if P^a_m ≤ P^a_m(prev)
        +q^a_m(prev)  if P^a_m > P^a_m(prev)

    Returns OFI^m = ΔBid − ΔAsk
    """
    def _side(prev_side, curr_side, is_bid: bool) -> float:
        if level >= len(curr_side) or level >= len(prev_side):
            return 0.0
        pp, pq = prev_side[level]
        cp, cq = curr_side[level]
        if is_bid:
            if cp >= pp:   return  cq
            else:          return -pq
        else:              # ask
            if cp <= pp:   return -cq
            else:          return  pq

    delta_bid = _side(prev.bids, curr.bids, True)
    delta_ask = _side(prev.asks, curr.asks, False)
    return delta_bid - delta_ask


# ─── Main analyzer ────────────────────────────────────────────────────────────

class MarketMicrostructureAnalyzer:
    """
    Multi-level OFI analyzer following Cont, Cucuringu & Zhang (2021).

    Usage:
        analyzer = MarketMicrostructureAnalyzer()
        metrics  = analyzer.update(raw_orderbook_dict)
    """

    def __init__(self, max_depth: int = MAX_LEVELS, lookback_window: int = OFI_HISTORY):
        self.max_depth       = max_depth
        self.lookback_window = lookback_window

        self._snapshots: deque[LOBSnapshot]         = deque(maxlen=lookback_window)
        self._ofi_matrix: deque[List[float]]        = deque(maxlen=PCA_WINDOW)
        self._mid_prices:  deque[float]             = deque(maxlen=OFI_HISTORY)
        self._ofi_I_series: deque[float]            = deque(maxlen=BETA_WINDOW + 1)
        self._ret_series:   deque[float]            = deque(maxlen=BETA_WINDOW + 1)

        # PCA first principal vector (updated every PCA_WINDOW ticks)
        self._pca_w1: Optional[np.ndarray] = None
        self._pca_counter: int = 0

        # Rolling PI[1] beta: r_t = α + β × ofi^I_t
        self._beta_hat: float = 0.0

        # Avellaneda-Stoikov params
        self._gamma  = 0.1
        self._sigma  = 0.02
        self._k      = 1.5
        self._T      = 1.0
        self._q      = 0.0        # inventory

        logger.info("MarketMicrostructureAnalyzer initialised (M=%d levels)", max_depth)

    # ── Public ────────────────────────────────────────────────────────────────

    def update(self, raw_orderbook: Dict[str, Any]) -> MicrostructureMetrics:
        """Process one order-book snapshot and return full metrics."""
        snap = _build_snapshot(raw_orderbook)
        self._snapshots.append(snap)
        self._mid_prices.append(snap.mid_price)

        ofi_ml = self._compute_multi_level_ofi(snap)
        self._update_pca(ofi_ml.normalized)
        self._update_beta(ofi_ml.integrated, snap.mid_price)

        static_obi   = self._static_obi(snap)
        micro_price  = self._micro_price(snap)
        vamp         = self._vamp(snap)
        liq_ratio    = snap.spread / snap.mid_price if snap.mid_price else 0.0
        impact_est   = self._beta_hat * ofi_ml.integrated
        eff_spread   = snap.spread + 2 * abs(impact_est)

        # Pressure score: weighted combination of OFI¹ and static OBI
        raw_pressure = 0.6 * np.tanh(ofi_ml.best_level / max(snap.total_bid_volume + snap.total_ask_volume, 1e-9)) \
                     + 0.4 * static_obi
        pressure_score = float(np.clip(raw_pressure, -1.0, 1.0))
        pressure = "buy" if pressure_score > 0.1 else "sell" if pressure_score < -0.1 else "neutral"

        return MicrostructureMetrics(
            ofi            = ofi_ml,
            static_obi     = static_obi,
            micro_price    = micro_price,
            vamp           = vamp,
            liquidity_ratio= liq_ratio,
            price_impact_est= impact_est,
            effective_spread= eff_spread,
            pressure       = pressure,
            pressure_score = pressure_score,
        )

    def analyze_order_flow(self, snap: LOBSnapshot) -> "OrderFlowMetrics":
        """Backward-compat wrapper — returns legacy OrderFlowMetrics."""
        raw = {
            "symbol": snap.symbol,
            "bids": snap.bids,
            "asks": snap.asks,
        }
        m = self.update(raw)
        return OrderFlowMetrics(
            ofi            = m.ofi.best_level,
            static_obi     = m.static_obi,
            micro_price    = m.micro_price,
            vamp           = m.vamp,
            liquidity_ratio= m.liquidity_ratio,
            price_impact   = abs(m.price_impact_est),
            effective_spread= m.effective_spread,
        )

    # ── Internal ──────────────────────────────────────────────────────────────

    def _compute_multi_level_ofi(self, curr: LOBSnapshot) -> MultiLevelOFI:
        if len(self._snapshots) < 2:
            empty = [0.0] * self.max_depth
            return MultiLevelOFI(levels=empty, normalized=empty, integrated=0.0, best_level=0.0)

        prev = self._snapshots[-2]
        levels = [_level_ofi(prev, curr, m) for m in range(self.max_depth)]

        # Normalise by Q_M (Eq. 3): total book depth across first M levels
        n_events = 1  # single tick = 1 event bucket
        depth_levels = min(self.max_depth, len(curr.bids), len(curr.asks))
        Q_M = sum(curr.bids[m][1] + curr.asks[m][1] for m in range(depth_levels)) / (2 * n_events)
        Q_M = max(Q_M, 1e-9)
        normalized = [v / Q_M for v in levels]

        # Integrated OFI using PCA first principal component (Eq. 10)
        if self._pca_w1 is not None:
            w1 = self._pca_w1
            # Pad / truncate normalized to match w1 length
            ofi_vec = np.array(normalized[:len(w1)], dtype=float)
            ofi_I   = float(np.dot(w1, ofi_vec) / (np.sum(np.abs(w1)) + 1e-12))
        else:
            # Before PCA is fitted, use equally-weighted sum
            ofi_I = float(np.mean(normalized))

        return MultiLevelOFI(
            levels     = levels,
            normalized = normalized,
            integrated = ofi_I,
            best_level = levels[0] if levels else 0.0,
        )

    def _update_pca(self, normalized: List[float]) -> None:
        """Re-fit PCA every PCA_WINDOW ticks (rolling 30-min window per paper)."""
        self._ofi_matrix.append(normalized)
        self._pca_counter += 1
        if self._pca_counter >= PCA_WINDOW and len(self._ofi_matrix) >= 30:
            try:
                X = np.array(list(self._ofi_matrix), dtype=float)
                # Keep only columns that have variance
                col_std = X.std(axis=0)
                valid   = col_std > 1e-12
                if valid.sum() < 2:
                    return
                X_v = X[:, valid]
                pca = PCA(n_components=1)
                pca.fit(X_v)
                w_full = np.zeros(self.max_depth)
                w_full[valid] = pca.components_[0]
                self._pca_w1 = w_full
                self._pca_counter = 0
            except Exception as exc:
                logger.debug("PCA refit failed: %s", exc)

    def _update_beta(self, ofi_I: float, mid: float) -> None:
        """Rolling OLS for PI[1]: r_t = α + β × ofi^I_t (Eq. 6/11)."""
        if len(self._mid_prices) >= 2:
            ret = (mid - list(self._mid_prices)[-2]) / list(self._mid_prices)[-2]
            self._ofi_I_series.append(ofi_I)
            self._ret_series.append(ret)
            if len(self._ofi_I_series) >= BETA_WINDOW:
                try:
                    x = np.array(list(self._ofi_I_series), dtype=float)
                    y = np.array(list(self._ret_series),   dtype=float)
                    X = np.column_stack([np.ones(len(x)), x])
                    coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
                    self._beta_hat = float(coeffs[1])
                except Exception:
                    pass

    def _static_obi(self, snap: LOBSnapshot) -> float:
        tot = snap.total_bid_volume + snap.total_ask_volume
        return (snap.total_bid_volume - snap.total_ask_volume) / tot if tot else 0.0

    def _micro_price(self, snap: LOBSnapshot) -> float:
        """Volume-weighted mid at best level."""
        if not snap.bids or not snap.asks:
            return snap.mid_price
        bp, bq = snap.bids[0]
        ap, aq = snap.asks[0]
        denom = bq + aq
        return (aq * bp + bq * ap) / denom if denom else snap.mid_price

    def _vamp(self, snap: LOBSnapshot) -> float:
        """
        Multi-level volume-adjusted mid price.
        Each level weighted by 1/(i+1) to down-weight deeper levels,
        then cross-weighted (bid price × ask weight + ask price × bid weight).
        """
        n = min(self.max_depth, len(snap.bids), len(snap.asks))
        if n == 0:
            return snap.mid_price
        wb_sum = wa_sum = 0.0
        pb_wav = pa_wav = 0.0
        for i in range(n):
            bp, bq = snap.bids[i]
            ap, aq = snap.asks[i]
            w = 1.0 / (i + 1)
            wb = bq * w;  wa = aq * w
            pb_wav += bp * wb;  wb_sum += wb
            pa_wav += ap * wa;  wa_sum += wa
        if wb_sum + wa_sum == 0:
            return snap.mid_price
        # cross-weight
        vamp = (pb_wav * wa_sum + pa_wav * wb_sum) / (wb_sum * wa_sum + wb_sum * wa_sum)
        return vamp if np.isfinite(vamp) else snap.mid_price

    # ── Avellaneda-Stoikov ────────────────────────────────────────────────────

    def avellaneda_quotes(
        self, mid: float, t_remaining: float = 0.5
    ) -> Tuple[float, float]:
        """Return (optimal_bid, optimal_ask) from A-S model."""
        r = mid - self._q * self._gamma * (self._sigma ** 2) * t_remaining
        delta = (self._gamma * self._sigma ** 2 * t_remaining
                 + 2 / self._gamma * np.log(1 + self._gamma / self._k))
        bid = r - delta / 2
        ask = r + delta / 2
        return round(bid, 8), round(ask, 8)

    def get_inventory_state(self, mid: float) -> InventoryState:
        bid, ask = self.avellaneda_quotes(mid)
        risk = float(np.exp(abs(self._q) / 10) - 1)
        return InventoryState(
            position          = self._q,
            cash              = 0.0,
            reservation_price = mid - self._q * self._gamma * self._sigma ** 2 * 0.5,
            optimal_bid       = bid,
            optimal_ask       = ask,
            inventory_risk    = risk,
        )


# ─── Async wrapper — fetches live data from Binance WS ────────────────────────

_analyzer_cache: Dict[str, MarketMicrostructureAnalyzer] = {}


async def analyze_microstructure_live(
    symbol: str,
    binance_ws,
    depth: int = MAX_LEVELS,
) -> Dict[str, Any]:
    """
    Fetch real order-book snapshot from Binance WS service, run full
    microstructure analysis, return serialisable dict.
    """
    sym = symbol.replace("/", "").upper()

    # Get or create per-symbol analyzer
    if sym not in _analyzer_cache:
        _analyzer_cache[sym] = MarketMicrostructureAnalyzer(max_depth=depth)
    analyzer = _analyzer_cache[sym]

    # Fetch live order book
    ob_raw = None
    try:
        snapshot = await binance_ws.fetch_orderbook_snapshot(sym, limit=depth * 2)
        if snapshot and hasattr(snapshot, 'bids'):
            ob_raw = {
                "symbol": symbol,
                "bids": [[p, q] for p, q in snapshot.bids],
                "asks": [[p, q] for p, q in snapshot.asks],
            }
    except Exception:
        pass

    if not ob_raw:
        # Fallback: try cached WS orderbook
        try:
            cached = binance_ws.get_orderbook(sym)
            if cached and hasattr(cached, 'bids'):
                ob_raw = {
                    "symbol": symbol,
                    "bids": [[p, q] for p, q in cached.bids],
                    "asks": [[p, q] for p, q in cached.asks],
                }
            elif isinstance(cached, dict):
                ob_raw = cached
                ob_raw["symbol"] = symbol
        except Exception:
            pass

    ob = ob_raw
    if not ob or not ob.get("bids"):
        return {"error": "order_book_unavailable", "symbol": symbol}

    ob["symbol"] = symbol
    metrics = analyzer.update(ob)

    mid   = metrics.vamp
    bid_q, ask_q = analyzer.avellaneda_quotes(mid)

    return {
        "symbol":          symbol,
        "timestamp":       datetime.now().isoformat(),
        "mid_price":       mid,
        "micro_price":     round(metrics.micro_price, 8),
        "vamp":            round(metrics.vamp, 8),
        "spread":          round((ob["asks"][0][0] if ob["asks"] else 0) - (ob["bids"][0][0] if ob["bids"] else 0), 8),
        "ofi": {
            "best_level":  round(metrics.ofi.best_level, 6),
            "integrated":  round(metrics.ofi.integrated, 6),
            "levels":      [round(v, 6) for v in metrics.ofi.levels],
            "normalized":  [round(v, 6) for v in metrics.ofi.normalized],
        },
        "static_obi":      round(metrics.static_obi, 4),
        "liquidity_ratio": round(metrics.liquidity_ratio, 6),
        "price_impact_est":round(metrics.price_impact_est, 8),
        "effective_spread":round(metrics.effective_spread, 8),
        "pressure": {
            "direction": metrics.pressure,
            "score":     round(metrics.pressure_score, 4),
        },
        "avellaneda_stoikov": {
            "optimal_bid": round(bid_q, 8),
            "optimal_ask": round(ask_q, 8),
        },
    }


# ─── Backward-compat shims ────────────────────────────────────────────────────

@dataclass
class OrderFlowMetrics:
    ofi:             float
    static_obi:      float
    micro_price:     float
    vamp:            float
    liquidity_ratio: float
    price_impact:    float
    effective_spread:float


class AvellanedaStoimarketMaker:
    """Thin backward-compat wrapper."""
    def __init__(self, gamma=0.1, k=1.5, sigma=0.02, T=1.0, tick_size=0.01):
        self._a = MarketMicrostructureAnalyzer()
        self._a._gamma = gamma; self._a._k = k
        self._a._sigma = sigma; self._a._T = T
        self.max_inventory = 10.0
        self.q = 0.0

    def calculate_optimal_quotes(self, mid: float, t: float = 0.0) -> Tuple[float, float]:
        return self._a.avellaneda_quotes(mid, self._a._T - t)

    def get_inventory_state(self, mid: float) -> InventoryState:
        return self._a.get_inventory_state(mid)

    def calculate_inventory_risk(self) -> float:
        return float(np.exp(abs(self._a._q) / self.max_inventory) - 1)
