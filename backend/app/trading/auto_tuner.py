"""
Auto-Tuner — Coin-bazlı adaptif parametre optimizasyonu.

Her 3 günde bir çalışır:
  1. Her coin × interval için son 30 günlük kline çeker
  2. Farklı parametre kombinasyonlarını backtest eder
  3. En yüksek win-rate × profit-factor üreten parametreleri seçer
  4. coin_parameters tablosuna yazar

Optimize edilen parametreler:
  - min_confluence (25, 30, 35, 40, 45, 50)
  - min_volume_ratio (1.0, 1.3, 1.5, 2.0)
  - sl_atr_mult (1.0, 1.3, 1.5, 2.0)
  - short_min_conf / long_min_conf (25..55)
  - require_session (True/False)
"""
from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.core.logging import get_logger

logger = get_logger(__name__)

# ── Search grid (compact — ~72 combos per coin) ──────────────────────────────
CONF_GRID     = [30, 35, 40, 50]
VOL_GRID      = [1.0, 1.3, 1.5]
SL_GRID       = [1.0, 1.3, 1.5]
SESSION_GRID  = [False]   # always enforce session/volume/AMD gate

DIRECTION_DELTA = [0, 5, 10, 15]

ALL_COINS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT",
    "ADAUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT",
    "DOTUSDT", "AVAXUSDT", "LTCUSDT", "MATICUSDT",
]
INTERVALS = ["1h"]  # tune on 1h, apply to all


@dataclass
class BacktestResult:
    total:         int
    wins:          int
    losses:        int
    win_rate:      float
    profit_factor: float
    sharpe:        float
    max_drawdown:  float
    sim_return:    float


@dataclass
class OptimalParams:
    min_confluence:   int
    min_volume_ratio: float
    sl_atr_mult:      float
    require_session:  bool
    short_min_conf:   int
    long_min_conf:    int
    result:           BacktestResult


def _run_backtest(
    df: pd.DataFrame,
    min_conf: int,
    min_vol: float,
    sl_mult: float,
    require_session: bool,
    short_min_conf: int,
    long_min_conf: int,
) -> BacktestResult:
    """
    Fast backtest on pre-computed DataFrame.
    Mirrors the signal generation logic in main.py but with variable params.
    """
    closes = df["close"].values.astype(float)
    highs  = df["high"].values.astype(float)
    lows   = df["low"].values.astype(float)
    volumes = df["volume"].values.astype(float)
    timestamps = df["timestamp"].values

    window = 40
    signals: List[Dict[str, Any]] = []

    for i in range(window, len(df) - 5):
        seg_c = closes[i - window: i + 1]
        seg_h = highs[i - window: i + 1]
        seg_l = lows[i - window: i + 1]
        seg_v = volumes[i - window: i + 1]

        # ATR
        trs = np.empty(len(seg_c))
        trs[0] = seg_h[0] - seg_l[0]
        for j in range(1, len(seg_c)):
            trs[j] = max(seg_h[j] - seg_l[j],
                         abs(seg_h[j] - seg_c[j - 1]),
                         abs(seg_l[j] - seg_c[j - 1]))
        atr = float(np.mean(trs[-14:]))
        if atr == 0:
            continue

        cp   = seg_c[-1]
        prev_h = seg_h[-2]
        prev_l = seg_l[-2]
        last_open = df["open"].values[i]
        last_close = cp

        # ── Signal detection ──────────────────────────────────────
        sig_type = None
        confluence = 0

        # Accumulation range
        best_accum = None
        for acc_start in range(0, len(seg_c) - 8):
            acc_h = float(seg_h[acc_start:].max())
            acc_l = float(seg_l[acc_start:].min())
            acc_range = acc_h - acc_l
            n_bars = len(seg_c) - acc_start
            if acc_range < atr * 3 and n_bars >= 8:
                viols = sum(1 for k in range(acc_start, len(seg_c))
                            if seg_h[k] > acc_h + atr * 0.5
                            or seg_l[k] < acc_l - atr * 0.5)
                if viols <= n_bars * 0.15:
                    if best_accum is None or n_bars > best_accum[2]:
                        best_accum = (acc_h, acc_l, n_bars)

        if best_accum:
            a_high, a_low, _ = best_accum
            if prev_l < a_low - atr * 0.1 and cp > a_low:
                sig_type = "long"
                confluence += 60
            elif prev_h > a_high + atr * 0.1 and cp < a_high:
                sig_type = "short"
                confluence += 60

        # OB fallback
        if sig_type is None:
            body = abs(last_close - last_open)
            rng  = seg_h[-1] - seg_l[-1]
            ratio = body / rng if rng > 0 else 0
            if last_close > last_open and ratio > 0.55:
                ok = all(closes[i + k] > seg_l[-1] for k in range(1, min(3, len(closes) - i - 1)))
                if ok:
                    sig_type = "long"
                    confluence += 25
            elif last_close < last_open and ratio > 0.55:
                ok = all(closes[i + k] < seg_h[-1] for k in range(1, min(3, len(closes) - i - 1)))
                if ok:
                    sig_type = "short"
                    confluence += 25

        if sig_type is None:
            continue

        # Volume
        seg_avg_vol = float(np.mean(seg_v))
        vol_ratio = volumes[i] / seg_avg_vol if seg_avg_vol > 0 else 1.0
        if vol_ratio > min_vol:
            confluence += 15

        # Session
        try:
            hour = pd.Timestamp(timestamps[i]).hour
        except Exception:
            hour = 12
        in_session = 7 <= hour <= 11 or 13 <= hour <= 17
        if in_session:
            confluence += 10

        # ── FILTERS (variable params) ─────────────────────────────
        # Direction-specific min conf
        effective_min = long_min_conf if sig_type == "long" else short_min_conf
        if confluence < max(min_conf, effective_min):
            continue

        # Require session/volume/AMD
        has_session = in_session
        has_volume = vol_ratio > min_vol
        has_amd = confluence >= 60
        if require_session and not (has_session or has_volume or has_amd):
            continue

        # Must have at least one confirmation (always enforced)
        if not (has_session or has_volume or has_amd):
            continue

        # ── TP/SL (variable sl_mult) ──────────────────────────────
        entry = cp
        if sig_type == "long":
            sl  = entry - atr * sl_mult
            tp1 = entry + abs(entry - sl) * 1.5
            tp2 = entry + abs(entry - sl) * 3.0
        else:
            sl  = entry + atr * sl_mult
            tp1 = entry - abs(sl - entry) * 1.5
            tp2 = entry - abs(sl - entry) * 3.0

        sl_pct  = abs(entry - sl) / entry * 100
        tp1_pct = abs(tp1 - entry) / entry * 100

        # Outcome
        outcome = "open"
        pnl_pct = 0.0
        for j in range(1, min(50, len(df) - i - 1)):
            fh = highs[i + j]
            fl = lows[i + j]
            if sig_type == "long":
                if fl <= sl:
                    outcome = "sl"; pnl_pct = -sl_pct; break
                if fh >= tp2:
                    outcome = "tp2"; pnl_pct = tp1_pct * 2; break
                if fh >= tp1:
                    outcome = "tp1"; pnl_pct = tp1_pct; break
            else:
                if fh >= sl:
                    outcome = "sl"; pnl_pct = -sl_pct; break
                if fl <= tp2:
                    outcome = "tp2"; pnl_pct = tp1_pct * 2; break
                if fl <= tp1:
                    outcome = "tp1"; pnl_pct = tp1_pct; break

        signals.append({
            "type": sig_type, "outcome": outcome, "pnl_pct": pnl_pct,
            "confluence": confluence, "entry": entry, "idx": i,
        })

    # ── De-duplicate (3 candle gap) ──────────────────────────────
    filtered = []
    last_idx = -5
    for s in signals:
        if s["idx"] - last_idx >= 3:
            filtered.append(s)
            last_idx = s["idx"]

    closed = [s for s in filtered if s["outcome"] != "open"]
    if len(closed) < 3:
        return BacktestResult(0, 0, 0, 0, 0, 0, 0, 0)

    wins   = [s for s in closed if s["outcome"] in ("tp1", "tp2")]
    losses = [s for s in closed if s["outcome"] == "sl"]

    total     = len(closed)
    win_rate  = len(wins) / total * 100
    avg_win   = float(np.mean([s["pnl_pct"] for s in wins])) if wins else 0
    avg_loss  = float(np.mean([abs(s["pnl_pct"]) for s in losses])) if losses else 0.001
    pf = (avg_win * len(wins)) / (avg_loss * len(losses)) if losses and avg_loss > 0 else 0

    # Sim $100
    balance = 100.0
    peak = 100.0
    max_dd = 0.0
    for s in closed:
        balance += 100.0 * s["pnl_pct"] / 100
        if balance > peak:
            peak = balance
        dd = (peak - balance) / peak * 100
        if dd > max_dd:
            max_dd = dd

    # Sharpe
    pnls = [s["pnl_pct"] for s in closed]
    m = float(np.mean(pnls))
    sd = float(np.std(pnls))
    sharpe = m / sd * np.sqrt(len(pnls)) if sd > 0 else 0

    return BacktestResult(
        total=total, wins=len(wins), losses=len(losses),
        win_rate=round(win_rate, 1),
        profit_factor=round(pf, 2),
        sharpe=round(float(sharpe), 2),
        max_drawdown=round(max_dd, 2),
        sim_return=round(balance - 100, 2),
    )


def _score(r: BacktestResult) -> float:
    """Score a backtest result — higher is better."""
    if r.total < 5:
        return -999
    # Prioritize: win_rate × profit_factor, penalize drawdown
    return r.win_rate * 0.4 + r.profit_factor * 5 + r.sharpe * 2 - r.max_drawdown * 0.5


def find_optimal_params(df: pd.DataFrame) -> OptimalParams:
    """
    Grid search over parameter combinations.
    Uses reduced grid (~200 combinations) for speed.
    """
    best_score  = -9999.0
    best_params = None
    best_result = None

    for min_conf, min_vol, sl_mult, req_sess in itertools.product(
        CONF_GRID, VOL_GRID, SL_GRID, SESSION_GRID
    ):
        for long_delta, short_delta in [(0, 0), (0, 10), (10, 0), (5, 5)]:
            long_min  = min(min_conf + long_delta, 60)
            short_min = min(min_conf + short_delta, 60)

            result = _run_backtest(df, min_conf, min_vol, sl_mult, req_sess, short_min, long_min)
            sc = _score(result)

            if sc > best_score:
                best_score = sc
                best_params = (min_conf, min_vol, sl_mult, req_sess, short_min, long_min)
                best_result = result

    if best_params is None or best_result is None:
        return OptimalParams(35, 1.3, 1.3, False, 35, 35, BacktestResult(0,0,0,0,0,0,0,0))

    return OptimalParams(
        min_confluence=best_params[0],
        min_volume_ratio=best_params[1],
        sl_atr_mult=best_params[2],
        require_session=best_params[3],
        short_min_conf=best_params[4],
        long_min_conf=best_params[5],
        result=best_result,
    )


# ── DB write ──────────────────────────────────────────────────────────────────

def save_params_to_db(symbol: str, interval: str, params: OptimalParams):
    """Upsert optimal parameters to coin_parameters table."""
    from app.core.db import get_conn
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO coin_parameters
                    (symbol, interval, min_confluence, min_volume_ratio, sl_atr_mult,
                     require_session, short_min_conf, long_min_conf,
                     total_signals, win_rate, profit_factor, sharpe, max_drawdown, sim_return,
                     tuned_at, backtest_bars, notes)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW(), 720, %s)
                ON CONFLICT (symbol, interval) DO UPDATE SET
                    min_confluence = EXCLUDED.min_confluence,
                    min_volume_ratio = EXCLUDED.min_volume_ratio,
                    sl_atr_mult = EXCLUDED.sl_atr_mult,
                    require_session = EXCLUDED.require_session,
                    short_min_conf = EXCLUDED.short_min_conf,
                    long_min_conf = EXCLUDED.long_min_conf,
                    total_signals = EXCLUDED.total_signals,
                    win_rate = EXCLUDED.win_rate,
                    profit_factor = EXCLUDED.profit_factor,
                    sharpe = EXCLUDED.sharpe,
                    max_drawdown = EXCLUDED.max_drawdown,
                    sim_return = EXCLUDED.sim_return,
                    tuned_at = NOW(),
                    notes = EXCLUDED.notes
            """, (
                symbol, interval,
                params.min_confluence, params.min_volume_ratio, params.sl_atr_mult,
                params.require_session, params.short_min_conf, params.long_min_conf,
                params.result.total, params.result.win_rate, params.result.profit_factor,
                params.result.sharpe, params.result.max_drawdown, params.result.sim_return,
                f"WR={params.result.win_rate}% PF={params.result.profit_factor} "
                f"Sharpe={params.result.sharpe} DD={params.result.max_drawdown}%",
            ))


def load_params_from_db(symbol: str, interval: str = "1h") -> Optional[Dict[str, Any]]:
    """Load cached optimal params from DB. Returns None if not tuned yet."""
    from app.core.db import get_conn
    import psycopg2.extras
    with get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM coin_parameters WHERE symbol=%s AND interval=%s",
                (symbol, interval),
            )
            row = cur.fetchone()
            return dict(row) if row else None


# ── Main tuning job ───────────────────────────────────────────────────────────

async def _get_klines_db_first(
    symbol: str, interval: str, limit: int, binance_ws
) -> Optional[pd.DataFrame]:
    """
    DB-first kline loading:
      1. Check kline_cache in DB
      2. If missing or stale, fetch delta from Binance and upsert
      3. Return DataFrame from DB
    """
    from app.core.db import (
        get_klines_as_df, get_last_kline_timestamp,
        upsert_klines, get_kline_count,
    )

    db_count = get_kline_count(symbol, interval)
    last_ts  = get_last_kline_timestamp(symbol, interval)
    now      = datetime.utcnow()

    needs_fetch = False
    fetch_limit = limit

    if db_count < limit * 0.8:
        # Not enough in DB — full fetch
        needs_fetch = True
        fetch_limit = limit
    elif last_ts and (now - last_ts).total_seconds() > 7200:
        # DB has data but stale (>2 hours) — fetch only delta
        needs_fetch = True
        # Calculate how many new candles since last cached
        interval_seconds = {"1h": 3600, "4h": 14400, "1d": 86400}.get(interval, 3600)
        delta_bars = int((now - last_ts).total_seconds() / interval_seconds) + 5  # +5 safety margin
        fetch_limit = min(delta_bars, 200)

    if needs_fetch:
        try:
            klines = await binance_ws.fetch_historical_klines(symbol, interval, fetch_limit)
            if klines:
                upsert_klines(symbol, interval, klines)
                logger.info(f"Kline cache updated: {symbol}/{interval} +{len(klines)} bars")
        except Exception as e:
            logger.warning(f"Kline fetch failed for {symbol}/{interval}: {e}")

    # Always read from DB
    df = get_klines_as_df(symbol, interval, limit)
    return df


async def tune_all_coins(binance_ws) -> Dict[str, Any]:
    """
    Full tuning run for all coins. Called by scheduler daily at 04:00 UTC.
    Uses DB-first kline loading (no unnecessary Binance calls).
    """
    results = {}
    for symbol in ALL_COINS:
        for interval in INTERVALS:
            try:
                logger.info(f"Tuning {symbol}/{interval}...")
                df = await _get_klines_db_first(symbol, interval, 720, binance_ws)
                if df is None or len(df) < 100:
                    logger.warning(f"Insufficient data for {symbol}/{interval} ({len(df) if df is not None else 0} bars)")
                    continue

                optimal = find_optimal_params(df)
                save_params_to_db(symbol, interval, optimal)

                # Also clear signal cache for this coin so fresh params take effect
                from app.core.db import get_conn
                with get_conn() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "DELETE FROM signal_cache WHERE symbol=%s AND interval=%s",
                            (symbol, interval),
                        )

                key = f"{symbol}/{interval}"
                results[key] = {
                    "min_confluence":   optimal.min_confluence,
                    "min_volume_ratio": optimal.min_volume_ratio,
                    "sl_atr_mult":      optimal.sl_atr_mult,
                    "require_session":  optimal.require_session,
                    "short_min_conf":   optimal.short_min_conf,
                    "long_min_conf":    optimal.long_min_conf,
                    "win_rate":         optimal.result.win_rate,
                    "profit_factor":    optimal.result.profit_factor,
                    "sharpe":           optimal.result.sharpe,
                    "total_signals":    optimal.result.total,
                }
                logger.info(
                    f"Tuned {key}: WR={optimal.result.win_rate}% "
                    f"PF={optimal.result.profit_factor} conf>={optimal.min_confluence} "
                    f"sl={optimal.sl_atr_mult}x vol>{optimal.min_volume_ratio}x"
                )
            except Exception as e:
                logger.error(f"Tuning failed for {symbol}/{interval}: {e}")
                results[f"{symbol}/{interval}"] = {"error": str(e)}

    return results
