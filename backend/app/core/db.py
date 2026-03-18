"""
PostgreSQL connection pool & signal cache helpers.
Uses psycopg2 for sync calls inside the signal backtest loop.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

import psycopg2
import psycopg2.extras
from psycopg2.pool import ThreadedConnectionPool

from app.core.logging import get_logger

logger = get_logger(__name__)

# ── Connection pool ────────────────────────────────────────────────────────────
_DB_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://postgres:password@postgres:5432/crypto_trading_db",
)

_pool: Optional[ThreadedConnectionPool] = None


def get_pool() -> ThreadedConnectionPool:
    global _pool
    if _pool is None or _pool.closed:
        _pool = ThreadedConnectionPool(minconn=1, maxconn=5, dsn=_DB_URL)
        logger.info("PostgreSQL pool created (%s)", _DB_URL.split("@")[-1])
    return _pool


@contextmanager
def get_conn():
    pool = get_pool()
    conn = pool.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        pool.putconn(conn)


# ── Signal cache ──────────────────────────────────────────────────────────────

def get_cached_signals(
    symbol: str, interval: str, since: Optional[datetime] = None
) -> List[Dict[str, Any]]:
    """Read cached signals from DB, ordered by timestamp ASC."""
    with get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            if since:
                cur.execute(
                    """SELECT * FROM signal_cache
                       WHERE symbol=%s AND interval=%s AND timestamp >= %s
                       ORDER BY timestamp ASC""",
                    (symbol, interval, since),
                )
            else:
                cur.execute(
                    """SELECT * FROM signal_cache
                       WHERE symbol=%s AND interval=%s
                       ORDER BY timestamp ASC""",
                    (symbol, interval),
                )
            rows = cur.fetchall()
            return [dict(r) for r in rows]


def get_last_cached_timestamp(symbol: str, interval: str) -> Optional[datetime]:
    """Return the most recent computed_at for cached signals."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT MAX(computed_at) FROM signal_cache
                   WHERE symbol=%s AND interval=%s""",
                (symbol, interval),
            )
            row = cur.fetchone()
            return row[0] if row and row[0] else None


def upsert_signals(symbol: str, interval: str, signals: List[Dict[str, Any]]):
    """Batch upsert signals — ON CONFLICT UPDATE outcome/pnl."""
    if not signals:
        return
    with get_conn() as conn:
        with conn.cursor() as cur:
            for s in signals:
                cur.execute(
                    """INSERT INTO signal_cache
                       (symbol, interval, timestamp, type, entry_price, stop_loss,
                        tp1, tp2, sl_pct, tp1_pct, tp2_pct,
                        outcome, exit_price, exit_candle, pnl_pct, rr,
                        confluence_score, sources, computed_at)
                       VALUES (%s,%s,%s,%s,%s,%s, %s,%s,%s,%s,%s, %s,%s,%s,%s,%s, %s,%s,NOW())
                       ON CONFLICT (symbol, interval, timestamp)
                       DO UPDATE SET
                         outcome = EXCLUDED.outcome,
                         exit_price = EXCLUDED.exit_price,
                         exit_candle = EXCLUDED.exit_candle,
                         pnl_pct = EXCLUDED.pnl_pct,
                         confluence_score = EXCLUDED.confluence_score,
                         sources = EXCLUDED.sources,
                         computed_at = NOW()
                    """,
                    (
                        symbol, interval,
                        s.get("timestamp"),
                        s.get("type"),
                        s.get("entry"),        # entry_price
                        s.get("sl"),           # stop_loss
                        s.get("tp1"),
                        s.get("tp2", 0),
                        s.get("sl_pct", 0),
                        s.get("tp1_pct", 0),
                        s.get("tp2_pct", 0),
                        s.get("outcome", "open"),
                        s.get("exit_price"),
                        s.get("exit_candle"),
                        s.get("pnl_pct", 0),
                        s.get("rr", 1.5),
                        s.get("confluence_score", 0),
                        json.dumps(s.get("sources", [])),
                    ),
                )


def delete_old_signals(symbol: str, interval: str, before: datetime):
    """Delete cached signals older than a given date."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM signal_cache WHERE symbol=%s AND interval=%s AND timestamp < %s",
                (symbol, interval, before),
            )


# ── Kline cache ───────────────────────────────────────────────────────────────

def get_cached_klines(
    symbol: str, interval: str, since: Optional[datetime] = None
) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            if since:
                cur.execute(
                    """SELECT timestamp, open, high, low, close, volume
                       FROM kline_cache
                       WHERE symbol=%s AND interval=%s AND timestamp >= %s
                       ORDER BY timestamp ASC""",
                    (symbol, interval, since),
                )
            else:
                cur.execute(
                    """SELECT timestamp, open, high, low, close, volume
                       FROM kline_cache
                       WHERE symbol=%s AND interval=%s
                       ORDER BY timestamp ASC""",
                    (symbol, interval),
                )
            return [dict(r) for r in cur.fetchall()]


def upsert_klines(symbol: str, interval: str, klines: List[Dict[str, Any]]):
    """Batch upsert klines."""
    if not klines:
        return
    with get_conn() as conn:
        with conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur,
                """INSERT INTO kline_cache (symbol, interval, timestamp, open, high, low, close, volume)
                   VALUES %s
                   ON CONFLICT (symbol, interval, timestamp) DO UPDATE SET
                     open=EXCLUDED.open, high=EXCLUDED.high,
                     low=EXCLUDED.low, close=EXCLUDED.close, volume=EXCLUDED.volume""",
                [
                    (symbol, interval, k["timestamp"],
                     k["open"], k["high"], k["low"], k["close"], k["volume"])
                    for k in klines
                ],
                page_size=500,
            )


def get_last_kline_timestamp(symbol: str, interval: str) -> Optional[datetime]:
    """Return the most recent kline timestamp in cache."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT MAX(timestamp) FROM kline_cache WHERE symbol=%s AND interval=%s",
                (symbol, interval),
            )
            row = cur.fetchone()
            return row[0] if row and row[0] else None


def get_klines_as_df(symbol: str, interval: str, limit: int = 720):
    """Load klines from DB as pandas DataFrame, most recent `limit` rows."""
    import pandas as pd
    with get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                """SELECT timestamp, open, high, low, close, volume
                   FROM kline_cache
                   WHERE symbol=%s AND interval=%s
                   ORDER BY timestamp DESC
                   LIMIT %s""",
                (symbol, interval, limit),
            )
            rows = cur.fetchall()
    if not rows:
        return None
    df = pd.DataFrame([dict(r) for r in reversed(rows)])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df


def get_kline_count(symbol: str, interval: str) -> int:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM kline_cache WHERE symbol=%s AND interval=%s",
                (symbol, interval),
            )
            return cur.fetchone()[0]
