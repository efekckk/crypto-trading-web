# crypto-trading-web

An experimental crypto market-analysis playground: a FastAPI backend that
streams live Binance data and runs a collection of quantitative analysis
modules, with a React dashboard on top. Built to explore Smart Money
Concepts, market microstructure metrics and pairs-trading ideas — not to
trade real money.

## What it actually does

- **Live market data** — Binance WebSocket streams, exchange connectivity via
  CCXT, candlestick charts with TradingView Lightweight Charts
- **Smart Money Concepts** — order blocks, fair value gaps, break of
  structure, liquidity sweeps (via the `smartmoneyconcepts` package)
- **AMD cycle detection** — heuristics for accumulation / manipulation /
  distribution phases
- **Market microstructure** — Order Flow Imbalance (OFI) and volume-weighted
  micro-price (VAMP) calculations over the order book
- **Statistical arbitrage** — cointegration testing and pairs-trading
  analysis
- **Signal processing** — wavelet-style denoising, multi-timeframe
  confluence scoring, sentiment aggregation
- **Backtesting** — a backtest engine for the strategy modules
- **Dashboard** — React 18 + TypeScript, MUI, Zustand, React Query,
  socket.io for real-time updates

## What it does *not* do

Honesty section — earlier versions of this README promised more than the
code delivers:

- The "transformer model" module is a **simplified NumPy implementation for
  demonstration**, not a trained neural network
- There is **no authentication, 2FA, IP whitelisting or encrypted key
  storage** — do not expose this to the internet or feed it real API keys
- Order placement paths exist through CCXT but are **untested against live
  exchanges** — treat everything as paper/analysis only

## Stack

FastAPI · CCXT · pandas/NumPy · scikit-learn/LightGBM/XGBoost · PostgreSQL ·
Redis · Celery · React 18 + TypeScript · MUI · Lightweight Charts · Docker
Compose + Nginx

## Run

```bash
cp backend/.env.example backend/.env
docker-compose up -d
```

See `SETUP.md` for the non-Docker path and `ARCHITECTURE.md` for module
layout.

## Status

A March-2026 exploration project, no longer actively developed. Kept public
because the microstructure and stat-arb modules may be useful reference
material.

## Disclaimer

For research and education only. Nothing here is financial advice; do not
point it at real capital.

## Türkçe özet

Binance'ten canlı veri akıtan ve üzerinde Smart Money Concepts, market
microstructure (OFI/VAMP), istatistiksel arbitraj ve backtest modülleri
çalıştıran deneysel bir analiz platformu (FastAPI + React). Gerçek para ile
işlem için tasarlanmadı; kimlik doğrulama yok, "transformer" modülü
basitleştirilmiş bir demodur. Mart 2026'da yazılmış, aktif geliştirilmeyen
bir keşif projesidir.
