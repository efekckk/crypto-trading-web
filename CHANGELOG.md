# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

### Added

#### AMD / ICT Smart Money Concepts
- `amd_detector.py` tamamen yeniden yazıldı — tüm sahte/random veri kaldırıldı
- `_get_midnight_open()` — 00:00 UTC günlük referans fiyatı (ICT Midnight Open)
- `_get_asia_range()` — Asia seans high/low tespiti (01:00–09:00 UTC), dün fallback ile
- `_detect_judas_swing()` — Asia band kırılımı + geri dönüş teyidi (Manipulation fazı)
- `_detect_choch()` — Change of Character / Market Structure Shift tespiti (5-bar swing pivot)
- `_detect_power_of_3()` — OLHC (boğa) / OHLC (ayı) günlük sekans tespiti
- `AsiaRange`, `JudasSwing`, `CHoCH`, `PowerOf3` dataclass'ları eklendi
- `AMDSignal`'e `asia_range`, `judas_swing`, `choch`, `power_of_3`, `midnight_open`, `notes` alanları eklendi

#### Signal Engine
- RSI hesabı Wilder's smoothing (standart yöntem) ile yeniden yazıldı
- MACD hesabı O(n²) yeniden hesaplama yerine tek geçişli incremental EMA ile optimize edildi
- AMD/SMC analizi güçlendirildi: çoklu OB, FVG, market structure (HH/HL/LH/LL)
- Sentiment proxy: volume delta, CVD trend, wick analizi ile güçlendirildi
- Aggregation: yapay şişirilmiş confidence yerine gerçek per-source weighted average
- `_analyze_amd`'e ICT Killzone filtresi eklendi (London 07-10 UTC, NY 12-15 UTC)

#### Binance WebSocket Servisi
- `LiveBestPrice` dataclass eklendi — `@bookTicker` stream verisi (~1-2ms gecikme)
- `get_best_price()` ve `get_mid_price()` public metodları eklendi
- `@aggTrade` stream eklendi — gerçekleşen işlem fiyatı (~2-5ms gecikme)
- `_handle_agg_trade()` handler eklendi
- `on_best_price_update()` callback kaydı eklendi
- Stream öncelik sırası: `@bookTicker` → `@aggTrade` → `@ticker` → `@kline`

#### WebSocket Manager ↔ Binance Köprüsü
- `register_binance_bridge()` metodu eklendi — startup'ta bir kez çağrılır
- `_on_best_price()` callback — `@bookTicker` güncellemelerini abone frontend client'lara push eder
- `_on_ticker()` callback — 24h stats güncellemelerini push eder
- `_on_kline()` callback — mum verilerini push eder
- Abone olunan sembole anlık snapshot gönderimi (subscribe anında)
- `get_connection_stats()`'e `bridge_connected` alanı eklendi

#### Backtest Engine
- `_fetch_historical_data()` tamamen yeniden yazıldı — `np.random.seed(42)` sentetik veri kaldırıldı
- `_fetch_klines_page()` yeni metodu — Binance REST'e `startTime`/`endTime` ile sayfalı istek
- Otomatik sayfalama: 1000 candle/request, uzun tarih aralıkları desteklenir
- `Position` dataclass'ına `amd_phase` ve `signal_confidence` alanları eklendi
- `_enter_position()` artık signal'dan AMD fazını ve confidence'ı kaydeder
- `_TF_SECONDS` ve `_BINANCE_LIMIT` sınıf sabitleri eklendi

### Changed

#### Sahte Veri Temizliği (Production Data)
- `quantitative_routes.py` — tüm mock/random veri gerçek Binance verisiyle değiştirildi:
  - `analyze_order_flow`: `np.random` mock orderbook → `binance_ws.fetch_orderbook_snapshot()`
  - `test_cointegration`: `np.random.seed(42)` → iki sembol için `fetch_historical_klines()` + timestamp merge
  - `process_signal`: sinüs dalgası + gürültü → `fetch_historical_klines("1m", 1000)`
  - `transformer_predict`: synthetic OHLCV → `fetch_historical_klines("1h", 200)`
  - `optimize_market_making`: `current_price = 45000` hardcode → `binance_ws.get_ticker()` + gerçek volatilite
- `websocket/manager.py` mock veri kaldırıldı:
  - `_handle_get_tickers`: `BTC=45000`, `ETH=3000` hardcode → `binance_ws.get_all_tickers()`
  - `_handle_get_orderbook`: statik liste → `binance_ws.fetch_orderbook_snapshot()`
  - `_handle_amd_analysis`: `"phase": "accumulation"` mock → `amd_detector.analyze_symbol()`

#### Order Block Tespiti (ICT Uyumlu)
- Bullish OB: güçlü bullish mum (yanlış) → bullish impulse öncesindeki **son bearish mum** (doğru ICT tanımı)
- Bearish OB: güçlü bearish mum (yanlış) → bearish impulse öncesindeki **son bullish mum** (doğru ICT tanımı)

#### Seans Saatleri
- UTC tabanlı doğru Killzone saatleri: Asia 01-09, London KZ 07-10, NY KZ 12-15
- `signal_engine.py`: `datetime.now()` → `datetime.now(timezone.utc)` — timezone-aware

#### Binance WebSocket
- `@bookTicker` handler `LiveBestPrice` cache günceller; `ticker.price` artık `mid_price` ile override edilmiyor (last trade price korunur)
- `_handle_trade()` → `_handle_agg_trade()` — daha verimli aggregated trade stream

### Fixed

#### Güvenlik
- `binance_ws.py`: `max_size=10MB` → `1MB` — DoS saldırısına karşı koruma
- `binance_ws.py`: `max_reconnect_attempts=50` → `10` — sonsuz reconnect döngüsü önlendi
- Circuit breaker eklendi: 10 ardışık başarısız bağlantıda servis durur, otomatik log atar
- `_consecutive_failures` sayacı eklendi, `get_stats()` içinde izlenebilir

#### Race Condition
- `quantitative_routes.py`: global `transformer_models` dict `asyncio.Lock()` ile korundu — concurrent request'lerde duplicate model oluşturma önlendi

#### Timeout
- Binance REST çağrılarına `aiohttp.ClientTimeout(total=30, connect=10)` eklendi:
  - `_fetch_initial_tickers()`
  - `fetch_historical_klines()`
  - `fetch_orderbook_snapshot()`
  - `backtest_engine._fetch_klines_page()`

#### main.py
- Startup'ta `websocket_manager.register_binance_bridge(binance_ws, amd_detector)` çağrısı eklendi

---

*Bu changelog elle tutulmaktadır. Commit'lerle eşleşme için `git log` ile karşılaştırın.*
