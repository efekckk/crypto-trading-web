# Crypto Trading Bot — Sistem Mimarisi

## Genel Bakış

```
┌─────────────────────────────────────────────────────────────────┐
│                     Mobile App (Expo/RN)                        │
│  Portfolio │ Chart │ Signals │ Analysis │ StatArb │ Settings    │
└──────────────────────────┬──────────────────────────────────────┘
                           │ HTTPS (Cloudflare Tunnel)
┌──────────────────────────▼──────────────────────────────────────┐
│                    Backend (FastAPI + Docker)                    │
│                                                                 │
│  ┌─────────┐  ┌─────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │   AMD   │  │   OFI   │  │ Microstructure│  │   StatArb    │ │
│  │ Engine  │  │ Engine  │  │   Engine      │  │   Engine     │ │
│  │  (40pt) │  │  (25pt) │  │   (20pt)     │  │   (15pt)     │ │
│  └────┬────┘  └────┬────┘  └──────┬───────┘  └──────┬───────┘ │
│       │            │              │                   │         │
│       └────────────┴──────┬───────┴───────────────────┘         │
│                           │                                     │
│                  ┌────────▼────────┐                             │
│                  │   Confluence    │                             │
│                  │  Engine (0-100) │                             │
│                  └────────┬────────┘                             │
│                           │                                     │
│              ┌────────────▼────────────────┐                    │
│              │  Signal Performance Engine  │                    │
│              │  (backtest + win rate gate)  │                   │
│              └────────────┬────────────────┘                    │
│                           │                                     │
│              ┌────────────▼────────────────┐                    │
│              │    PostgreSQL Signal Cache   │                    │
│              │    (<60ms cached response)   │                   │
│              └─────────────────────────────┘                    │
│                                                                 │
│  Binance WS ←──── Real-time prices, klines, orderbook           │
└─────────────────────────────────────────────────────────────────┘
```

---

## 4 Analiz Engine'i — Nasıl Birbirine Bağlı

### 1. AMD Engine (Ağırlık: 40/100)
**Ne yapar:** Smart Money'nin piyasaya giriş döngüsünü tespit eder.

```
Accumulation → Manipulation (Judas Swing) → Distribution (CHoCH) → Entry
```

**Veri kaynağı:** Binance kline (OHLCV) — 1h, 4h, 1d timeframe

**ICT konseptleri:**
- Asia Range (01-09 UTC) → accumulation bandı
- Judas Swing → Asia bandını kıran sahte hareket (stop hunt)
- CHoCH → piyasa yapısı kırılımı (trend dönüşü)
- Order Block → kurumsal alım/satım bölgeleri
- FVG → fiyat boşlukları (dolma eğilimi)
- Power of 3 → OLHC/OHLC günlük sıralama
- Killzone → London (07-10 UTC), NY (12-15 UTC) seansları

**Sinyal üretim önceliği:**
1. Full ICT (Judas confirmed + CHoCH) → conf 0.72
2. Judas confirmed only → conf 0.58
3. CHoCH only → conf 0.52
4. EMA trend + nearest OB → conf 0.48
5. OB proximity fallback → conf 0.45

**Confluence'a katkısı:** AMD confidence × 60 + order block/FVG boost → 0-100 puan

---

### 2. OFI Engine (Ağırlık: 25/100)
**Ne yapar:** Anlık alım-satım baskısını order book'tan ölçer.

**Paper:** Cont, Cucuringu & Zhang (2021) — "Price Impact of Order Flow Imbalance"

**Hesaplama:**
```
1. 10 seviye bid/ask verisi alınır (Binance orderbook snapshot)
2. Her seviye için OFI^m hesaplanır (Eq. 2)
3. PCA ile 10 seviye → tek "Integrated OFI" (Eq. 10)
4. Static OBI = (bid_vol - ask_vol) / total_vol
5. Micro-price = volume-weighted mid price
```

**Sinyal:**
- OBI > +0.15 → alıcı baskısı → long yönünü destekler
- OBI < -0.15 → satıcı baskısı → short yönünü destekler
- Integrated OFI (PCA) → çok-seviyeli kümülatif akış yönü

**Confluence'a katkısı:** OBI × 50 + integrated OFI boost + micro-price bias → 0-100 puan

---

### 3. Microstructure Engine (Ağırlık: 20/100)
**Ne yapar:** Gerçek orta fiyatı ve piyasa yapıcı optimal seviyelerini hesaplar.

**Bileşenler:**
- **VAMP** (Volume-Adjusted Mid Price): 10 seviye hacim ağırlıklı orta fiyat
- **Avellaneda-Stoikov**: Optimal bid/ask fiyatları (inventory risk modeli)
- **Effective Spread**: Gerçek spread + tahmini price impact

**Sinyal:**
- VAMP > mid → derin seviyelerde alım ağırlığı → long bias
- Fiyat < A-S optimal bid → ucuz bölge → long bias
- Fiyat > A-S optimal ask → pahalı bölge → short bias

**Confluence'a katkısı:** VAMP divergence + A-S pozisyon + spread kalitesi → 0-100 puan

---

### 4. StatArb Engine (Ağırlık: 15/100)
**Ne yapar:** Kointegre coin çiftleri bulur, mean reversion sinyali üretir.

**Yöntemler:**
- **Engle-Granger**: İki fiyat serisi arasında uzun vadeli denge testi
- **Kalman Filter**: Anlık hedge ratio tahmini
- **Z-score**: Spreadın ortalamadan kaç σ uzakta olduğu

**Sinyal:**
- Z > +2.0 → spread ortalamanın üstünde → SHORT A / LONG B
- Z < -2.0 → spread ortalamanın altında → LONG A / SHORT B
- p-value < 0.05 → çift gerçekten kointegre
- Half-life < 20 bar → hızlı mean reversion

**Taranılan çiftler:**
BTC/ETH, ETH/BNB, BTC/SOL, ETH/SOL, BTC/AVAX, ETH/LINK, BTC/DOT, SOL/AVAX, BNB/SOL, BTC/LTC

---

## Confluence — Birleşik Karar

```
                AMD Score (0-100) × 0.40 = max 40 pt
              + OFI Score (0-100) × 0.25 = max 25 pt
              + Micro Score (0-100) × 0.20 = max 20 pt
              + StatArb Score (0-100) × 0.15 = max 15 pt
              ─────────────────────────────────────────
              = Confluence Score (0-100)
```

| Skor | Anlam | Aksiyon |
|------|-------|---------|
| 75-100 | Güçlü sinyal | Push notification + trade et |
| 50-74 | Orta sinyal | Diğer göstergelere bak |
| 35-49 | Zayıf sinyal | Dikkatli ol |
| 0-34 | Gürültü | İşleme girme |

---

## Signal Performance Engine — Win Rate Filtreleri

### Backtest Analizi (30 gün, BTC 1h)

Filtresiz 62 sinyal analiz edildi. Kayıp pattern'leri:

| Durum | Win Rate | Toplam |
|-------|----------|--------|
| Confluence < 35 | 36% | 33 sinyal → 21 kayıp |
| Session yok + Volume yok | 45% | 43 sinyal |
| Session VEYA Volume aktif | 79-83% | 19 sinyal |
| Volume elevated (>1.3x) | 83% | 18 sinyal |
| London/NY session aktif | 79% | 19 sinyal |

### Uygulanan Filtreler

```python
# Filtre 1: Minimum kalite skoru
if confluence_score < 35:
    continue  # ATLA — %36 WR, çöp

# Filtre 2: En az 1 teyit gerekli
has_session = 7 <= hour <= 11 or 13 <= hour <= 17  # London/NY
has_volume  = vol_ratio > 1.3                       # Hacim yüksek
has_amd     = confluence_score >= 60                 # Tam AMD sweep
if not (has_session or has_volume or has_amd):
    continue  # ATLA — teyitsiz sinyal

# Filtre 3: SL genişletildi
sl = entry ± atr * 1.3  # (eskisi 1.0 — stop hunt yiyordu)
```

### Filtre Sonrası Sonuçlar

| Coin | Önce WR | Sonra WR | Sim $100 |
|------|---------|----------|----------|
| BTC | 56.5% | **81.8%** | $148 |
| SOL | — | **83.3%** | $163 |
| XRP | — | **85.0%** | $162 |
| BNB | — | **80.0%** | $140 |
| ETH | — | 63.9% | $127 |
| LINK | — | 64.7% | $135 |

---

## ETH ve LINK Neden Düşük?

### Analiz Bulguları

| Metrik | BTC | SOL | ETH | LINK |
|--------|-----|-----|-----|------|
| AMD sweep sinyali | 0 | 0 | 0 | 0 |
| Tüm sinyaller OB-only | ✓ | ✓ | ✓ | ✓ |
| Short WR | 82% | 93% | **52%** | 79% |
| Long WR | 81% | 76% | 75% | **55%** |
| Loss conf dağılımı | çoğu 35 | çoğu 35-40 | **35-50 dağılmış** | **35-50 dağılmış** |

### Neden?

1. **ETH'nin short WR'si %52** — BTC'den bağımsız alt-trend hareketleri yapıyor. BTC düşerken ETH bazen daha geç reaksiyon veriyor veya aşırı satılıp bounce yapıyor → short sinyaller daha erken stop yiyor.

2. **LINK'in long WR'si %55** — LINK düşük likidite (BTC'ye göre) nedeniyle daha sık wick atıyor. Stop hunt oranı yüksek → SL'ler tetikleniyor.

3. **Confluece 35-50 arası kayıplar** — BTC'de kayıpların çoğu conf=35'te (en düşük kabul edilen). ETH ve LINK'te conf=50 olan sinyaller bile kaybediyor → OB pattern'i bu coinlerde daha az güvenilir.

### Çözüm Önerileri

- ETH: Short filtresi ekle — short sinyalleri sadece conf ≥50 ile kabul et
- LINK: SL'yi ATR×1.5'e genişlet (daha fazla wick toleransı)
- Her iki coin: Volume filtre eşiğini 1.5x'e yükselt (1.3x yerine)

---

## PostgreSQL Cache Sistemi

```
İstek → DB'de signal_cache var mı?
  ├─ EVET + computed_at < 1 saat → DB'den oku (12-55ms)
  │    └─ "open" sinyaller → son 60 mum ile TP/SL kontrol et
  └─ HAYIR veya > 1 saat → Binance kline çek → hesapla → DB'ye yaz → döndür
```

**Tablolar:**
- `signal_cache`: symbol, interval, timestamp, type, entry, SL, TP, outcome, pnl, confluence, sources
- `kline_cache`: symbol, interval, OHLCV (gelecek optimizasyon için hazır)

**Performans:**
- İlk istek: ~12 sn (720 mum hesaplama + DB yazma)
- Sonraki istekler: **55ms** (218× hızlanma)

---

## TP/SL Hesaplaması

```
SL  = entry ± ATR × 1.3    (stop hunt koruması)
TP1 = entry ± risk × 1.5   (R:R = 1:1.5)
TP2 = entry ± risk × 3.0   (R:R = 1:3.0)

risk = |entry - SL|
```

AMD detector'da ek olarak:
- SL: Judas Swing extreme + ATR×0.5 buffer (öncelikli)
- SL: Asia range extreme + ATR×0.5 (yedek)
- TP2: Unswept liquidity pool (varsa risk-based TP2'yi yükseltir)

---

## Veri Akışı — Sinyal Oluşumu

```
Binance WS/REST
    │
    ├─ Klines (OHLCV) ──────────────→ AMD Engine
    │    │                                 │
    │    │                                 ├─ Asia Range
    │    │                                 ├─ Judas Swing
    │    │                                 ├─ CHoCH
    │    │                                 ├─ Order Blocks
    │    │                                 ├─ FVG
    │    │                                 └─ EMA Trend
    │    │
    │    └─ Backtest Loop (window=40)──→ Signal Generation
    │         │                              │
    │         ├─ Accumulation detect          ├─ confluence_score ≥ 35?
    │         ├─ Manipulation sweep           ├─ session OR volume OR AMD?
    │         └─ OB/FVG entry                 └─ → SINYAL (veya ATLA)
    │
    ├─ Orderbook (depth 10) ─────────→ OFI Engine
    │                                      │
    │                                      ├─ Static OBI
    │                                      ├─ Multi-level OFI + PCA
    │                                      └─ Micro-price
    │
    ├─ Orderbook ────────────────────→ Microstructure Engine
    │                                      │
    │                                      ├─ VAMP
    │                                      └─ Avellaneda-Stoikov
    │
    └─ Klines (200 bar × 2 coin) ───→ StatArb Engine
                                           │
                                           ├─ Engle-Granger
                                           ├─ Kalman Filter
                                           └─ Z-score
```

---

## Dosya Yapısı

```
crypto-trading-web/
├── backend/
│   ├── app/
│   │   ├── main.py                      ← Tüm API endpoints
│   │   ├── core/
│   │   │   ├── config.py                ← Settings (API keys)
│   │   │   ├── db.py                    ← PostgreSQL cache helpers
│   │   │   └── logging.py
│   │   ├── trading/
│   │   │   ├── amd_detector.py          ← AMD + ICT engine
│   │   │   ├── market_microstructure.py ← OFI + VAMP + A-S engine
│   │   │   ├── statistical_arbitrage.py ← StatArb + Kalman engine
│   │   │   └── confluence_engine.py     ← 4 engine birleştirici
│   │   └── services/
│   │       └── binance_ws.py            ← Binance WS/REST bağlantısı
│   ├── docker-compose.yml
│   └── Dockerfile

crypto-trader-mobile/
├── App.tsx                               ← 6 tab navigation
├── src/
│   ├── screens/
│   │   ├── PortfolioScreen.tsx           ← Bakiye + trade geçmişi
│   │   ├── ChartScreen.tsx              ← Candlestick + AMD zones + MicroBar
│   │   ├── SignalsScreen.tsx            ← Confluence card + sinyaller + sim
│   │   ├── AnalysisScreen.tsx           ← 12 coin confluence dashboard
│   │   ├── StatArbScreen.tsx            ← Kointegre çiftler + Z-score
│   │   └── SettingsScreen.tsx           ← Config + Guide rehber
│   ├── components/
│   │   └── TradeConfirmModal.tsx         ← Semi-auto trade onay
│   └── services/
│       ├── api.ts                        ← Tüm API çağrıları
│       └── notifications.ts             ← Push notification
```
