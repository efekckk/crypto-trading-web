# 🚀 Crypto Trading Web Platform - Kurulum Rehberi

Bu dokümanda **TradingView benzeri** kripto para ticaret platformunu nasıl kuracağınızı bulacaksınız.

## 📋 Sistem Gereksinimleri

### Minimum Gereksinimler
- **Docker** 20.10+
- **Docker Compose** 2.0+
- **Node.js** 18+ (geliştirme için)
- **Python** 3.11+ (geliştirme için)
- **4GB RAM**
- **10GB Disk Alanı**

### Önerilen Sistem
- **8GB RAM** (real-time veri işleme için)
- **20GB SSD** (performans için)
- **Güvenilir internet bağlantısı** (borsa API'leri için)

## ⚡ Hızlı Başlangıç (Docker ile)

### 1. Projeyi İndirin
```bash
git clone https://github.com/your-username/crypto-trading-web.git
cd crypto-trading-web
```

### 2. Çevre Değişkenlerini Ayarlayın
```bash
# Backend için environment ayarları
cp backend/.env.example backend/.env
```

`.env` dosyasını düzenleyin:
```bash
# Exchange API Keys (TEST ANAHTARLARI KULLANIN!)
BINANCE_API_KEY=your_binance_testnet_api_key
BINANCE_SECRET_KEY=your_binance_testnet_secret_key
BINANCE_TESTNET=true

# Database
DATABASE_URL=postgresql://postgres:password@postgres:5432/crypto_trading_db
REDIS_URL=redis://redis:6379/0

# Security
SECRET_KEY=your-super-secret-jwt-key-change-this-in-production
```

### 3. Platformu Başlatın
```bash
docker-compose up -d
```

### 4. Platformu Açın
- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs

## 🔧 Geliştirici Kurulumu

### Backend Kurulumu
```bash
cd backend

# Python virtual environment oluşturun
python -m venv venv
source venv/bin/activate  # Linux/Mac
# veya venv\Scripts\activate  # Windows

# Bağımlılıkları yükleyin
pip install -r requirements.txt

# Veritabanı ve Redis'i başlatın
docker-compose up -d postgres redis

# Backend'i başlatın
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend Kurulumu
```bash
cd frontend

# Bağımlılıkları yükleyin
npm install

# Development server'ı başlatın
npm run dev
```

## 🏗️ Proje Yapısı

```
crypto-trading-web/
├── backend/                 # Python FastAPI backend
│   ├── app/
│   │   ├── api/            # REST API endpoints
│   │   ├── core/           # Core configuration
│   │   ├── models/         # Database models
│   │   ├── services/       # Business logic
│   │   ├── trading/        # Trading algorithms
│   │   └── websocket/      # WebSocket handlers
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/               # React TypeScript frontend
│   ├── src/
│   │   ├── components/     # React components
│   │   ├── hooks/         # Custom hooks
│   │   ├── services/      # API services
│   │   ├── stores/        # Zustand stores
│   │   └── types/         # TypeScript types
│   ├── package.json
│   └── Dockerfile
│
├── docker/                # Docker configurations
├── docs/                  # Documentation
└── docker-compose.yml
```

## 🎯 Temel Özellikler

### 📊 Trading Dashboard
- **TradingView benzeri grafik interface**
- **Responsive grid layout** (sürükle-bırak)
- **Real-time price feeds** (WebSocket)
- **Multiple timeframes** (1m, 5m, 1h, 4h, 1d)

### 🤖 AMD Algorithm
- **Accumulation phase** detection
- **Manipulation** (fakeout) identification
- **Distribution phase** analysis
- **Smart Money Concepts** (Order Blocks, FVG, Liquidity Sweeps)

### 📈 Backtesting Engine
- **Historical data analysis**
- **Performance metrics** (Sharpe ratio, Max DD, Win rate)
- **Risk management** (Kelly Criterion, position sizing)
- **Comprehensive reporting**

### ⚡ Real-time Features
- **Live price updates**
- **Order book data**
- **Position management**
- **Trading signals**

## 📡 API Kullanımı

### Market Data
```bash
# Tüm ticker verilerini alın
curl http://localhost:8000/api/v1/market/tickers

# Specific symbol ticker
curl http://localhost:8000/api/v1/market/ticker/BTC/USDT

# Order book
curl http://localhost:8000/api/v1/market/orderbook/BTC/USDT
```

### AMD Analysis
```bash
# AMD analysis çalıştır
curl -X POST http://localhost:8000/api/v1/analysis/amd \
  -H "Content-Type: application/json" \
  -d '{
    "symbol": "BTC/USDT",
    "timeframe": "1h"
  }'
```

### Backtest
```bash
# Backtest çalıştır
curl -X POST http://localhost:8000/api/v1/backtest/run \
  -H "Content-Type: application/json" \
  -d '{
    "symbol": "BTC/USDT",
    "start_date": "2024-01-01",
    "end_date": "2024-12-31",
    "timeframe": "1h",
    "initial_capital": 10000,
    "risk_per_trade": 0.02
  }'
```

## 🔐 Güvenlik Ayarları

### Exchange API Keys
```bash
# Binance Testnet API Key alın
# 1. testnet.binance.vision adresine gidin
# 2. Test account oluşturun
# 3. API key ve secret oluşturun
# 4. .env dosyasına ekleyin
```

### Güvenlik Protokolleri
- ✅ **API keys encrypt edilir**
- ✅ **IP whitelisting** aktif
- ✅ **Read-only permissions** önerilir
- ✅ **Test ortamı** kullanılır
- ❌ **Withdrawal permissions** VERİLMEZ

## 🐛 Sorun Giderme

### Docker Issues
```bash
# Container'ları yeniden başlatın
docker-compose down && docker-compose up -d

# Logları kontrol edin
docker-compose logs backend
docker-compose logs frontend

# Volume'ları temizleyin
docker system prune -a
```

### Backend Issues
```bash
# Database connection hatası
docker-compose up -d postgres
psql -h localhost -U postgres -d crypto_trading_db

# Redis connection hatası
docker-compose up -d redis
redis-cli -h localhost ping
```

### Frontend Issues
```bash
# Node modules yeniden yükle
rm -rf node_modules package-lock.json
npm install

# Build hatası
npm run build
```

### Exchange API Issues
```bash
# API key test et
curl -X GET 'https://testnet.binance.vision/api/v3/account' \
  -H 'X-MBX-APIKEY: YOUR_API_KEY'

# Network hatası
ping testnet.binance.vision
```

## 📊 Performans Optimizasyonu

### Database
```bash
# PostgreSQL optimizasyon
docker-compose exec postgres psql -U postgres -d crypto_trading_db -c "
  CREATE INDEX idx_trades_symbol ON trades(symbol);
  CREATE INDEX idx_trades_timestamp ON trades(timestamp);
"
```

### Redis
```bash
# Redis memory optimization
docker-compose exec redis redis-cli CONFIG SET maxmemory 512mb
docker-compose exec redis redis-cli CONFIG SET maxmemory-policy allkeys-lru
```

### WebSocket
```bash
# WebSocket connection limit artırın
# nginx.conf dosyasında worker_connections değerini artırın
```

## 🧪 Test Etme

### Backend Tests
```bash
cd backend
python -m pytest tests/ -v
```

### Frontend Tests
```bash
cd frontend
npm run test
```

### End-to-End Tests
```bash
# Tüm servisleri başlatın
docker-compose up -d

# Health check
curl http://localhost:8000/health
curl http://localhost:3000
```

## 📈 Production Deployment

### SSL Certificate
```bash
# Let's Encrypt sertifikası için
certbot --nginx -d yourdomain.com
```

### Environment Variables
```bash
# Production .env
DEBUG=false
SECRET_KEY=your-production-secret-key
DATABASE_URL=postgresql://user:pass@prod-db:5432/crypto_trading_db
```

### Monitoring
```bash
# Prometheus metrics
curl http://localhost:8000/metrics

# Health checks
curl http://localhost:8000/health
```

## 🆘 Destek ve Dokümantasyon

- **API Dokümantasyonu**: http://localhost:8000/docs
- **GitHub Issues**: [Issues](https://github.com/your-username/crypto-trading-web/issues)
- **Discord**: [Community Server](https://discord.gg/your-server)

## ⚠️ Yasal Uyarı

Bu yazılım sadece **eğitim ve araştırma** amaçlıdır. Finansal yatırım tavsiyesi değildir. 

**ÖNEMLİ**: 
- Sadece **test ortamı** kullanın
- **Gerçek para** ile işlem yapmayın
- Risk yönetimi kurallarını uygulayın
- Kendi sorumluluğunuzda kullanın

## 📄 Lisans

MIT License - Detaylar için [LICENSE](LICENSE) dosyasına bakın.