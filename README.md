# Crypto Trading Web Platform

TradingView benzeri profesyonel kripto para ticaret arayüzü. AMD (Accumulation, Manipulation, Distribution) algoritması ve Smart Money Concepts ile gelişmiş teknik analiz destekli trading platformu.

## 🚀 Özellikler

### 📊 Gelişmiş Grafik Sistemi
- **TradingView Charting Library** entegrasyonu
- Real-time candlestick charts
- 50+ Teknik gösterge (Moving Averages, RSI, MACD, Bollinger Bands vb.)
- **Smart Money Concepts** göstergeleri:
  - Order Blocks
  - Fair Value Gaps (FVG)
  - Break of Structure (BOS)
  - Change of Character (ChoCH)
  - Liquidity Sweeps

### 🤖 AMD Algorithm Implementation
- **Accumulation Phase** tespiti
- **Manipulation** (fakeout) sinyalleri
- **Distribution** döngüsü analizi
- Power of 3 (PO3) zaman bazlı analiz
- Session-based trading (Asia, London, New York)

### 💹 Trading Features
- Real-time order book
- Multiple exchange support (CCXT entegrasyonu)
- Position management
- Risk management tools
- Trading bot entegrasyonu

### 🛡️ Güvenlik
- API key encryption
- IP whitelisting
- 2FA support
- Minimum privilege principle

## 🏗️ Teknoloji Stack

### Frontend
- **React 18** + **TypeScript**
- **TradingView Charting Library**
- **Material-UI v5**
- **Zustand** (State management)
- **React Query** (Server state)
- **Socket.io-client** (Real-time data)

### Backend
- **Python FastAPI**
- **WebSocket** (Live data streaming)
- **CCXT** (Exchange APIs)
- **PostgreSQL** (Database)
- **Redis** (Caching)
- **Celery** (Async tasks)

### Infrastructure
- **Docker** & **Docker Compose**
- **Nginx** (Reverse proxy)
- **uvicorn** (ASGI server)

## 📁 Proje Yapısı

```
crypto-trading-web/
├── frontend/                 # React frontend
│   ├── src/
│   │   ├── components/       # UI components
│   │   ├── hooks/           # Custom hooks
│   │   ├── services/        # API services
│   │   ├── stores/          # Zustand stores
│   │   ├── types/           # TypeScript types
│   │   └── utils/           # Utility functions
│   └── public/
├── backend/                  # FastAPI backend
│   ├── app/
│   │   ├── api/             # API routes
│   │   ├── core/            # Core settings
│   │   ├── models/          # Database models
│   │   ├── services/        # Business logic
│   │   ├── trading/         # Trading algorithms
│   │   └── websocket/       # WebSocket handlers
│   └── tests/
├── docker/                   # Docker configurations
├── docs/                     # Documentation
└── scripts/                  # Utility scripts
```

## 🚀 Quick Start

### Prerequisites
- **Node.js** 18+
- **Python** 3.11+
- **Docker** & **Docker Compose**
- **PostgreSQL** 14+
- **Redis** 6+

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd crypto-trading-web
```

2. **Setup Backend**
```bash
cd backend
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

3. **Setup Frontend**
```bash
cd frontend
npm install
```

4. **Environment Configuration**
```bash
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
# Configure your settings
```

5. **Start with Docker**
```bash
docker-compose up -d
```

## 📖 AMD Algorithm Documentation

### Temel Kavramlar

**AMD Döngüsü**: Kurumsal yatırımcıların (Smart Money) piyasada izlediği 3 aşamalı strateji.

1. **Accumulation (Birikim)**
   - Düşük volatilite
   - Yatay fiyat hareketleri
   - Kurumsal pozisyon biriktirme

2. **Manipulation (Manipülasyon)**
   - Sahte kırılımlar (fakeouts)
   - Stop-loss hunting
   - Likidite süpürme

3. **Distribution (Dağıtım)**
   - Güçlü trend başlangıcı
   - Yüksek hacim
   - Kurumsal pozisyon kapatma

### Smart Money Concepts

#### Order Blocks
```typescript
interface OrderBlock {
  type: 'bullish' | 'bearish';
  high: number;
  low: number;
  timestamp: Date;
  strength: number; // 1-5 scale
}
```

#### Fair Value Gaps (FVG)
```typescript
interface FairValueGap {
  gapHigh: number;
  gapLow: number;
  direction: 'up' | 'down';
  filled: boolean;
  timestamp: Date;
}
```

## 🔧 Configuration

### Exchange API Setup
```typescript
// backend/app/config/exchanges.py
EXCHANGES = {
    'binance': {
        'api_key': os.getenv('BINANCE_API_KEY'),
        'secret': os.getenv('BINANCE_SECRET'),
        'sandbox': True,  # Use testnet
    },
    'coinbase': {
        'api_key': os.getenv('COINBASE_API_KEY'),
        'secret': os.getenv('COINBASE_SECRET'),
    }
}
```

### Trading Bot Integration
```typescript
// backend/app/trading/amd_strategy.py
class AMDStrategy:
    def analyze_accumulation(self, data: pd.DataFrame) -> bool:
        """Accumulation phase detection"""
        
    def detect_manipulation(self, data: pd.DataFrame) -> bool:
        """Manipulation/fakeout detection"""
        
    def identify_distribution(self, data: pd.DataFrame) -> bool:
        """Distribution phase identification"""
```

## 📊 Trading Dashboard

### Main Components
- **Chart Panel**: TradingView charts with custom indicators
- **Order Book**: Real-time market depth
- **Trade History**: Recent trades and positions
- **Bot Control**: Algorithm settings and monitoring
- **Risk Management**: Position sizing and risk metrics

### Custom Indicators
- **AMD Phase Detector**
- **Session Highlighter** (Asia/London/NY)
- **Liquidity Levels**
- **Smart Money Structure**
- **Order Flow Analysis**

## 🛡️ Security Best Practices

### API Security
- API keys encrypted at rest
- IP whitelisting for API access
- Read-only permissions for trading view
- Separate API keys for live trading

### Risk Management
- Maximum position size limits
- Daily loss limits
- Kill switches for emergency stops
- Real-time monitoring alerts

## 📈 Performance Metrics

### Backtesting Framework
- **Walk-forward analysis**
- **Monte Carlo simulations**
- **Out-of-sample testing**
- **Market regime analysis**

### Key Metrics
- **Sharpe Ratio** > 1.5
- **Maximum Drawdown** < 10%
- **Win Rate** (strategy dependent)
- **Profit Factor** > 1.3

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Support

- **Documentation**: [docs/](docs/)
- **Issues**: GitHub Issues
- **Discord**: [Community Server](https://discord.gg/your-server)
- **Email**: support@cryptotradingweb.com

## ⚠️ Disclaimer

Bu yazılım eğitim ve araştırma amaçlıdır. Finansal yatırım tavsiyesi değildir. Kendi riskinizle kullanın.