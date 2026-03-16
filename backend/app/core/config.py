"""
Application Configuration
"""

from pydantic_settings import BaseSettings
from pydantic import field_validator
from typing import List, Optional
import os
from pathlib import Path


class Settings(BaseSettings):
    """Application settings and configuration"""

    # Application
    APP_NAME: str = "Crypto Trading Web Platform"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # Database
    DATABASE_URL: str = (
        "postgresql://postgres:password@localhost:5432/crypto_trading_db"
    )
    REDIS_URL: str = "redis://localhost:6379/0"

    # Security
    SECRET_KEY: str = "your-super-secret-jwt-key-change-this-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # CORS
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # Exchange API Keys
    BINANCE_API_KEY: Optional[str] = None
    BINANCE_SECRET_KEY: Optional[str] = None
    BINANCE_TESTNET: bool = True

    COINBASE_API_KEY: Optional[str] = None
    COINBASE_SECRET_KEY: Optional[str] = None
    COINBASE_PASSPHRASE: Optional[str] = None
    COINBASE_SANDBOX: bool = True

    BYBIT_API_KEY: Optional[str] = None
    BYBIT_SECRET_KEY: Optional[str] = None
    BYBIT_TESTNET: bool = True

    # Trading Configuration
    DEFAULT_TIMEFRAME: str = "1h"
    MAX_POSITION_SIZE: float = 1000.0
    RISK_PERCENTAGE: float = 2.0
    MAX_DAILY_LOSS: float = 500.0

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/trading.log"

    # WebSocket
    WS_HOST: str = "0.0.0.0"
    WS_PORT: int = 8001

    # External Services
    TELEGRAM_BOT_TOKEN: Optional[str] = None
    TELEGRAM_CHAT_ID: Optional[str] = None
    TRADINGVIEW_WEBHOOK_SECRET: Optional[str] = None

    # Celery
    CELERY_BROKER_URL: str = "redis://localhost:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/2"

    # Monitoring
    PROMETHEUS_PORT: int = 8000
    HEALTH_CHECK_PORT: int = 8080

    # API Key Auth (mobile app + external access)
    APP_API_KEY: Optional[str] = None

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v):
        if isinstance(v, str):
            return [i.strip() for i in v.split(",")]
        elif isinstance(v, list):
            return v
        raise ValueError("CORS_ORIGINS must be a list or comma-separated string")

    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
LOGS_DIR = BASE_DIR / "logs"
DATA_DIR = BASE_DIR / "data"

# Create directories if they don't exist
LOGS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
