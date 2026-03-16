"""
Market Sentiment Analysis Module
Analyzes market sentiment from news, social media, and price action
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import asyncio
import re
import json
from sklearn.preprocessing import StandardScaler

from app.core.logging import get_logger

logger = get_logger(__name__)


class SentimentType(Enum):
    """Sentiment classification types"""

    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"
    EXTREME_FEAR = "extreme_fear"
    EXTREME_GREED = "extreme_greed"


@dataclass
class SentimentScore:
    """Individual sentiment score from a source"""

    source: str
    score: float  # -1.0 (very bearish) to +1.0 (very bullish)
    confidence: float
    timestamp: datetime
    sentiment_type: SentimentType
    metadata: Dict = None


@dataclass
class MarketSentiment:
    """Aggregated market sentiment analysis"""

    overall_sentiment: SentimentType
    composite_score: float  # -1.0 to +1.0
    confidence: float
    fear_greed_index: float  # 0-100 scale
    sentiment_momentum: float  # Rate of change
    sources: List[SentimentScore]
    price_sentiment: float
    social_sentiment: float
    news_sentiment: float
    options_sentiment: float
    timestamp: datetime


@dataclass
class SentimentMetrics:
    """Historical sentiment metrics and analysis"""

    volatility_regime: str
    sentiment_divergence: float  # Divergence between price and sentiment
    sentiment_extremes: int  # Count of extreme readings in period
    mean_reversion_signal: float
    trend_confirmation: float
    contrarian_signal: float


class SentimentAnalyzer:
    """Advanced market sentiment analysis system"""

    def __init__(
        self,
        lookback_days: int = 30,
        fear_greed_weight: float = 0.3,
        price_weight: float = 0.4,
        social_weight: float = 0.2,
        news_weight: float = 0.1,
    ):
        self.lookback_days = lookback_days
        self.fear_greed_weight = fear_greed_weight
        self.price_weight = price_weight
        self.social_weight = social_weight
        self.news_weight = news_weight

        # Sentiment history storage
        self.sentiment_history: Dict[str, List[MarketSentiment]] = {}
        self.price_data_cache: Dict[str, pd.DataFrame] = {}

        logger.info("📊 Sentiment Analyzer initialized")

    async def analyze_market_sentiment(self, symbol: str) -> MarketSentiment:
        """
        Analyze comprehensive market sentiment for a symbol
        """
        timestamp = datetime.now()

        # Gather sentiment from multiple sources
        sentiment_sources = await self._gather_sentiment_sources(symbol)

        # Calculate composite sentiment score
        composite_score = self._calculate_composite_score(sentiment_sources)

        # Determine overall sentiment type
        overall_sentiment = self._classify_sentiment(composite_score)

        # Calculate fear & greed index
        fear_greed_index = self._calculate_fear_greed_index(sentiment_sources, symbol)

        # Calculate sentiment momentum
        sentiment_momentum = self._calculate_sentiment_momentum(symbol, composite_score)

        # Calculate confidence based on source agreement
        confidence = self._calculate_confidence(sentiment_sources)

        # Categorize sentiment components
        price_sentiment = self._extract_sentiment_by_source(
            sentiment_sources, "price_action"
        )
        social_sentiment = self._extract_sentiment_by_source(
            sentiment_sources, "social_media"
        )
        news_sentiment = self._extract_sentiment_by_source(sentiment_sources, "news")
        options_sentiment = self._extract_sentiment_by_source(
            sentiment_sources, "options_flow"
        )

        sentiment = MarketSentiment(
            overall_sentiment=overall_sentiment,
            composite_score=composite_score,
            confidence=confidence,
            fear_greed_index=fear_greed_index,
            sentiment_momentum=sentiment_momentum,
            sources=sentiment_sources,
            price_sentiment=price_sentiment,
            social_sentiment=social_sentiment,
            news_sentiment=news_sentiment,
            options_sentiment=options_sentiment,
            timestamp=timestamp,
        )

        # Store in history
        if symbol not in self.sentiment_history:
            self.sentiment_history[symbol] = []
        self.sentiment_history[symbol].append(sentiment)

        # Keep only recent history
        cutoff_date = timestamp - timedelta(days=self.lookback_days)
        self.sentiment_history[symbol] = [
            s for s in self.sentiment_history[symbol] if s.timestamp > cutoff_date
        ]

        return sentiment

    async def _gather_sentiment_sources(self, symbol: str) -> List[SentimentScore]:
        """Gather sentiment data from multiple sources"""
        sources = []
        timestamp = datetime.now()

        # Price action sentiment
        price_sentiment = await self._analyze_price_sentiment(symbol)
        sources.append(
            SentimentScore(
                source="price_action",
                score=price_sentiment,
                confidence=0.8,
                timestamp=timestamp,
                sentiment_type=self._score_to_sentiment_type(price_sentiment),
            )
        )

        # Social media sentiment (simulated)
        social_sentiment = self._simulate_social_sentiment()
        sources.append(
            SentimentScore(
                source="social_media",
                score=social_sentiment,
                confidence=0.6,
                timestamp=timestamp,
                sentiment_type=self._score_to_sentiment_type(social_sentiment),
            )
        )

        # News sentiment (simulated)
        news_sentiment = self._simulate_news_sentiment()
        sources.append(
            SentimentScore(
                source="news",
                score=news_sentiment,
                confidence=0.7,
                timestamp=timestamp,
                sentiment_type=self._score_to_sentiment_type(news_sentiment),
            )
        )

        # Options flow sentiment (simulated)
        options_sentiment = self._simulate_options_sentiment()
        sources.append(
            SentimentScore(
                source="options_flow",
                score=options_sentiment,
                confidence=0.9,
                timestamp=timestamp,
                sentiment_type=self._score_to_sentiment_type(options_sentiment),
            )
        )

        # Technical indicators sentiment
        technical_sentiment = await self._analyze_technical_sentiment(symbol)
        sources.append(
            SentimentScore(
                source="technical_indicators",
                score=technical_sentiment,
                confidence=0.85,
                timestamp=timestamp,
                sentiment_type=self._score_to_sentiment_type(technical_sentiment),
            )
        )

        return sources

    async def _analyze_price_sentiment(self, symbol: str) -> float:
        """Analyze sentiment based on price action patterns"""
        # This would normally fetch real price data
        # For demo, generate realistic price-based sentiment

        # Simulate different price patterns
        current_time = datetime.now().hour

        if current_time < 8:  # Early morning - neutral to bearish
            return np.random.normal(-0.1, 0.3)
        elif current_time < 16:  # Trading hours - more volatile
            return np.random.normal(0.0, 0.4)
        else:  # After hours - less extreme
            return np.random.normal(0.05, 0.25)

    def _simulate_social_sentiment(self) -> float:
        """Simulate social media sentiment analysis"""
        # In production, this would analyze Twitter, Reddit, etc.
        # For demo, generate realistic social sentiment patterns

        # Social sentiment tends to be more extreme and noisy
        base_sentiment = np.random.normal(0, 0.3)

        # Add some trend following behavior
        trend_factor = np.random.choice([-1, 1]) * np.random.exponential(0.2)

        return np.clip(base_sentiment + trend_factor, -1.0, 1.0)

    def _simulate_news_sentiment(self) -> float:
        """Simulate news sentiment analysis"""
        # In production, this would analyze news articles, earnings, etc.
        # News sentiment tends to be less extreme but more persistent

        # Generate news-like sentiment patterns
        if np.random.random() < 0.1:  # 10% chance of major news
            return np.random.choice([-0.8, 0.8]) + np.random.normal(0, 0.1)
        else:  # Regular news cycle
            return np.random.normal(0, 0.2)

    def _simulate_options_sentiment(self) -> float:
        """Simulate options flow sentiment"""
        # In production, this would analyze put/call ratios, unusual activity
        # Options sentiment is usually the most reliable

        # Generate options flow patterns
        put_call_ratio = np.random.gamma(2, 0.3)  # Skewed distribution

        # Convert put/call ratio to sentiment score
        # Lower put/call ratio = more bullish
        sentiment = 1.0 - 2.0 * (put_call_ratio / (put_call_ratio + 1.0))

        return np.clip(sentiment, -1.0, 1.0)

    async def _analyze_technical_sentiment(self, symbol: str) -> float:
        """Analyze sentiment from technical indicators"""
        # Combine multiple technical indicators for sentiment

        # RSI-based sentiment
        rsi = 50 + np.random.normal(0, 15)  # Simulated RSI
        rsi_sentiment = (rsi - 50) / 50  # Normalize to -1,1

        # MACD-based sentiment
        macd_signal = np.random.normal(0, 0.3)

        # Moving average sentiment
        ma_sentiment = np.random.normal(0, 0.25)

        # Volume-based sentiment
        volume_sentiment = np.random.normal(0, 0.2)

        # Weighted combination
        technical_sentiment = (
            0.3 * np.clip(rsi_sentiment, -1, 1)
            + 0.3 * np.clip(macd_signal, -1, 1)
            + 0.25 * np.clip(ma_sentiment, -1, 1)
            + 0.15 * np.clip(volume_sentiment, -1, 1)
        )

        return np.clip(technical_sentiment, -1.0, 1.0)

    def _calculate_composite_score(self, sources: List[SentimentScore]) -> float:
        """Calculate weighted composite sentiment score"""
        if not sources:
            return 0.0

        weight_map = {
            "price_action": self.price_weight,
            "social_media": self.social_weight,
            "news": self.news_weight,
            "options_flow": 0.25,  # High weight for options
            "technical_indicators": 0.25,
        }

        weighted_sum = 0.0
        total_weight = 0.0

        for source in sources:
            weight = weight_map.get(source.source, 0.1)
            confidence_weight = weight * source.confidence

            weighted_sum += source.score * confidence_weight
            total_weight += confidence_weight

        return weighted_sum / total_weight if total_weight > 0 else 0.0

    def _calculate_fear_greed_index(
        self, sources: List[SentimentScore], symbol: str
    ) -> float:
        """Calculate Fear & Greed Index (0-100 scale)"""
        # Convert sentiment score to 0-100 scale
        composite_score = self._calculate_composite_score(sources)

        # Base index from composite score
        base_index = 50 + (composite_score * 30)  # Maps -1,1 to 20-80

        # Adjust based on volatility (higher vol = more fear)
        volatility_factor = np.random.uniform(0.8, 1.2)  # Simulated volatility
        vol_adjustment = (volatility_factor - 1.0) * -10

        # Adjust based on recent momentum
        momentum_adjustment = np.random.normal(0, 5)

        fear_greed = base_index + vol_adjustment + momentum_adjustment

        return np.clip(fear_greed, 0, 100)

    def _calculate_sentiment_momentum(self, symbol: str, current_score: float) -> float:
        """Calculate rate of change in sentiment"""
        if (
            symbol not in self.sentiment_history
            or len(self.sentiment_history[symbol]) < 2
        ):
            return 0.0

        recent_scores = [s.composite_score for s in self.sentiment_history[symbol][-5:]]
        recent_scores.append(current_score)

        if len(recent_scores) < 2:
            return 0.0

        # Calculate momentum as slope of recent sentiment
        x = np.arange(len(recent_scores))
        momentum = np.polyfit(x, recent_scores, 1)[0]  # Linear slope

        return np.clip(momentum * 10, -1.0, 1.0)  # Scale to -1,1

    def _calculate_confidence(self, sources: List[SentimentScore]) -> float:
        """Calculate confidence based on source agreement"""
        if not sources:
            return 0.0

        scores = [s.score for s in sources]
        confidences = [s.confidence for s in sources]

        # Agreement based on standard deviation of scores
        score_std = np.std(scores) if len(scores) > 1 else 0.0
        agreement = 1.0 - min(score_std / 0.5, 1.0)  # Lower std = higher agreement

        # Average source confidence
        avg_confidence = np.mean(confidences)

        # Combined confidence
        return agreement * 0.6 + avg_confidence * 0.4

    def _extract_sentiment_by_source(
        self, sources: List[SentimentScore], source_type: str
    ) -> float:
        """Extract sentiment score for specific source type"""
        for source in sources:
            if source.source == source_type:
                return source.score
        return 0.0

    def _score_to_sentiment_type(self, score: float) -> SentimentType:
        """Convert numerical score to sentiment type"""
        if score > 0.7:
            return SentimentType.EXTREME_GREED
        elif score > 0.3:
            return SentimentType.BULLISH
        elif score < -0.7:
            return SentimentType.EXTREME_FEAR
        elif score < -0.3:
            return SentimentType.BEARISH
        else:
            return SentimentType.NEUTRAL

    def _classify_sentiment(self, score: float) -> SentimentType:
        """Classify overall sentiment based on composite score"""
        return self._score_to_sentiment_type(score)

    def analyze_sentiment_metrics(self, symbol: str) -> Optional[SentimentMetrics]:
        """Analyze historical sentiment patterns and generate trading signals"""
        if (
            symbol not in self.sentiment_history
            or len(self.sentiment_history[symbol]) < 10
        ):
            return None

        history = self.sentiment_history[symbol]
        scores = [s.composite_score for s in history]
        timestamps = [s.timestamp for s in history]

        # Volatility regime detection
        score_volatility = np.std(scores[-20:]) if len(scores) >= 20 else np.std(scores)
        if score_volatility > 0.4:
            volatility_regime = "high"
        elif score_volatility < 0.2:
            volatility_regime = "low"
        else:
            volatility_regime = "normal"

        # Sentiment divergence (compare recent sentiment to price action)
        recent_sentiment = np.mean(scores[-5:])
        # This would normally compare to actual price momentum
        simulated_price_momentum = np.random.normal(0, 0.3)
        sentiment_divergence = recent_sentiment - simulated_price_momentum

        # Count extreme sentiment readings
        extreme_threshold = 0.7
        sentiment_extremes = sum(1 for s in scores[-20:] if abs(s) > extreme_threshold)

        # Mean reversion signal (contrarian indicator)
        current_sentiment = scores[-1] if scores else 0.0
        historical_mean = np.mean(scores)
        mean_reversion_signal = -(current_sentiment - historical_mean)

        # Trend confirmation signal
        if len(scores) >= 5:
            recent_trend = np.polyfit(range(5), scores[-5:], 1)[0]
            trend_confirmation = np.sign(recent_sentiment) * np.sign(recent_trend)
        else:
            trend_confirmation = 0.0

        # Contrarian signal strength
        contrarian_signal = abs(current_sentiment) * (
            1 if sentiment_extremes > 3 else 0.5
        )

        return SentimentMetrics(
            volatility_regime=volatility_regime,
            sentiment_divergence=sentiment_divergence,
            sentiment_extremes=sentiment_extremes,
            mean_reversion_signal=mean_reversion_signal,
            trend_confirmation=trend_confirmation,
            contrarian_signal=contrarian_signal,
        )

    def get_sentiment_summary(self, symbol: str) -> Dict:
        """Get comprehensive sentiment summary for a symbol"""
        if symbol not in self.sentiment_history:
            return {"error": "No sentiment data available"}

        latest_sentiment = self.sentiment_history[symbol][-1]
        metrics = self.analyze_sentiment_metrics(symbol)

        # Recent history summary
        recent_scores = [s.composite_score for s in self.sentiment_history[symbol][-7:]]

        summary = {
            "symbol": symbol,
            "timestamp": latest_sentiment.timestamp.isoformat(),
            "current_sentiment": {
                "overall": latest_sentiment.overall_sentiment.value,
                "score": round(latest_sentiment.composite_score, 3),
                "confidence": round(latest_sentiment.confidence, 3),
                "fear_greed_index": round(latest_sentiment.fear_greed_index, 1),
                "momentum": round(latest_sentiment.sentiment_momentum, 3),
            },
            "sentiment_breakdown": {
                "price_action": round(latest_sentiment.price_sentiment, 3),
                "social_media": round(latest_sentiment.social_sentiment, 3),
                "news": round(latest_sentiment.news_sentiment, 3),
                "options_flow": round(latest_sentiment.options_sentiment, 3),
            },
            "recent_history": {
                "scores_7d": [round(s, 3) for s in recent_scores],
                "average_7d": round(np.mean(recent_scores), 3),
                "volatility_7d": round(np.std(recent_scores), 3),
            },
        }

        if metrics:
            summary["metrics"] = {
                "volatility_regime": metrics.volatility_regime,
                "sentiment_divergence": round(metrics.sentiment_divergence, 3),
                "extreme_readings": metrics.sentiment_extremes,
                "mean_reversion_signal": round(metrics.mean_reversion_signal, 3),
                "trend_confirmation": round(metrics.trend_confirmation, 3),
                "contrarian_signal": round(metrics.contrarian_signal, 3),
            }

        return summary

    def get_trading_signals(self, symbol: str) -> Dict:
        """Generate trading signals based on sentiment analysis"""
        metrics = self.analyze_sentiment_metrics(symbol)
        if not metrics or symbol not in self.sentiment_history:
            return {"error": "Insufficient data for signal generation"}

        latest_sentiment = self.sentiment_history[symbol][-1]

        signals = {
            "symbol": symbol,
            "timestamp": datetime.now().isoformat(),
            "signals": [],
        }

        # Contrarian signals based on extreme sentiment
        if latest_sentiment.composite_score > 0.7:
            signals["signals"].append(
                {
                    "type": "contrarian_sell",
                    "strength": min(latest_sentiment.composite_score, 1.0),
                    "reason": "Extreme bullish sentiment - potential reversal",
                }
            )
        elif latest_sentiment.composite_score < -0.7:
            signals["signals"].append(
                {
                    "type": "contrarian_buy",
                    "strength": min(abs(latest_sentiment.composite_score), 1.0),
                    "reason": "Extreme bearish sentiment - potential reversal",
                }
            )

        # Momentum signals
        if abs(latest_sentiment.sentiment_momentum) > 0.3:
            signal_type = (
                "momentum_buy"
                if latest_sentiment.sentiment_momentum > 0
                else "momentum_sell"
            )
            signals["signals"].append(
                {
                    "type": signal_type,
                    "strength": min(abs(latest_sentiment.sentiment_momentum), 1.0),
                    "reason": f"Strong sentiment momentum: {latest_sentiment.sentiment_momentum:.3f}",
                }
            )

        # Divergence signals
        if abs(metrics.sentiment_divergence) > 0.4:
            signal_type = (
                "divergence_buy"
                if metrics.sentiment_divergence < 0
                else "divergence_sell"
            )
            signals["signals"].append(
                {
                    "type": signal_type,
                    "strength": min(abs(metrics.sentiment_divergence), 1.0),
                    "reason": f"Sentiment-price divergence detected",
                }
            )

        return signals


# Global sentiment analyzer instance
sentiment_analyzer = SentimentAnalyzer()


async def analyze_symbol_sentiment(symbol: str) -> MarketSentiment:
    """Convenience function for analyzing symbol sentiment"""
    return await sentiment_analyzer.analyze_market_sentiment(symbol)


def get_sentiment_metrics(symbol: str) -> Optional[SentimentMetrics]:
    """Get sentiment metrics for a symbol"""
    return sentiment_analyzer.analyze_sentiment_metrics(symbol)
