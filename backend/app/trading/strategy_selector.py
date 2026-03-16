"""
Strategy Selector Engine
Automatically classifies assets and recommends optimal trading algorithms
based on market microstructure, volume, spread, and volatility characteristics.

Asset Classification:
  1. Major Assets (BTC, ETH, SOL, BNB)
     - Deep order books, tight spreads (<0.05%)
     - Best for: Market Making, AMD/Wyckoff, StatArb

  2. Liquid Altcoins (LINK, LTC, XRP, ADA, DOT, AVAX)
     - High market cap, moderate spreads (0.05-0.5%)
     - Best for: Trend Following, Momentum, Sentiment Analysis

  3. Low-Cap / Meme Coins (DOGE, PEPE, new listings)
     - Low liquidity, wide spreads (1-5%+)
     - Best for: Sentiment Analysis, Manipulation Detection
     - Warning: Market Making / Grid strategies will fail here
"""

import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

from app.core.logging import get_logger

logger = get_logger(__name__)


# ─── Enums & Data Classes ────────────────────────────────────────


class AssetTier(Enum):
    """Asset classification tiers"""

    MAJOR = "major"  # BTC, ETH, SOL, BNB
    LIQUID_ALTCOIN = "liquid_altcoin"  # LINK, LTC, XRP, ADA, DOT, AVAX
    LOW_CAP_MEME = "low_cap_meme"  # DOGE, PEPE, new listings
    UNKNOWN = "unknown"


class StrategyType(Enum):
    """Available trading strategy types"""

    MARKET_MAKING = "market_making"
    GRID_TRADING = "grid_trading"
    AMD_WYCKOFF = "amd_wyckoff"
    STATISTICAL_ARBITRAGE = "stat_arb"
    TREND_FOLLOWING = "trend_following"
    MOMENTUM = "momentum"
    SENTIMENT_ANALYSIS = "sentiment_analysis"
    MANIPULATION_DETECTION = "manipulation_detection"
    MEAN_REVERSION = "mean_reversion"
    BREAKOUT = "breakout"


class RiskLevel(Enum):
    """Strategy risk levels"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    EXTREME = "extreme"


@dataclass
class AssetProfile:
    """Complete profile of an asset's market characteristics"""

    symbol: str
    tier: AssetTier
    daily_volume_usd: float
    spread_pct: float  # Bid-ask spread as percentage
    volatility_24h: float  # 24h price change standard deviation
    market_cap_rank: int  # Approximate rank
    correlation_to_btc: float  # -1 to 1
    liquidity_score: float  # 0-100, higher = more liquid
    manipulation_risk: float  # 0-1, higher = more risky
    institutional_flow: float  # 0-1, higher = more institutional activity
    social_sensitivity: float  # 0-1, higher = more reactive to social media
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class StrategyRecommendation:
    """A recommended strategy for a specific asset"""

    strategy: StrategyType
    confidence: float  # 0-1, how suitable this strategy is
    risk_level: RiskLevel
    expected_sharpe: float  # Expected Sharpe ratio
    min_capital_usd: float  # Minimum recommended capital
    description: str
    parameters: Dict  # Recommended strategy parameters
    warnings: List[str] = field(default_factory=list)


@dataclass
class AssetStrategyReport:
    """Complete strategy analysis report for an asset"""

    symbol: str
    asset_profile: AssetProfile
    recommended_strategies: List[StrategyRecommendation]
    avoid_strategies: List[Dict]  # Strategies to avoid with reasons
    optimal_pairs: List[str]  # Best pairs for StatArb
    risk_summary: Dict
    timestamp: datetime = field(default_factory=datetime.now)


# ─── Asset Classification ────────────────────────────────────────


# Static classification based on known characteristics
MAJOR_ASSETS = {"btcusdt", "ethusdt", "solusdt", "bnbusdt"}

LIQUID_ALTCOINS = {
    "linkusdt",
    "ltcusdt",
    "xrpusdt",
    "adausdt",
    "dotusdt",
    "avaxusdt",
    "maticusdt",
    "uniusdt",
    "atomusdt",
    "nearusdt",
    "aptusdt",
    "arbusdt",
}

MEME_LOW_CAP = {
    "dogeusdt",
    "shibusdt",
    "pepeusdt",
    "flokiusdt",
    "bonkusdt",
    "wifusdt",
    "memeusdt",
}

# Cointegrated pairs for Statistical Arbitrage
COINTEGRATED_PAIRS = [
    ("btcusdt", "ethusdt", 0.85),  # (symbol_a, symbol_b, correlation)
    ("ethusdt", "ltcusdt", 0.72),
    ("ethusdt", "linkusdt", 0.68),
    ("btcusdt", "solusdt", 0.78),
    ("adausdt", "dotusdt", 0.75),
    ("avaxusdt", "solusdt", 0.70),
    ("xrpusdt", "adausdt", 0.65),
]


class StrategySelector:
    """
    Intelligent strategy selection engine.
    Classifies assets and recommends optimal algorithms based on
    real market data and microstructure analysis.
    """

    def __init__(self):
        self._asset_profiles: Dict[str, AssetProfile] = {}
        logger.info("Strategy Selector Engine initialized")

    # ─── Asset Classification ─────────────────────────────────

    def classify_asset(
        self,
        symbol: str,
        daily_volume_usd: float = 0,
        spread_pct: float = 0,
        volatility_24h: float = 0,
    ) -> AssetTier:
        """
        Classify an asset into a tier based on market characteristics.
        Uses both static mapping and dynamic metrics.
        """
        normalized = symbol.replace("/", "").lower()

        # Static classification first
        if normalized in MAJOR_ASSETS:
            return AssetTier.MAJOR
        if normalized in LIQUID_ALTCOINS:
            return AssetTier.LIQUID_ALTCOIN
        if normalized in MEME_LOW_CAP:
            return AssetTier.LOW_CAP_MEME

        # Dynamic classification based on metrics
        if daily_volume_usd > 500_000_000 and spread_pct < 0.05:
            return AssetTier.MAJOR
        if daily_volume_usd > 10_000_000 and spread_pct < 0.5:
            return AssetTier.LIQUID_ALTCOIN
        if daily_volume_usd < 10_000_000 or spread_pct > 1.0:
            return AssetTier.LOW_CAP_MEME

        return AssetTier.UNKNOWN

    def build_asset_profile(
        self,
        symbol: str,
        price: float,
        volume_24h: float,
        quote_volume_24h: float,
        high_24h: float,
        low_24h: float,
        change_24h_pct: float,
        bid_price: float = 0,
        ask_price: float = 0,
    ) -> AssetProfile:
        """Build a complete asset profile from market data"""

        normalized = symbol.replace("/", "").lower()

        # Calculate spread
        spread_pct = 0.0
        if bid_price > 0 and ask_price > 0:
            spread_pct = ((ask_price - bid_price) / price) * 100

        # Calculate volatility (range-based proxy)
        volatility = 0.0
        if high_24h > 0 and low_24h > 0:
            volatility = ((high_24h - low_24h) / price) * 100

        # Classify
        tier = self.classify_asset(normalized, quote_volume_24h, spread_pct, volatility)

        # Derive scores based on tier and metrics
        liquidity_score = self._calculate_liquidity_score(quote_volume_24h, spread_pct)
        manipulation_risk = self._calculate_manipulation_risk(
            tier, quote_volume_24h, volatility
        )
        institutional_flow = self._calculate_institutional_flow(tier, quote_volume_24h)
        social_sensitivity = self._calculate_social_sensitivity(tier, volatility)
        correlation_to_btc = self._estimate_btc_correlation(normalized)

        # Market cap rank estimate
        market_cap_rank = self._estimate_market_cap_rank(normalized)

        profile = AssetProfile(
            symbol=normalized,
            tier=tier,
            daily_volume_usd=quote_volume_24h,
            spread_pct=spread_pct,
            volatility_24h=volatility,
            market_cap_rank=market_cap_rank,
            correlation_to_btc=correlation_to_btc,
            liquidity_score=liquidity_score,
            manipulation_risk=manipulation_risk,
            institutional_flow=institutional_flow,
            social_sensitivity=social_sensitivity,
        )

        self._asset_profiles[normalized] = profile
        return profile

    # ─── Strategy Recommendations ─────────────────────────────

    def recommend_strategies(self, profile: AssetProfile) -> AssetStrategyReport:
        """
        Generate comprehensive strategy recommendations for an asset
        based on its profile and market characteristics.
        """
        recommended = []
        avoid = []

        if profile.tier == AssetTier.MAJOR:
            recommended, avoid = self._strategies_for_major(profile)
        elif profile.tier == AssetTier.LIQUID_ALTCOIN:
            recommended, avoid = self._strategies_for_liquid_altcoin(profile)
        elif profile.tier == AssetTier.LOW_CAP_MEME:
            recommended, avoid = self._strategies_for_meme(profile)
        else:
            recommended, avoid = self._strategies_for_unknown(profile)

        # Find optimal StatArb pairs
        optimal_pairs = self._find_optimal_pairs(profile.symbol)

        # Risk summary
        risk_summary = {
            "overall_risk": self._assess_overall_risk(profile),
            "liquidity_risk": "low"
            if profile.liquidity_score > 70
            else "medium"
            if profile.liquidity_score > 40
            else "high",
            "manipulation_risk": "low"
            if profile.manipulation_risk < 0.3
            else "medium"
            if profile.manipulation_risk < 0.6
            else "high",
            "volatility_risk": "low"
            if profile.volatility_24h < 3
            else "medium"
            if profile.volatility_24h < 8
            else "high",
            "max_recommended_position_pct": self._max_position_size(profile),
        }

        return AssetStrategyReport(
            symbol=profile.symbol,
            asset_profile=profile,
            recommended_strategies=sorted(
                recommended, key=lambda x: x.confidence, reverse=True
            ),
            avoid_strategies=avoid,
            optimal_pairs=optimal_pairs,
            risk_summary=risk_summary,
        )

    def _strategies_for_major(
        self, p: AssetProfile
    ) -> Tuple[List[StrategyRecommendation], List[Dict]]:
        """Strategy recommendations for Major Assets (BTC, ETH, SOL, BNB)"""
        recommended = []
        avoid = []

        # 1. Market Making - PRIMARY strategy for majors
        recommended.append(
            StrategyRecommendation(
                strategy=StrategyType.MARKET_MAKING,
                confidence=0.92,
                risk_level=RiskLevel.MEDIUM,
                expected_sharpe=1.8,
                min_capital_usd=50000,
                description="High-frequency liquidity provision with Avellaneda-Stoikov model. "
                "Tight spreads (0.01-0.05%) enable profitable market making with high turnover.",
                parameters={
                    "risk_aversion_gamma": 0.1,
                    "inventory_limit": 10.0,
                    "target_spread_bps": max(1.0, p.spread_pct * 100),
                    "max_position_usd": 100000,
                    "rebalance_interval_seconds": 5,
                },
            )
        )

        # 2. AMD / Wyckoff - Institutional footprint tracking
        recommended.append(
            StrategyRecommendation(
                strategy=StrategyType.AMD_WYCKOFF,
                confidence=0.88,
                risk_level=RiskLevel.MEDIUM,
                expected_sharpe=1.5,
                min_capital_usd=10000,
                description="Smart Money Concepts detection. Institutional accumulation/distribution "
                "phases are most visible in major assets due to the large position sizes required.",
                parameters={
                    "accumulation_lookback_bars": 50,
                    "manipulation_threshold": 0.002,
                    "volume_spike_multiplier": 1.5,
                    "session_filter": ["london", "new_york"],
                    "min_confidence": 0.7,
                },
            )
        )

        # 3. Statistical Arbitrage
        pairs = self._find_optimal_pairs(p.symbol)
        if pairs:
            recommended.append(
                StrategyRecommendation(
                    strategy=StrategyType.STATISTICAL_ARBITRAGE,
                    confidence=0.85,
                    risk_level=RiskLevel.LOW,
                    expected_sharpe=2.0,
                    min_capital_usd=25000,
                    description=f"Pairs trading on cointegrated relationships. "
                    f"Best pairs: {', '.join(pairs[:3])}. "
                    "Exploits temporary price divergences that revert to mean.",
                    parameters={
                        "pairs": pairs[:3],
                        "entry_z_score": 2.0,
                        "exit_z_score": 0.5,
                        "stop_z_score": 3.5,
                        "lookback_period": 100,
                        "half_life_max_days": 30,
                        "hedge_ratio_method": "kalman_filter",
                    },
                )
            )

        # 4. Grid Trading
        recommended.append(
            StrategyRecommendation(
                strategy=StrategyType.GRID_TRADING,
                confidence=0.80,
                risk_level=RiskLevel.LOW,
                expected_sharpe=1.3,
                min_capital_usd=5000,
                description="Range-bound grid strategy. Works best during consolidation phases "
                "where price oscillates within a defined range.",
                parameters={
                    "grid_levels": 20,
                    "grid_spacing_pct": 0.5,
                    "order_size_usd": 500,
                    "range_auto_detect": True,
                },
            )
        )

        # Strategies to AVOID for majors
        avoid.append(
            {
                "strategy": StrategyType.SENTIMENT_ANALYSIS.value,
                "reason": "Major assets are less reactive to social media sentiment. "
                "Institutional order flow dominates price action over retail sentiment.",
            }
        )

        return recommended, avoid

    def _strategies_for_liquid_altcoin(
        self, p: AssetProfile
    ) -> Tuple[List[StrategyRecommendation], List[Dict]]:
        """Strategy recommendations for Liquid Altcoins (LINK, XRP, ADA, etc.)"""
        recommended = []
        avoid = []

        # 1. Trend Following / Momentum - PRIMARY for altcoins
        recommended.append(
            StrategyRecommendation(
                strategy=StrategyType.MOMENTUM,
                confidence=0.90,
                risk_level=RiskLevel.MEDIUM,
                expected_sharpe=1.6,
                min_capital_usd=5000,
                description="Momentum-based strategy. Altcoins are highly reactive to ecosystem news, "
                "partnership announcements, and network upgrades. Once price breaks out, "
                "strong momentum tends to follow.",
                parameters={
                    "fast_ma_period": 9,
                    "slow_ma_period": 21,
                    "rsi_period": 14,
                    "rsi_overbought": 70,
                    "rsi_oversold": 30,
                    "volume_confirmation_multiplier": 1.3,
                    "atr_stop_multiplier": 2.0,
                },
            )
        )

        # 2. Sentiment Analysis - Very effective for altcoins
        recommended.append(
            StrategyRecommendation(
                strategy=StrategyType.SENTIMENT_ANALYSIS,
                confidence=0.85,
                risk_level=RiskLevel.MEDIUM,
                expected_sharpe=1.4,
                min_capital_usd=3000,
                description="NLP-based sentiment tracking. Social media and news flow act as "
                "'price triggers' for altcoins. Sentiment shifts precede price moves "
                "by 2-6 hours on average.",
                parameters={
                    "sources": ["twitter", "reddit", "news"],
                    "sentiment_threshold_buy": 0.3,
                    "sentiment_threshold_sell": -0.3,
                    "sentiment_momentum_weight": 0.6,
                    "contrarian_mode": False,
                    "lookback_hours": 24,
                },
            )
        )

        # 3. Breakout Strategy
        recommended.append(
            StrategyRecommendation(
                strategy=StrategyType.BREAKOUT,
                confidence=0.82,
                risk_level=RiskLevel.MEDIUM,
                expected_sharpe=1.5,
                min_capital_usd=3000,
                description="Volatility breakout strategy. Altcoins frequently consolidate "
                "before explosive moves. Identifies range compression and trades the breakout.",
                parameters={
                    "consolidation_lookback": 20,
                    "breakout_threshold_atr": 1.5,
                    "volume_spike_required": True,
                    "min_consolidation_bars": 10,
                    "target_r_multiple": 3.0,
                },
            )
        )

        # 4. Mean Reversion (shorter timeframes)
        recommended.append(
            StrategyRecommendation(
                strategy=StrategyType.MEAN_REVERSION,
                confidence=0.75,
                risk_level=RiskLevel.LOW,
                expected_sharpe=1.2,
                min_capital_usd=2000,
                description="Short-term mean reversion during range-bound periods. "
                "Effective when altcoins trade within support/resistance bands.",
                parameters={
                    "bollinger_period": 20,
                    "bollinger_std": 2.0,
                    "rsi_oversold": 25,
                    "rsi_overbought": 75,
                    "max_holding_hours": 48,
                },
            )
        )

        # Strategies to AVOID
        avoid.append(
            {
                "strategy": StrategyType.MARKET_MAKING.value,
                "reason": "Spreads are wider (0.05-0.5%) and liquidity is lower. "
                "Market making profitability decreases significantly. "
                "Inventory risk is higher due to larger price swings.",
            }
        )

        return recommended, avoid

    def _strategies_for_meme(
        self, p: AssetProfile
    ) -> Tuple[List[StrategyRecommendation], List[Dict]]:
        """Strategy recommendations for Meme / Low-Cap Coins"""
        recommended = []
        avoid = []

        # 1. Advanced Sentiment Analysis - ONLY viable strategy
        recommended.append(
            StrategyRecommendation(
                strategy=StrategyType.SENTIMENT_ANALYSIS,
                confidence=0.85,
                risk_level=RiskLevel.HIGH,
                expected_sharpe=0.8,
                min_capital_usd=1000,
                description="Advanced social sentiment analysis is the primary edge for meme coins. "
                "TikTok and Twitter/X sentiment data predicts returns 20-35% more accurately "
                "than technical indicators for this asset class.",
                parameters={
                    "sources": ["twitter", "tiktok", "reddit", "telegram"],
                    "sentiment_threshold_buy": 0.5,
                    "sentiment_threshold_sell": -0.2,
                    "viral_detection": True,
                    "influencer_tracking": True,
                    "max_position_pct": 2.0,
                    "hard_stop_loss_pct": 15.0,
                },
                warnings=[
                    "82.8% of high-return meme coins show artificial growth patterns (wash trading)",
                    "Spreads are wide (1-5%+), eating into profits significantly",
                    "Liquidity can vanish instantly during sell-offs",
                    "Never risk more than 2% of portfolio on a single meme coin",
                ],
            )
        )

        # 2. Manipulation Detection - Defensive strategy
        recommended.append(
            StrategyRecommendation(
                strategy=StrategyType.MANIPULATION_DETECTION,
                confidence=0.80,
                risk_level=RiskLevel.LOW,
                expected_sharpe=0.0,  # Not a profit strategy
                min_capital_usd=0,
                description="Detects wash trading, pump-and-dump schemes, and artificial volume. "
                "82.8% of high-return meme coins exhibit manipulation. "
                "This is a DEFENSIVE tool, not a profit generator.",
                parameters={
                    "wash_trade_detection": True,
                    "volume_anomaly_threshold": 3.0,
                    "price_velocity_alert": 10.0,
                    "order_book_imbalance_alert": 5.0,
                    "alert_mode": True,
                    "auto_exit_on_detection": True,
                },
                warnings=[
                    "This strategy is designed to PROTECT capital, not generate profit",
                    "When manipulation is detected, the safest action is to exit",
                ],
            )
        )

        # Strategies to STRONGLY AVOID
        avoid.append(
            {
                "strategy": StrategyType.MARKET_MAKING.value,
                "reason": "CRITICAL: Wide spreads (1-5%+) and low liquidity make market making "
                "unprofitable. Slippage and commission costs will exceed any spread income. "
                "Inventory risk is extreme due to potential 50%+ drawdowns.",
            }
        )
        avoid.append(
            {
                "strategy": StrategyType.GRID_TRADING.value,
                "reason": "Grid strategies fail in meme coins because price can move 30-50% in hours, "
                "blowing through all grid levels. Recovery is unlikely.",
            }
        )
        avoid.append(
            {
                "strategy": StrategyType.STATISTICAL_ARBITRAGE.value,
                "reason": "No stable cointegration relationships exist for meme coins. "
                "Price is driven by social hype, not fundamentals or correlations.",
            }
        )
        avoid.append(
            {
                "strategy": StrategyType.AMD_WYCKOFF.value,
                "reason": "Smart Money models assume institutional accumulation/distribution. "
                "Meme coins lack institutional participation; price is retail-driven.",
            }
        )

        return recommended, avoid

    def _strategies_for_unknown(
        self, p: AssetProfile
    ) -> Tuple[List[StrategyRecommendation], List[Dict]]:
        """Conservative recommendations for unclassified assets"""
        recommended = []
        avoid = []

        recommended.append(
            StrategyRecommendation(
                strategy=StrategyType.MEAN_REVERSION,
                confidence=0.60,
                risk_level=RiskLevel.MEDIUM,
                expected_sharpe=1.0,
                min_capital_usd=2000,
                description="Conservative mean reversion with tight risk controls. "
                "Used when asset classification is uncertain.",
                parameters={
                    "bollinger_period": 20,
                    "bollinger_std": 2.5,
                    "max_holding_hours": 24,
                    "stop_loss_pct": 3.0,
                },
                warnings=["Asset not classified - using conservative defaults"],
            )
        )

        return recommended, avoid

    # ─── Helper Methods ───────────────────────────────────────

    def _find_optimal_pairs(self, symbol: str) -> List[str]:
        """Find best StatArb pairs for a given symbol"""
        pairs = []
        for sym_a, sym_b, corr in COINTEGRATED_PAIRS:
            if sym_a == symbol:
                formatted = f"{self._format(sym_a)}/{self._format(sym_b)}"
                pairs.append(formatted)
            elif sym_b == symbol:
                formatted = f"{self._format(sym_b)}/{self._format(sym_a)}"
                pairs.append(formatted)
        return pairs

    def _format(self, symbol: str) -> str:
        """Format symbol for display"""
        s = symbol.upper()
        if s.endswith("USDT"):
            return s[:-4]
        return s

    def _calculate_liquidity_score(self, volume_usd: float, spread_pct: float) -> float:
        """Calculate liquidity score 0-100"""
        vol_score = min(volume_usd / 1_000_000_000, 1.0) * 60  # Up to 60 from volume
        spread_score = max(0, (0.5 - spread_pct) / 0.5) * 40  # Up to 40 from spread
        return round(min(vol_score + spread_score, 100), 1)

    def _calculate_manipulation_risk(
        self, tier: AssetTier, volume: float, volatility: float
    ) -> float:
        """Estimate manipulation risk 0-1"""
        base = {
            AssetTier.MAJOR: 0.05,
            AssetTier.LIQUID_ALTCOIN: 0.2,
            AssetTier.LOW_CAP_MEME: 0.7,
            AssetTier.UNKNOWN: 0.5,
        }.get(tier, 0.5)

        # Low volume increases risk
        if volume < 1_000_000:
            base += 0.2
        # High volatility increases risk
        if volatility > 10:
            base += 0.1

        return min(base, 1.0)

    def _calculate_institutional_flow(self, tier: AssetTier, volume: float) -> float:
        """Estimate institutional flow presence 0-1"""
        base = {
            AssetTier.MAJOR: 0.8,
            AssetTier.LIQUID_ALTCOIN: 0.4,
            AssetTier.LOW_CAP_MEME: 0.05,
            AssetTier.UNKNOWN: 0.2,
        }.get(tier, 0.2)

        if volume > 500_000_000:
            base = min(base + 0.15, 1.0)

        return base

    def _calculate_social_sensitivity(
        self, tier: AssetTier, volatility: float
    ) -> float:
        """Estimate social media sensitivity 0-1"""
        base = {
            AssetTier.MAJOR: 0.2,
            AssetTier.LIQUID_ALTCOIN: 0.55,
            AssetTier.LOW_CAP_MEME: 0.95,
            AssetTier.UNKNOWN: 0.5,
        }.get(tier, 0.5)

        if volatility > 8:
            base = min(base + 0.1, 1.0)

        return base

    def _estimate_btc_correlation(self, symbol: str) -> float:
        """Estimate correlation to BTC"""
        correlations = {
            "btcusdt": 1.0,
            "ethusdt": 0.85,
            "solusdt": 0.78,
            "bnbusdt": 0.75,
            "xrpusdt": 0.65,
            "adausdt": 0.70,
            "dotusdt": 0.72,
            "linkusdt": 0.68,
            "ltcusdt": 0.72,
            "avaxusdt": 0.70,
            "maticusdt": 0.65,
            "dogeusdt": 0.50,
        }
        return correlations.get(symbol, 0.5)

    def _estimate_market_cap_rank(self, symbol: str) -> int:
        """Rough market cap rank estimation"""
        ranks = {
            "btcusdt": 1,
            "ethusdt": 2,
            "bnbusdt": 4,
            "solusdt": 5,
            "xrpusdt": 6,
            "adausdt": 8,
            "dotusdt": 12,
            "linkusdt": 14,
            "ltcusdt": 18,
            "avaxusdt": 15,
            "maticusdt": 20,
            "dogeusdt": 9,
            "shibusdt": 13,
        }
        return ranks.get(symbol, 100)

    def _assess_overall_risk(self, p: AssetProfile) -> str:
        """Assess overall trading risk for asset"""
        if p.tier == AssetTier.MAJOR and p.liquidity_score > 70:
            return "low"
        if p.tier == AssetTier.LIQUID_ALTCOIN and p.liquidity_score > 40:
            return "medium"
        if p.tier == AssetTier.LOW_CAP_MEME:
            return "high"
        return "medium"

    def _max_position_size(self, p: AssetProfile) -> float:
        """Maximum recommended position size as percentage of portfolio"""
        limits = {
            AssetTier.MAJOR: 25.0,
            AssetTier.LIQUID_ALTCOIN: 10.0,
            AssetTier.LOW_CAP_MEME: 2.0,
            AssetTier.UNKNOWN: 5.0,
        }
        return limits.get(p.tier, 5.0)


# ─── Singleton ────────────────────────────────────────────────

strategy_selector = StrategySelector()
