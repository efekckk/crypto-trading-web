"""
Market Microstructure Analysis Module
Advanced order flow imbalance, micro-price calculation and market making algorithms
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from dataclasses import dataclass
from collections import deque
import asyncio

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class OrderBookSnapshot:
    """Order book snapshot with timestamp"""

    timestamp: datetime
    symbol: str
    bids: List[Tuple[float, float]]  # [(price, size), ...]
    asks: List[Tuple[float, float]]  # [(price, size), ...]
    mid_price: float
    spread: float
    total_bid_volume: float
    total_ask_volume: float


@dataclass
class OrderFlowMetrics:
    """Order flow imbalance and related metrics"""

    ofi: float  # Order Flow Imbalance
    static_obi: float  # Static Order Book Imbalance
    micro_price: float  # Volume-weighted mid price
    vamp: float  # Volume Adjusted Mid Price
    liquidity_ratio: float
    price_impact: float
    effective_spread: float


@dataclass
class InventoryState:
    """Market maker inventory state"""

    position: float
    cash: float
    reservation_price: float
    optimal_bid: float
    optimal_ask: float
    inventory_risk: float


class MarketMicrostructureAnalyzer:
    """
    Advanced market microstructure analyzer for quantitative trading
    Implements OFI, micro-price, VAMP and Avellaneda-Stoikov market making
    """

    def __init__(self, max_depth: int = 10, lookback_window: int = 100):
        self.max_depth = max_depth  # Order book depth to analyze
        self.lookback_window = lookback_window  # Historical window for calculations

        # Historical data storage
        self.orderbook_history: deque = deque(maxlen=lookback_window)
        self.ofi_history: deque = deque(maxlen=lookback_window)
        self.price_history: deque = deque(maxlen=lookback_window)

        # Model parameters
        self.gamma = 0.1  # Risk aversion parameter
        self.sigma = 0.02  # Volatility estimate
        self.k = 1.5  # Temporary market impact parameter
        self.A = 0.05  # Permanent market impact parameter

        logger.info("🔬 Market Microstructure Analyzer initialized")

    def calculate_order_flow_imbalance(
        self, prev_snapshot: OrderBookSnapshot, curr_snapshot: OrderBookSnapshot
    ) -> float:
        """
        Calculate Order Flow Imbalance (OFI)
        OFI = ΔBid_volume - ΔAsk_volume

        Positive OFI indicates net buying pressure
        Negative OFI indicates net selling pressure
        """
        try:
            # Calculate volume changes at best bid/ask
            prev_best_bid = prev_snapshot.bids[0] if prev_snapshot.bids else (0, 0)
            curr_best_bid = curr_snapshot.bids[0] if curr_snapshot.bids else (0, 0)

            prev_best_ask = prev_snapshot.asks[0] if prev_snapshot.asks else (0, 0)
            curr_best_ask = curr_snapshot.asks[0] if curr_snapshot.asks else (0, 0)

            # Bid side changes
            delta_bid_volume = 0
            if prev_best_bid[0] == curr_best_bid[0]:  # Same price level
                delta_bid_volume = curr_best_bid[1] - prev_best_bid[1]
            elif curr_best_bid[0] > prev_best_bid[0]:  # Price improvement
                delta_bid_volume = curr_best_bid[1]
            else:  # Price deterioration
                delta_bid_volume = -prev_best_bid[1]

            # Ask side changes
            delta_ask_volume = 0
            if prev_best_ask[0] == curr_best_ask[0]:  # Same price level
                delta_ask_volume = curr_best_ask[1] - prev_best_ask[1]
            elif curr_best_ask[0] < prev_best_ask[0]:  # Price improvement
                delta_ask_volume = curr_best_ask[1]
            else:  # Price deterioration
                delta_ask_volume = -prev_best_ask[1]

            ofi = delta_bid_volume - delta_ask_volume

            return ofi

        except Exception as e:
            logger.error(f"Error calculating OFI: {str(e)}")
            return 0.0

    def calculate_static_obi(self, snapshot: OrderBookSnapshot) -> float:
        """
        Calculate Static Order Book Imbalance
        OBI = (bid_volume - ask_volume) / (bid_volume + ask_volume)
        """
        try:
            bid_volume = snapshot.total_bid_volume
            ask_volume = snapshot.total_ask_volume

            if bid_volume + ask_volume == 0:
                return 0.0

            obi = (bid_volume - ask_volume) / (bid_volume + ask_volume)
            return obi

        except Exception as e:
            logger.error(f"Error calculating OBI: {str(e)}")
            return 0.0

    def calculate_micro_price(self, snapshot: OrderBookSnapshot) -> float:
        """
        Calculate Micro Price - Volume weighted mid price
        μ = (ask_vol × bid_price + bid_vol × ask_price) / (bid_vol + ask_vol)
        """
        try:
            if not snapshot.bids or not snapshot.asks:
                return snapshot.mid_price

            best_bid_price, best_bid_vol = snapshot.bids[0]
            best_ask_price, best_ask_vol = snapshot.asks[0]

            if best_bid_vol + best_ask_vol == 0:
                return snapshot.mid_price

            micro_price = (
                best_ask_vol * best_bid_price + best_bid_vol * best_ask_price
            ) / (best_bid_vol + best_ask_vol)

            return micro_price

        except Exception as e:
            logger.error(f"Error calculating micro price: {str(e)}")
            return snapshot.mid_price

    def calculate_vamp(self, snapshot: OrderBookSnapshot) -> float:
        """
        Calculate Volume Adjusted Mid Price (VAMP)
        More sophisticated fair value calculation considering order book depth
        """
        try:
            if not snapshot.bids or not snapshot.asks:
                return snapshot.mid_price

            # Weighted average of multiple levels
            weighted_bid_sum = 0
            weighted_ask_sum = 0
            total_bid_weight = 0
            total_ask_weight = 0

            # Consider up to max_depth levels
            max_levels = min(self.max_depth, len(snapshot.bids), len(snapshot.asks))

            for i in range(max_levels):
                bid_price, bid_vol = snapshot.bids[i]
                ask_price, ask_vol = snapshot.asks[i]

                # Distance-weighted volumes (closer prices get higher weight)
                bid_weight = bid_vol / (i + 1)
                ask_weight = ask_vol / (i + 1)

                weighted_bid_sum += bid_price * bid_weight
                weighted_ask_sum += ask_price * ask_weight
                total_bid_weight += bid_weight
                total_ask_weight += ask_weight

            if total_bid_weight + total_ask_weight == 0:
                return snapshot.mid_price

            vamp = (
                weighted_bid_sum * total_ask_weight
                + weighted_ask_sum * total_bid_weight
            ) / (
                total_bid_weight * total_ask_weight
                + total_bid_weight * total_ask_weight
            )

            return vamp if not np.isnan(vamp) else snapshot.mid_price

        except Exception as e:
            logger.error(f"Error calculating VAMP: {str(e)}")
            return snapshot.mid_price

    def calculate_price_impact(
        self, volume: float, snapshot: OrderBookSnapshot
    ) -> float:
        """
        Estimate price impact for a given trade volume
        Using square-root impact model: Impact = k * sqrt(volume / avg_volume)
        """
        try:
            if len(self.price_history) < 10:
                return 0.0

            # Calculate average volume from recent history
            recent_volumes = [
                snap.total_bid_volume + snap.total_ask_volume
                for snap in list(self.orderbook_history)[-10:]
            ]
            avg_volume = np.mean(recent_volumes) if recent_volumes else 1000

            # Square-root impact model
            normalized_volume = abs(volume) / avg_volume if avg_volume > 0 else 0
            impact = self.k * np.sqrt(normalized_volume) * snapshot.spread

            return impact

        except Exception as e:
            logger.error(f"Error calculating price impact: {str(e)}")
            return 0.0

    def calculate_liquidity_ratio(self, snapshot: OrderBookSnapshot) -> float:
        """
        Calculate liquidity ratio - spread relative to mid price
        Higher ratio indicates lower liquidity
        """
        try:
            if snapshot.mid_price == 0:
                return float("inf")

            liquidity_ratio = snapshot.spread / snapshot.mid_price
            return liquidity_ratio

        except Exception as e:
            logger.error(f"Error calculating liquidity ratio: {str(e)}")
            return float("inf")

    def analyze_order_flow(self, snapshot: OrderBookSnapshot) -> OrderFlowMetrics:
        """
        Comprehensive order flow analysis
        """
        try:
            # Add current snapshot to history
            self.orderbook_history.append(snapshot)
            self.price_history.append(snapshot.mid_price)

            # Calculate OFI (need previous snapshot)
            ofi = 0.0
            if len(self.orderbook_history) >= 2:
                prev_snapshot = self.orderbook_history[-2]
                ofi = self.calculate_order_flow_imbalance(prev_snapshot, snapshot)
                self.ofi_history.append(ofi)

            # Calculate other metrics
            static_obi = self.calculate_static_obi(snapshot)
            micro_price = self.calculate_micro_price(snapshot)
            vamp = self.calculate_vamp(snapshot)
            liquidity_ratio = self.calculate_liquidity_ratio(snapshot)

            # Estimate price impact for standard trade size (1% of book volume)
            standard_volume = (
                snapshot.total_bid_volume + snapshot.total_ask_volume
            ) * 0.01
            price_impact = self.calculate_price_impact(standard_volume, snapshot)

            # Calculate effective spread (includes price impact)
            effective_spread = snapshot.spread + 2 * price_impact

            metrics = OrderFlowMetrics(
                ofi=ofi,
                static_obi=static_obi,
                micro_price=micro_price,
                vamp=vamp,
                liquidity_ratio=liquidity_ratio,
                price_impact=price_impact,
                effective_spread=effective_spread,
            )

            return metrics

        except Exception as e:
            logger.error(f"Error in order flow analysis: {str(e)}")
            return OrderFlowMetrics(
                ofi=0.0,
                static_obi=0.0,
                micro_price=snapshot.mid_price,
                vamp=snapshot.mid_price,
                liquidity_ratio=0.0,
                price_impact=0.0,
                effective_spread=snapshot.spread,
            )


class AvellanedaStoimarketMaker:
    """
    Market Making using Avellaneda-Stoikov model
    Implements optimal bid/ask placement with inventory risk management
    """

    def __init__(
        self,
        gamma: float = 0.1,  # Risk aversion
        k: float = 1.5,  # Temporary impact
        sigma: float = 0.02,  # Volatility
        T: float = 1.0,  # Time horizon (hours)
        tick_size: float = 0.01,
    ):
        self.gamma = gamma
        self.k = k
        self.sigma = sigma
        self.T = T
        self.tick_size = tick_size

        # Inventory tracking
        self.q = 0.0  # Current inventory
        self.cash = 0.0
        self.max_inventory = 10.0  # Maximum allowed inventory

        logger.info("🏭 Avellaneda-Stoikov Market Maker initialized")

    def calculate_reservation_price(
        self,
        s: float,  # Mid price
        q: float,  # Inventory
        t: float,  # Time remaining
    ) -> float:
        """
        Calculate reservation price
        r = s - q * γ * σ² * (T - t)
        """
        if t >= self.T:
            return s

        reservation_price = s - q * self.gamma * (self.sigma**2) * (self.T - t)
        return reservation_price

    def calculate_optimal_spread(
        self, gamma: float, sigma: float, k: float, t: float
    ) -> float:
        """
        Calculate optimal bid-ask spread
        δ = γσ²(T-t) + 2/γ * ln(1 + γ/k)
        """
        if t >= self.T:
            return 2 / self.gamma * np.log(1 + self.gamma / k)

        time_component = self.gamma * (sigma**2) * (self.T - t)
        impact_component = 2 / self.gamma * np.log(1 + self.gamma / k)

        optimal_spread = time_component + impact_component
        return max(optimal_spread, self.tick_size)

    def calculate_optimal_quotes(
        self, mid_price: float, current_time: float = 0.0
    ) -> Tuple[float, float]:
        """
        Calculate optimal bid and ask prices
        """
        try:
            time_remaining = max(self.T - current_time, 0.01)

            # Calculate reservation price
            reservation_price = self.calculate_reservation_price(
                mid_price, self.q, time_remaining
            )

            # Calculate optimal spread
            optimal_spread = self.calculate_optimal_spread(
                self.gamma, self.sigma, self.k, time_remaining
            )

            # Optimal quotes
            delta_bid = optimal_spread / 2
            delta_ask = optimal_spread / 2

            # Adjust for inventory skew
            if self.q > 0:  # Long inventory - want to sell
                delta_ask *= 0.8  # More aggressive selling
                delta_bid *= 1.2  # Less aggressive buying
            elif self.q < 0:  # Short inventory - want to buy
                delta_bid *= 0.8  # More aggressive buying
                delta_ask *= 1.2  # Less aggressive selling

            optimal_bid = reservation_price - delta_bid
            optimal_ask = reservation_price + delta_ask

            # Round to tick size
            optimal_bid = round(optimal_bid / self.tick_size) * self.tick_size
            optimal_ask = round(optimal_ask / self.tick_size) * self.tick_size

            return optimal_bid, optimal_ask

        except Exception as e:
            logger.error(f"Error calculating optimal quotes: {str(e)}")
            return mid_price * 0.999, mid_price * 1.001

    def update_inventory(self, trade_size: float, trade_price: float):
        """
        Update inventory after a trade
        Positive trade_size = bought (long inventory increase)
        Negative trade_size = sold (long inventory decrease)
        """
        self.q += trade_size
        self.cash -= trade_size * trade_price

        # Log inventory warning if approaching limits
        if abs(self.q) > self.max_inventory * 0.8:
            logger.warning(f"⚠️ High inventory exposure: {self.q:.4f}")

    def calculate_inventory_risk(self) -> float:
        """
        Calculate inventory risk metric
        Risk increases exponentially with inventory size
        """
        normalized_inventory = abs(self.q) / self.max_inventory
        risk = np.exp(normalized_inventory) - 1
        return risk

    def get_inventory_state(self, mid_price: float) -> InventoryState:
        """
        Get current inventory state and optimal quotes
        """
        try:
            reservation_price = self.calculate_reservation_price(mid_price, self.q, 0.5)
            optimal_bid, optimal_ask = self.calculate_optimal_quotes(mid_price)
            inventory_risk = self.calculate_inventory_risk()

            return InventoryState(
                position=self.q,
                cash=self.cash,
                reservation_price=reservation_price,
                optimal_bid=optimal_bid,
                optimal_ask=optimal_ask,
                inventory_risk=inventory_risk,
            )

        except Exception as e:
            logger.error(f"Error getting inventory state: {str(e)}")
            return InventoryState(
                position=self.q,
                cash=self.cash,
                reservation_price=mid_price,
                optimal_bid=mid_price * 0.999,
                optimal_ask=mid_price * 1.001,
                inventory_risk=0.0,
            )


def create_orderbook_snapshot(orderbook_data: Dict[str, Any]) -> OrderBookSnapshot:
    """
    Create OrderBookSnapshot from exchange data
    """
    try:
        bids = [
            (float(price), float(size)) for price, size in orderbook_data["bids"][:10]
        ]
        asks = [
            (float(price), float(size)) for price, size in orderbook_data["asks"][:10]
        ]

        if not bids or not asks:
            raise ValueError("Empty order book")

        best_bid = bids[0][0]
        best_ask = asks[0][0]
        mid_price = (best_bid + best_ask) / 2
        spread = best_ask - best_bid

        total_bid_volume = sum(size for _, size in bids)
        total_ask_volume = sum(size for _, size in asks)

        return OrderBookSnapshot(
            timestamp=datetime.now(),
            symbol=orderbook_data.get("symbol", "Unknown"),
            bids=bids,
            asks=asks,
            mid_price=mid_price,
            spread=spread,
            total_bid_volume=total_bid_volume,
            total_ask_volume=total_ask_volume,
        )

    except Exception as e:
        logger.error(f"Error creating orderbook snapshot: {str(e)}")
        raise
