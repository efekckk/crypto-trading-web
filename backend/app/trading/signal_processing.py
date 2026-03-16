"""
Advanced Signal Processing Module
Wavelet transforms, noise reduction, and signal enhancement for trading
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime
from dataclasses import dataclass
import asyncio

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class WaveletDecomposition:
    """Wavelet decomposition result"""

    approximation: np.ndarray  # Low-frequency component (trend)
    details: List[np.ndarray]  # High-frequency components (noise)
    reconstruction: np.ndarray  # Denoised signal
    noise_variance: float
    signal_to_noise_ratio: float


@dataclass
class FourierAnalysis:
    """Fourier analysis result"""

    frequencies: np.ndarray
    amplitudes: np.ndarray
    phases: np.ndarray
    dominant_frequency: float
    spectral_density: np.ndarray


@dataclass
class SignalMetrics:
    """Signal quality metrics"""

    signal_strength: float
    noise_level: float
    snr_db: float  # Signal-to-noise ratio in dB
    trend_strength: float
    volatility_regime: str  # 'low', 'medium', 'high'
    regime_change_probability: float


class AdvancedSignalProcessor:
    """
    Advanced signal processing for financial time series
    Implements wavelet denoising, spectral analysis, and regime detection
    """

    def __init__(self):
        self.wavelet_name = "db8"  # Daubechies 8
        self.decomposition_levels = 6
        self.threshold_mode = "soft"

        logger.info("🔬 Advanced Signal Processor initialized")

    def wavelet_denoise(
        self,
        signal: np.ndarray,
        wavelet: str = "db8",
        levels: int = 6,
        threshold_method: str = "bayes",
    ) -> WaveletDecomposition:
        """
        Denoise signal using wavelet decomposition
        """
        try:
            # Simple wavelet decomposition implementation
            # In production, use PyWavelets (pywt) library

            # For demonstration, we'll use a simplified moving average based approach
            n = len(signal)

            # Create approximation (low-pass filtered signal)
            window_size = min(16, n // 4)
            if window_size < 3:
                window_size = 3

            # Simple moving average for approximation
            approximation = np.convolve(
                signal, np.ones(window_size) / window_size, mode="same"
            )

            # Calculate detail coefficients (differences)
            detail1 = signal - approximation

            # Multi-level decomposition simulation
            details = [detail1]
            current_signal = approximation

            for level in range(levels - 1):
                if len(current_signal) < 4:
                    break

                # Further decomposition
                window = max(2, len(current_signal) // 4)
                next_approx = np.convolve(
                    current_signal, np.ones(window) / window, mode="same"
                )
                detail = current_signal - next_approx
                details.append(detail)
                current_signal = next_approx

            # Thresholding for denoising
            denoised_details = []
            total_noise_var = 0

            for i, detail in enumerate(details):
                # Calculate threshold
                sigma = np.median(np.abs(detail)) / 0.6745  # Robust noise estimation

                if threshold_method == "bayes":
                    # Bayesian threshold
                    threshold = sigma * np.sqrt(2 * np.log(len(detail)))
                elif threshold_method == "sure":
                    # SURE threshold (simplified)
                    threshold = sigma * np.sqrt(2 * np.log(len(detail)))
                else:
                    # VisuShrink
                    threshold = sigma * np.sqrt(2 * np.log(len(detail)))

                # Soft thresholding
                denoised_detail = self._soft_threshold(detail, threshold)
                denoised_details.append(denoised_detail)

                # Accumulate noise variance
                noise_var = np.var(detail - denoised_detail)
                total_noise_var += noise_var

            # Reconstruct signal
            reconstruction = current_signal  # Start with final approximation
            for detail in reversed(denoised_details):
                reconstruction = reconstruction + detail

            # Calculate metrics
            signal_power = np.var(reconstruction)
            noise_power = total_noise_var / len(details) if details else 0.001
            snr = signal_power / noise_power if noise_power > 0 else float("inf")

            return WaveletDecomposition(
                approximation=current_signal,
                details=denoised_details,
                reconstruction=reconstruction,
                noise_variance=total_noise_var,
                signal_to_noise_ratio=snr,
            )

        except Exception as e:
            logger.error(f"Error in wavelet denoising: {str(e)}")
            return WaveletDecomposition(
                approximation=signal,
                details=[],
                reconstruction=signal,
                noise_variance=0.0,
                signal_to_noise_ratio=1.0,
            )

    def _soft_threshold(self, x: np.ndarray, threshold: float) -> np.ndarray:
        """
        Soft thresholding function
        """
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)

    def _hard_threshold(self, x: np.ndarray, threshold: float) -> np.ndarray:
        """
        Hard thresholding function
        """
        return x * (np.abs(x) > threshold)

    def fourier_analysis(
        self, signal: np.ndarray, sampling_rate: float = 1.0
    ) -> FourierAnalysis:
        """
        Perform Fourier analysis on signal
        """
        try:
            n = len(signal)

            # FFT
            fft_vals = np.fft.fft(signal)
            frequencies = np.fft.fftfreq(n, 1 / sampling_rate)

            # Take only positive frequencies
            pos_mask = frequencies > 0
            frequencies = frequencies[pos_mask]
            fft_vals = fft_vals[pos_mask]

            # Calculate amplitudes and phases
            amplitudes = np.abs(fft_vals)
            phases = np.angle(fft_vals)

            # Power spectral density
            spectral_density = amplitudes**2

            # Find dominant frequency
            dominant_idx = np.argmax(spectral_density)
            dominant_frequency = (
                frequencies[dominant_idx] if len(frequencies) > 0 else 0
            )

            return FourierAnalysis(
                frequencies=frequencies,
                amplitudes=amplitudes,
                phases=phases,
                dominant_frequency=dominant_frequency,
                spectral_density=spectral_density,
            )

        except Exception as e:
            logger.error(f"Error in Fourier analysis: {str(e)}")
            return FourierAnalysis(
                frequencies=np.array([]),
                amplitudes=np.array([]),
                phases=np.array([]),
                dominant_frequency=0.0,
                spectral_density=np.array([]),
            )

    def detect_regime_change(
        self, signal: np.ndarray, window_size: int = 50, threshold: float = 2.0
    ) -> Tuple[bool, float]:
        """
        Detect regime changes in signal using variance change detection
        """
        try:
            if len(signal) < window_size * 2:
                return False, 0.0

            n = len(signal)
            change_scores = []

            # Sliding window approach
            for i in range(window_size, n - window_size):
                # Before and after windows
                before = signal[i - window_size : i]
                after = signal[i : i + window_size]

                # Variance ratio test
                var_before = np.var(before)
                var_after = np.var(after)

                if var_before > 0 and var_after > 0:
                    variance_ratio = max(var_after, var_before) / min(
                        var_after, var_before
                    )
                    change_scores.append(variance_ratio)
                else:
                    change_scores.append(1.0)

            if not change_scores:
                return False, 0.0

            # Detect significant changes
            max_score = max(change_scores)
            regime_change = max_score > threshold
            change_probability = min(max_score / threshold, 1.0)

            return regime_change, change_probability

        except Exception as e:
            logger.error(f"Error in regime change detection: {str(e)}")
            return False, 0.0

    def calculate_signal_metrics(self, signal: np.ndarray) -> SignalMetrics:
        """
        Calculate comprehensive signal quality metrics
        """
        try:
            # Denoise signal first
            wavelet_result = self.wavelet_denoise(signal)

            # Signal strength (variance of clean signal)
            signal_strength = np.var(wavelet_result.reconstruction)

            # Noise level
            noise_level = wavelet_result.noise_variance

            # SNR in dB
            if noise_level > 0:
                snr_db = 10 * np.log10(signal_strength / noise_level)
            else:
                snr_db = float("inf")

            # Trend strength using linear regression
            x = np.arange(len(signal))
            trend_coeff = np.polyfit(x, signal, 1)[0]
            trend_strength = (
                abs(trend_coeff) / np.std(signal) if np.std(signal) > 0 else 0
            )

            # Volatility regime classification
            recent_vol = np.std(signal[-min(20, len(signal)) :])
            historical_vol = np.std(signal)

            vol_ratio = recent_vol / historical_vol if historical_vol > 0 else 1

            if vol_ratio < 0.7:
                volatility_regime = "low"
            elif vol_ratio > 1.3:
                volatility_regime = "high"
            else:
                volatility_regime = "medium"

            # Regime change probability
            regime_change, change_prob = self.detect_regime_change(signal)

            return SignalMetrics(
                signal_strength=signal_strength,
                noise_level=noise_level,
                snr_db=snr_db,
                trend_strength=trend_strength,
                volatility_regime=volatility_regime,
                regime_change_probability=change_prob,
            )

        except Exception as e:
            logger.error(f"Error calculating signal metrics: {str(e)}")
            return SignalMetrics(
                signal_strength=0.0,
                noise_level=0.0,
                snr_db=0.0,
                trend_strength=0.0,
                volatility_regime="medium",
                regime_change_probability=0.0,
            )


class AdvancedFilterBank:
    """
    Advanced filter bank for multi-resolution analysis
    """

    def __init__(self):
        self.filters = {
            "trend": self._trend_filter,
            "cycle": self._cycle_filter,
            "noise": self._noise_filter,
        }

    def _trend_filter(self, signal: np.ndarray, cutoff: float = 0.1) -> np.ndarray:
        """
        Low-pass filter for trend extraction
        """
        try:
            # Simple exponential moving average as trend filter
            alpha = cutoff
            filtered = np.zeros_like(signal)
            filtered[0] = signal[0]

            for i in range(1, len(signal)):
                filtered[i] = alpha * signal[i] + (1 - alpha) * filtered[i - 1]

            return filtered

        except Exception as e:
            logger.error(f"Error in trend filter: {str(e)}")
            return signal

    def _cycle_filter(
        self, signal: np.ndarray, low_cutoff: float = 0.1, high_cutoff: float = 0.5
    ) -> np.ndarray:
        """
        Band-pass filter for cycle extraction
        """
        try:
            # Simple band-pass implementation
            # High-pass first
            high_passed = signal - self._trend_filter(signal, high_cutoff)

            # Then low-pass
            band_passed = self._trend_filter(high_passed, low_cutoff)

            return band_passed

        except Exception as e:
            logger.error(f"Error in cycle filter: {str(e)}")
            return signal

    def _noise_filter(self, signal: np.ndarray, cutoff: float = 0.8) -> np.ndarray:
        """
        High-pass filter for noise extraction
        """
        try:
            # High-pass filter (signal - low-pass)
            low_pass = self._trend_filter(signal, cutoff)
            noise = signal - low_pass

            return noise

        except Exception as e:
            logger.error(f"Error in noise filter: {str(e)}")
            return np.zeros_like(signal)

    def decompose(self, signal: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Decompose signal into trend, cycle, and noise components
        """
        try:
            trend = self._trend_filter(signal, 0.05)
            cycle = self._cycle_filter(signal, 0.05, 0.3)
            noise = self._noise_filter(signal, 0.3)

            return {"trend": trend, "cycle": cycle, "noise": noise, "original": signal}

        except Exception as e:
            logger.error(f"Error in signal decomposition: {str(e)}")
            return {
                "trend": signal,
                "cycle": np.zeros_like(signal),
                "noise": np.zeros_like(signal),
                "original": signal,
            }


class AdaptiveNoiseReducer:
    """
    Adaptive noise reduction using statistical methods
    """

    def __init__(self, adaptation_rate: float = 0.01):
        self.adaptation_rate = adaptation_rate
        self.noise_variance = 1.0
        self.signal_variance = 1.0

    def wiener_filter(self, noisy_signal: np.ndarray) -> np.ndarray:
        """
        Wiener filtering for noise reduction
        """
        try:
            # Estimate noise and signal variances
            self._update_variance_estimates(noisy_signal)

            # Wiener filter coefficient
            wiener_coeff = self.signal_variance / (
                self.signal_variance + self.noise_variance
            )

            # Apply filter
            filtered_signal = wiener_coeff * noisy_signal

            return filtered_signal

        except Exception as e:
            logger.error(f"Error in Wiener filtering: {str(e)}")
            return noisy_signal

    def _update_variance_estimates(self, signal: np.ndarray):
        """
        Adaptively update noise and signal variance estimates
        """
        try:
            # Simple adaptive estimation
            current_var = np.var(signal)

            # Update signal variance (slow adaptation)
            self.signal_variance = (
                1 - self.adaptation_rate
            ) * self.signal_variance + self.adaptation_rate * current_var

            # Estimate noise variance from high-frequency components
            if len(signal) > 2:
                high_freq = np.diff(signal, n=2)  # Second difference
                estimated_noise_var = np.var(high_freq)

                # Update noise variance
                self.noise_variance = (
                    1 - self.adaptation_rate * 2
                ) * self.noise_variance + self.adaptation_rate * 2 * estimated_noise_var

        except Exception as e:
            logger.error(f"Error updating variance estimates: {str(e)}")


def process_price_series(
    prices: pd.Series, method: str = "wavelet"
) -> Tuple[pd.Series, SignalMetrics]:
    """
    Process price series with noise reduction and analysis
    """
    try:
        processor = AdvancedSignalProcessor()

        price_values = prices.dropna().values

        if len(price_values) < 10:
            return prices, SignalMetrics(0, 0, 0, 0, "medium", 0)

        if method == "wavelet":
            # Wavelet denoising
            result = processor.wavelet_denoise(price_values)
            cleaned_prices = result.reconstruction

        elif method == "wiener":
            # Wiener filtering
            reducer = AdaptiveNoiseReducer()
            cleaned_prices = reducer.wiener_filter(price_values)

        else:
            # Default: simple smoothing
            filter_bank = AdvancedFilterBank()
            decomposition = filter_bank.decompose(price_values)
            cleaned_prices = decomposition["trend"] + decomposition["cycle"]

        # Create cleaned series
        cleaned_series = pd.Series(
            cleaned_prices,
            index=prices.dropna().index,
            name=f"{prices.name}_cleaned" if prices.name else "cleaned_prices",
        )

        # Calculate metrics
        metrics = processor.calculate_signal_metrics(price_values)

        return cleaned_series, metrics

    except Exception as e:
        logger.error(f"Error processing price series: {str(e)}")
        return prices, SignalMetrics(0, 0, 0, 0, "medium", 0)


def multi_timeframe_analysis(
    prices: pd.Series, timeframes: List[str] = ["1min", "5min", "15min", "1h"]
) -> Dict[str, Any]:
    """
    Multi-timeframe signal analysis
    """
    try:
        results = {}
        processor = AdvancedSignalProcessor()

        for tf in timeframes:
            # Resample to timeframe
            if tf.endswith("min"):
                freq = f"{tf[:-3]}T"
            elif tf.endswith("h"):
                freq = f"{tf[:-1]}H"
            else:
                freq = tf

            try:
                resampled = prices.resample(freq).ohlc()
                if len(resampled) < 10:
                    continue

                close_prices = resampled["close"].dropna()

                # Process signal
                cleaned_prices, metrics = process_price_series(close_prices)

                results[tf] = {
                    "original_prices": close_prices.values,
                    "cleaned_prices": cleaned_prices.values,
                    "metrics": {
                        "signal_strength": metrics.signal_strength,
                        "noise_level": metrics.noise_level,
                        "snr_db": metrics.snr_db,
                        "trend_strength": metrics.trend_strength,
                        "volatility_regime": metrics.volatility_regime,
                        "regime_change_probability": metrics.regime_change_probability,
                    },
                }

            except Exception as e:
                logger.error(f"Error processing {tf}: {str(e)}")
                continue

        return results

    except Exception as e:
        logger.error(f"Error in multi-timeframe analysis: {str(e)}")
        return {}
