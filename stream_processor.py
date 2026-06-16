import time
import random
import numpy as np
from collections import deque
from typing import Dict, Any

class RealTimeDataPipeline:
    """High-performance stream processor simulating and aggregating dual correlated asset data."""
    
    def __init__(self, window_capacity: int = 100, initial_price_a: float = 150.0, initial_price_b: float = 100.0, target_corr: float = 0.60):
        # Bounded deques for both assets
        self.stream_buffer = deque(maxlen=window_capacity)
        self.total_processed_events = 0
        
        # Last price states
        self.last_price_a = initial_price_a
        self.last_price_b = initial_price_b
        
        # Simulation parameters
        self.drift_a = 0.00005
        self.drift_b = 0.00004
        self.vol_a = 0.0015
        self.vol_b = 0.0012
        self.target_corr = target_corr
        
        # Online Exponential Volatility/Correlation estimators (returns based)
        self.mean_ret_a = 0.0
        self.mean_ret_b = 0.0
        self.var_ret_a = 0.000002
        self.var_ret_b = 0.000001
        self.cov_ret_ab = 0.000001
        self.decay_factor = 0.05 # equivalent to ~39 bar rolling window

    def ingest_live_tick(self) -> Dict[str, Any]:
        """Simulates correlated price returns via Bivariate Geometric Brownian Motion."""
        self.total_processed_events += 1
        
        # Generate correlated normal returns
        z1 = np.random.normal(0, 1)
        z2 = np.random.normal(0, 1)
        # Apply Cholesky decomposition to couple random variables with target correlation
        z_a = z1
        z_b = self.target_corr * z1 + np.sqrt(1 - self.target_corr**2) * z2
        
        # Calculate asset prices
        ret_a = self.drift_a + self.vol_a * z_a
        ret_b = self.drift_b + self.vol_b * z_b
        
        price_a = self.last_price_a * np.exp(ret_a)
        price_b = self.last_price_b * np.exp(ret_b)
        
        self.last_price_a = price_a
        self.last_price_b = price_b
        
        # Ingestion volume metrics
        vol_a = int(np.random.negative_binomial(25, 0.06))
        vol_a = vol_a if vol_a > 0 else random.randint(10, 50)
        
        return {
            "timestamp": time.time(),
            "event_id": self.total_processed_events,
            "price_a": float(price_a),
            "price_b": float(price_b),
            "ret_a": float(ret_a),
            "ret_b": float(ret_b),
            "volume": int(vol_a)
        }

    def process_stream_frame(self, new_tick: Dict[str, Any]) -> Dict[str, Any]:
        """Appends tick to buffer queue and computes online exponentially weighted correlation."""
        self.stream_buffer.append(new_tick)
        
        # Online estimator updates (if we have more than 1 event)
        if self.total_processed_events > 1:
            x = new_tick["ret_a"]
            y = new_tick["ret_b"]
            
            # Welford-like Exponentially Weighted Online Covariance updating
            old_mean_a = self.mean_ret_a
            old_mean_b = self.mean_ret_b
            
            self.mean_ret_a = (1 - self.decay_factor) * old_mean_a + self.decay_factor * x
            self.mean_ret_b = (1 - self.decay_factor) * old_mean_b + self.decay_factor * y
            
            self.var_ret_a = (1 - self.decay_factor) * self.var_ret_a + self.decay_factor * (x - self.mean_ret_a) * (x - old_mean_a)
            self.var_ret_b = (1 - self.decay_factor) * self.var_ret_b + self.decay_factor * (y - self.mean_ret_b) * (y - old_mean_b)
            self.cov_ret_ab = (1 - self.decay_factor) * self.cov_ret_ab + self.decay_factor * (x - self.mean_ret_a) * (y - old_mean_b)
            
            std_a = np.sqrt(self.var_ret_a)
            std_b = np.sqrt(self.var_ret_b)
            
            if std_a > 0 and std_b > 0:
                current_corr = self.cov_ret_ab / (std_a * std_b)
                # Clip mathematical floating anomalies
                current_corr = float(np.clip(current_corr, -1.0, 1.0))
            else:
                current_corr = 0.0
        else:
            current_corr = self.target_corr
            
        # Sliding Window metrics for Asset A (VWAP and average price)
        prices_a = [tick["price_a"] for tick in self.stream_buffer]
        volumes = [tick["volume"] for tick in self.stream_buffer]
        
        vol_sum = sum(volumes)
        rolling_mean_a = sum(prices_a) / len(prices_a)
        
        total_val_a = sum(p * v for p, v in zip(prices_a, volumes))
        vwap_a = total_val_a / vol_sum if vol_sum > 0 else 0.0

        return {
            "rolling_avg_price_a": rolling_mean_a,
            "volume_sum": vol_sum,
            "vwap_a": vwap_a,
            "online_correlation": current_corr,
            "buffer_depth": len(self.stream_buffer)
        }
