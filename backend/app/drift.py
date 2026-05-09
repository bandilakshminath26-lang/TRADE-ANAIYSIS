from __future__ import annotations

import math
from collections import deque


class DriftEstimator:
    """Track feed mismatch and convert it into confidence penalty."""

    def __init__(self, alpha: float = 0.2, maxlen: int = 200):
        self.alpha = alpha
        self.ewma_spread = 0.0
        self.spreads = deque(maxlen=maxlen)

    def observe(self, reference_price: float, broker_price: float) -> dict:
        spread = broker_price - reference_price
        spread_bps = (spread / reference_price) * 10_000

        self.ewma_spread = self.alpha * spread + (1 - self.alpha) * self.ewma_spread
        self.spreads.append(spread)

        std = self._std()
        z = abs(spread - self.ewma_spread) / (std + 1e-9)
        penalty = max(0.0, min(0.6, 0.08 * z + 0.1 * abs(spread_bps) / 10.0))

        return {
            "spread": float(spread),
            "spread_bps": float(spread_bps),
            "ewma_spread": float(self.ewma_spread),
            "spread_std": float(std),
            "drift_z": float(z),
            "confidence_penalty": float(penalty),
        }

    def snapshot(self) -> dict:
        std = self._std()
        return {
            "spread": 0.0,
            "spread_bps": 0.0,
            "ewma_spread": float(self.ewma_spread),
            "spread_std": float(std),
            "drift_z": 0.0,
            "confidence_penalty": 0.0,
        }

    def _std(self) -> float:
        if len(self.spreads) < 2:
            return 0.0
        mean = sum(self.spreads) / len(self.spreads)
        var = sum((x - mean) ** 2 for x in self.spreads) / (len(self.spreads) - 1)
        return math.sqrt(var)

