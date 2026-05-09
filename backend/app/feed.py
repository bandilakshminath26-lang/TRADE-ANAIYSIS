import random
import time
from collections import deque


class TickFeed:
    """Simple random-walk reference feed for local development."""

    def __init__(self, start_price: float = 100.0, maxlen: int = 600):
        self._price = start_price
        self._ticks = deque(maxlen=maxlen)
        self._ticks.append({"ts": time.time(), "reference_price": self._price})

    def next_tick(self) -> dict:
        drift = 0.00005
        shock = random.gauss(0, 0.0008)
        self._price *= 1 + drift + shock
        tick = {"ts": time.time(), "reference_price": float(self._price)}
        self._ticks.append(tick)
        return tick

    def history(self, n: int) -> list[dict]:
        if n <= 0:
            return []
        return list(self._ticks)[-n:]

