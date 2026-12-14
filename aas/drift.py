"""Drift detectors operating on a scalar loss stream (squared residuals)."""
from __future__ import annotations

from river.drift import ADWIN as _ADWIN


class PageHinkley:
    """Page-Hinkley test for an increase in the mean of the monitored statistic."""

    def __init__(self, delta: float = 0.005, threshold: float = 50.0, min_instances: int = 30):
        self.delta, self.threshold, self.min_instances = delta, threshold, min_instances
        self.reset()

    def reset(self) -> None:
        self.n, self.mean, self.cum, self.min_cum = 0, 0.0, 0.0, 0.0

    def update(self, x: float) -> bool:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.cum += x - self.mean - self.delta
        self.min_cum = min(self.min_cum, self.cum)
        if self.n >= self.min_instances and self.cum - self.min_cum > self.threshold:
            self.reset()
            return True
        return False


class ADWIN:
    """Thin wrapper around River's ADWIN with a common interface."""

    def __init__(self, delta: float = 0.002):
        self.delta = delta
        self.reset()

    def reset(self) -> None:
        self._d = _ADWIN(delta=self.delta)

    def update(self, x: float) -> bool:
        self._d.update(x)
        return bool(self._d.drift_detected)


def make_detector(name: str, **kw):
    return {"adwin": ADWIN, "page_hinkley": PageHinkley}[name](**kw)
