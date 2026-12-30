"""Fixed, per-series scales estimated from a separate block of revealed history."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HistoryScale:
    """Standardize inputs and divide labels by their historical standard deviation.

    Pass only the calibration block to fit. A constant feature has no estimated
    scale and stays zero. A constant target requires a longer calibration block.
    """

    mean: np.ndarray
    std: np.ndarray
    target_scale: float

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray) -> HistoryScale:
        x = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float)
        if x.ndim != 2 or target.ndim != 1 or len(x) != len(target) or len(x) < 2:
            raise ValueError("Calibration requires at least two aligned feature rows and labels")
        if not np.isfinite(x).all() or not np.isfinite(target).all():
            raise ValueError("Calibration values must be finite")
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[x.min(axis=0) == x.max(axis=0)] = 0.0
        scale = float(target.std())
        if target.min() == target.max() or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Calibration labels must have finite, positive standard deviation")
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("Calibration feature statistics must be finite")
        return cls(mean, std, scale)

    def transform_features(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.mean):
            raise ValueError("Expected the same features as the calibration block")
        return np.divide(x - self.mean, self.std, out=np.zeros_like(x), where=self.std > 0)
