"""Adaptive Conformal Inference (Gibbs & Candes, 2021) for one-step-ahead regression.

alpha_{t+1} = alpha_t + gamma * (alpha - 1{Y_t not in C_t}).
Scores are absolute residuals; the quantile is computed over the last `window` *revealed* scores.
alpha_t is clipped to [0, 1]; alpha_t = 0 yields the widest finite interval (max score).
"""
from __future__ import annotations

from collections import deque

import numpy as np


class ACI:
    def __init__(self, alpha: float = 0.1, gamma: float = 0.01, window: int = 500, min_scores: int = 30):
        self.alpha, self.gamma, self.window, self.min_scores = alpha, gamma, window, min_scores
        self.alpha_t = alpha
        self.scores: deque = deque(maxlen=window)
        self.alpha_history: list[float] = []

    def radius(self) -> float:
        """Half-width of the interval using only already revealed scores and the current alpha_t."""
        if len(self.scores) < self.min_scores:
            return float("inf")
        level = min(max(1.0 - self.alpha_t, 0.0), 1.0)
        return float(np.quantile(np.asarray(self.scores), level, method="higher"))

    def interval(self, yhat: float) -> tuple[float, float]:
        r = self.radius()
        return yhat - r, yhat + r

    def update(self, y: float, lo: float, hi: float, yhat: float) -> None:
        """Called when the label for a prediction made with interval (lo, hi) arrives."""
        if len(self.scores) >= self.min_scores:  # only adapt once intervals were actually emitted
            miss = 0.0 if lo <= y <= hi else 1.0
            self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.alpha - miss), 0.0, 1.0))
        self.scores.append(abs(y - yhat))
        self.alpha_history.append(self.alpha_t)
