"""Candidate adaptive models. All share the predict/observe interface.

Models only ever see (x, y) pairs the engine has *revealed* (i.e. whose label has arrived).
"""
from __future__ import annotations

from collections import deque
from math import fsum

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, Ridge

from aas.drift import make_detector


class AdaptiveModel:
    name = "base"
    tunable_window = False

    def __init__(self):
        self.n_seen = 0
        self.n_refits = 0

    def predict(self, x: np.ndarray) -> float:
        raise NotImplementedError

    def observe(self, x: np.ndarray, y: float) -> None:
        self.n_seen += 1
        self._observe(x, y)

    def _observe(self, x: np.ndarray, y: float) -> None:
        raise NotImplementedError

    # --- hooks used by controllers; default: unsupported ---
    def refit(self) -> bool:
        """Force a refit from currently available data. Returns True if something happened."""
        return False

    def retune(self, window: int) -> bool:
        return False


def _linear(kind: str, alpha: float):
    if kind == "ridge":
        return Ridge(alpha=alpha)
    if kind == "lasso":
        return Lasso(alpha=alpha, max_iter=5000)
    raise ValueError(kind)


class RollingMean(AdaptiveModel):
    """Mean of the most recent revealed labels, or zero before the first label."""

    name = "rolling_mean"

    def __init__(self, window: int = 50):
        super().__init__()
        if window < 1:
            raise ValueError("window must be positive")
        self.labels: deque[float] = deque(maxlen=window)

    def predict(self, x):
        # Re-sum the bounded history so an evicted outlier leaves no rounding drift.
        return fsum(self.labels) / len(self.labels) if self.labels else 0.0

    def _observe(self, x, y):
        self.labels.append(y)


class FrozenLinear(AdaptiveModel):
    """B0: fit once on the first `warmup` labels, never updated."""

    name = "frozen"

    def __init__(self, warmup: int = 500, kind: str = "ridge", alpha: float = 1.0):
        super().__init__()
        self.warmup, self.kind, self.alpha = warmup, kind, alpha
        self.buf_x, self.buf_y = [], []
        self.est = None

    def predict(self, x):
        return float(self.est.predict(x[None])[0]) if self.est is not None else 0.0

    def _observe(self, x, y):
        if self.est is not None:
            return
        self.buf_x.append(x)
        self.buf_y.append(y)
        if len(self.buf_y) >= self.warmup:
            self.est = _linear(self.kind, self.alpha).fit(np.asarray(self.buf_x), np.asarray(self.buf_y))
            self.n_refits += 1
            self.buf_x, self.buf_y = [], []


class RollingLinear(AdaptiveModel):
    """B1: refit a (penalised) linear model on the last `window` labels every `refit_every` labels."""

    name = "rolling"
    tunable_window = True

    def __init__(self, window: int = 500, refit_every: int = 50, kind: str = "lasso", alpha: float = 0.05,
                 min_samples: int = 30):
        super().__init__()
        self.window, self.refit_every, self.kind, self.alpha, self.min_samples = window, refit_every, kind, alpha, min_samples
        self.buf_x: deque = deque(maxlen=window)
        self.buf_y: deque = deque(maxlen=window)
        self.est = None
        self.since_refit = 0

    def predict(self, x):
        return float(self.est.predict(x[None])[0]) if self.est is not None else 0.0

    def _observe(self, x, y):
        self.buf_x.append(x)
        self.buf_y.append(y)
        self.since_refit += 1
        if self.since_refit >= self.refit_every and len(self.buf_y) >= self.min_samples:
            self.refit()

    def refit(self) -> bool:
        if len(self.buf_y) < self.min_samples:
            return False
        self.est = _linear(self.kind, self.alpha).fit(np.asarray(self.buf_x), np.asarray(self.buf_y))
        self.n_refits += 1
        self.since_refit = 0
        return True

    def retune(self, window: int) -> bool:
        self.window = window
        self.buf_x = deque(list(self.buf_x)[-window:], maxlen=window)
        self.buf_y = deque(list(self.buf_y)[-window:], maxlen=window)
        return self.refit()

    def truncate(self, keep: int) -> None:
        """Drop all but the last `keep` samples (used after a drift alarm)."""
        self.buf_x = deque(list(self.buf_x)[-keep:], maxlen=self.window)
        self.buf_y = deque(list(self.buf_y)[-keep:], maxlen=self.window)


class OnlineRLS(AdaptiveModel):
    """B2: recursive least squares with forgetting factor lam; P0 = delta*I acts as ridge prior.

    Numerical safeguards (all pre-specified, none data-dependent): the effective memory 1/(1-lam) is at
    least `memory_factor` x (d+1) samples; trace(P) is capped at its prior value delta*(d+1); P is
    re-symmetrised after every update and checked for positive definiteness every `check_every` updates
    (forgetting amplifies rounding errors by 1/lam per step, so over long streams P can lose positive
    definiteness and the weights blow up); if the check fails P is reset to the prior and `n_resets` counts it.
    """

    name = "rls"

    def __init__(self, d: int, lam: float | None = None, delta: float = 10.0, memory_factor: float = 2.0,
                 check_every: int = 50):
        super().__init__()
        self.d, self.delta, self.check_every = d, delta, check_every
        self.lam = lam if lam is not None else max(0.995, 1.0 - 1.0 / (memory_factor * (d + 1)))
        self.trace_max = delta * (d + 1)
        self.w = np.zeros(d + 1)
        self.P = delta * np.eye(d + 1)
        self.n_resets = 0

    @staticmethod
    def _aug(x):
        return np.append(x, 1.0)

    def predict(self, x):
        return float(self._aug(x) @ self.w)

    def _observe(self, x, y):
        z = self._aug(x)
        Pz = self.P @ z
        k = Pz / (self.lam + z @ Pz)
        self.w += k * (y - z @ self.w)
        P = (self.P - np.outer(k, Pz)) / self.lam
        P = 0.5 * (P + P.T)
        unhealthy = (not np.all(np.isfinite(P))) or np.diag(P).min() <= 0.0
        if not unhealthy and self.n_seen % self.check_every == 0:
            unhealthy = float(np.linalg.eigvalsh(P)[0]) <= 1e-10
        if unhealthy:
            P = self.delta * np.eye(self.d + 1)
            self.n_resets += 1
        tr = float(np.trace(P))
        if tr > self.trace_max:
            P *= self.trace_max / tr
        self.P = P

    def refit(self) -> bool:  # "update" == forget the past quickly
        self.P = self.delta * np.eye(self.d + 1)
        self.n_refits += 1
        return True


class DriftRefit(AdaptiveModel):
    """B3 refits on a loss increase. Set keep_after_alarm=None to retain the current rolling buffer."""

    name = "drift_refit"
    tunable_window = True

    def __init__(self, window: int = 500, refit_every: int = 50, detector: str = "adwin",
                 keep_after_alarm: int | None = 50, kind: str = "lasso", alpha: float = 0.05, **det_kw):
        super().__init__()
        self.base = RollingLinear(window=window, refit_every=refit_every, kind=kind, alpha=alpha)
        self.detector = make_detector(detector, **det_kw)
        self.keep_after_alarm = keep_after_alarm
        self.alarms: list[int] = []
        self.loss_tail: deque = deque(maxlen=200)
        self.prediction_at_reveal: float | None = None

    @property
    def n_refits(self):
        return self.base.n_refits

    @n_refits.setter
    def n_refits(self, v):
        pass

    def predict(self, x):
        return self.base.predict(x)

    def _observe(self, x, y):
        # Keep the precise value used by the detector, before seeing y or refitting.
        self.prediction_at_reveal = self.base.predict(x)
        r2 = float((y - self.prediction_at_reveal) ** 2)
        self.loss_tail.append(r2)
        alarm = self.detector.update(r2)
        self.base.observe(x, y)
        if alarm and self._loss_increased():
            self.alarms.append(self.n_seen)
            if self.keep_after_alarm is not None:
                self.base.truncate(self.keep_after_alarm)
            self.base.refit()

    def _loss_increased(self) -> bool:
        """ADWIN fires on decreases too (e.g. after the first fit); only react to increases."""
        tail = list(self.loss_tail)
        if len(tail) < 100:
            return False  # no reference yet -> no evidence of an increase
        return float(np.mean(tail[-50:])) > float(np.mean(tail[:-50]))

    def refit(self):
        return self.base.refit()

    def retune(self, window):
        return self.base.retune(window)


class TreeModel(AdaptiveModel):
    """Gradient-boosted trees refit periodically on a rolling window (structural-change candidate)."""

    name = "tree_boost"
    tunable_window = True

    def __init__(self, window: int = 500, refit_every: int = 100, min_samples: int = 50, **hgb_kw):
        super().__init__()
        self.window, self.refit_every, self.min_samples = window, refit_every, min_samples
        self.hgb_kw = {"max_iter": 50, "learning_rate": 0.1, "max_depth": 3, **hgb_kw}
        self.buf_x: deque = deque(maxlen=window)
        self.buf_y: deque = deque(maxlen=window)
        self.est = None
        self.since_refit = 0

    def predict(self, x):
        return float(self.est.predict(x[None])[0]) if self.est is not None else 0.0

    def _observe(self, x, y):
        self.buf_x.append(x)
        self.buf_y.append(y)
        self.since_refit += 1
        if self.since_refit >= self.refit_every and len(self.buf_y) >= self.min_samples:
            self.refit()

    def refit(self):
        if len(self.buf_y) < self.min_samples:
            return False
        self.est = HistGradientBoostingRegressor(**self.hgb_kw).fit(np.asarray(self.buf_x), np.asarray(self.buf_y))
        self.n_refits += 1
        self.since_refit = 0
        return True

    def retune(self, window):
        self.window = window
        self.buf_x = deque(list(self.buf_x)[-window:], maxlen=window)
        self.buf_y = deque(list(self.buf_y)[-window:], maxlen=window)
        return self.refit()


class HedgeEnsemble(AdaptiveModel):
    """B4: exponential-weights combination with fixed-share mixing (eta: learning rate, share: forgetting).

    share=0 -> Hedge; share>0 -> DMA-like forgetting that lets weights move back toward uniform.
    Weights are updated with each model's *prequential* loss: the member predictions made at predict-time are
    queued and scored when their label arrives, so under label delay the loss is that of the prediction
    actually emitted at time s (not a re-prediction by members that have since seen labels s-delay..s-1).
    Hedge needs bounded losses: squared errors are divided by a slow EWMA of the best member's loss and
    clipped at `clip`, so one diverging member cannot freeze the weights of the others.
    """

    name = "hedge"

    def __init__(self, members: dict[str, AdaptiveModel], eta: float = 0.1, share: float = 0.01,
                 clip: float = 10.0, scale_rate: float = 0.01):
        super().__init__()
        self.members = members
        self.names = list(members)
        self.eta, self.share, self.clip, self.scale_rate = eta, share, clip, scale_rate
        self.w = np.ones(len(members)) / len(members)
        self.scale: float | None = None
        self.weight_history: list[np.ndarray] = []
        self.pending: deque = deque()  # member predictions in predict order; labels arrive in the same order

    def member_predictions(self, x):
        return np.array([self.members[n].predict(x) for n in self.names])

    def predict(self, x):
        preds = self.member_predictions(x)
        self.pending.append(preds)
        return float(self.w @ preds)

    def _observe(self, x, y):
        # prequential losses: the predictions emitted for this sample (a fresh prediction only if observe is
        # called without a preceding predict, e.g. when a member is trained on labels it never predicted)
        preds = self.pending.popleft() if self.pending else self.member_predictions(x)
        self.update_weights((preds - y) ** 2)
        for n in self.names:
            self.members[n].observe(x, y)

    def update_weights(self, losses: np.ndarray) -> None:
        best = float(losses.min())
        self.scale = best if self.scale is None else (1 - self.scale_rate) * self.scale + self.scale_rate * best
        norm = np.clip(losses / max(self.scale, 1e-12), 0.0, self.clip)
        w = self.w * np.exp(-self.eta * norm)
        w = w / w.sum()
        if self.share > 0:
            w = (1 - self.share) * w + self.share / len(w)
        self.w = w
        self.weight_history.append(w.copy())

    @property
    def n_refits(self):
        return sum(m.n_refits for m in self.members.values())

    @n_refits.setter
    def n_refits(self, v):
        pass


def linear_members(d: int, kind: str = "lasso") -> dict[str, AdaptiveModel]:
    """Build fresh B1 and B2 members without allocating the drift or tree models."""
    return {
        "rolling_lasso": RollingLinear(window=500, refit_every=50, kind=kind, alpha=0.05),
        "online_rls": OnlineRLS(d=d),
    }


def build_library(d: int, warmup: int, kind: str = "lasso") -> dict[str, AdaptiveModel]:
    """The candidate library shared by all controllers (and by the Hedge baseline)."""
    return {
        **linear_members(d, kind),
        "drift_refit": DriftRefit(window=500, refit_every=50, kind=kind, alpha=0.05),
        "tree_boost": TreeModel(window=500, refit_every=100),
    }
