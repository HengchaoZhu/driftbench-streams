"""Evaluation metrics computed from a RunLog.

Error, coverage and recovery metrics are restricted to t >= t0 (end of warmup). Action, switch and
false-action counts are whole-run counters: the controller is also consulted during the warm-up.
"""
from __future__ import annotations

from itertools import pairwise

import numpy as np

from aas.engine import RunLog


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full(len(x), np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def recovery_time(sq_err: np.ndarray, cp: int, window: int = 100, tol: float = 1.5, horizon: int = 1500) -> float:
    """Count observations from cp through the first qualifying post-change window.

    The threshold is tol times the model's own MSE immediately before cp.
    Return NaN if no full window qualifies within the first horizon observations.
    """
    post = sq_err[cp:cp + horizon]
    if cp < window or len(post) < window:
        return float("nan")
    pre = float(np.mean(sq_err[cp - window:cp]))
    rm = rolling_mean(post, window)
    for count in range(window, len(post) + 1):
        if rm[count - 1] <= tol * pre:
            return float(count)
    return float("nan")


def summarize(log: RunLog, t0: int, change_points: list[int], alarm_tolerance: int = 200, alpha: float = 0.1,
              rolling_window: int = 500) -> dict:
    """Metrics over t >= t0. t0 is the evaluation start (warmup, or the pre-registered test_start)."""
    sl = slice(t0, None)
    err = log.y[sl] - log.yhat[sl]
    sq = (log.y - log.yhat) ** 2
    out = {
        "preq_mse": float(np.mean(err**2)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "wall_time": log.wall_time,
        "cpu_time": log.extra.get("cpu_time", float("nan")),
        "n_refits": log.n_refits,
    }
    for r in np.unique(log.regime[sl]):
        m = log.regime[sl] == r
        out[f"mse_regime{int(r)}"] = float(np.mean(err[m] ** 2))
    if log.b3_predictions is not None:
        # Compare exactly the same targets. The final delayed labels never reached the detector.
        issued, recomputed = log.b3_predictions[sl].T
        out["b3_n_revealed"] = len(issued)
        out["b3_n_changed"] = int(np.count_nonzero(np.abs(issued - recomputed) > 1e-8))
        if len(issued):
            targets = log.y[t0:t0 + len(issued)]
            out["b3_emitted_mse"] = float(np.mean((issued - targets) ** 2))
            out["b3_recomputed_mse"] = float(np.mean((recomputed - targets) ** 2))
    changes = sorted(cp for cp in change_points if t0 <= cp < len(sq))
    rts = []
    for cp, stop in pairwise(changes + [len(sq)]):
        # A later shift can lower error even if the model never adapted to this one.
        delay = recovery_time(sq[:stop], cp)
        if not np.isnan(delay):
            rts.append(delay)
    out["recovery_time"] = float(np.mean(rts)) if rts else float("nan")  # mean over the change points that recovered
    finite = np.isfinite(log.lo[sl])
    if finite.any():
        y, lo, hi = log.y[sl][finite], log.lo[sl][finite], log.hi[sl][finite]
        covered = (lo <= y) & (y <= hi)
        out["coverage"] = float(np.mean(covered))
        out["interval_width"] = float(np.mean(hi - lo))
        # Gneiting & Raftery interval score at level alpha
        out["interval_score"] = float(np.mean((hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)))
        if len(covered) >= rolling_window:
            rc = rolling_mean(covered.astype(float), rolling_window)
            out["rolling_coverage_min"] = float(np.nanmin(rc))
            out["rolling_coverage_max"] = float(np.nanmax(rc))
    ex = log.extra
    if "b3_n_alarms" in ex:
        out["b3_n_alarms"] = ex["b3_n_alarms"]
    out["switches"] = ex.get("switches", 0)
    out["actions"] = ex.get("actions", 0)
    out["invalid_actions"] = ex.get("invalid_actions", 0)
    out["llm_calls"] = ex.get("llm_calls", 0)
    out["llm_tokens"] = ex.get("llm_tokens", 0)
    out["llm_cached_tokens"] = ex.get("llm_cached_tokens", 0)
    out["llm_errors"] = ex.get("llm_errors", 0)
    out["llm_refusals"] = ex.get("llm_refusals", 0)
    # false alarms: non-keep actions far from any true change point (all of them in S0)
    acted = [h["t"] for h in ex.get("history", []) if h["executed"] != "keep"]
    alarms = ex.get("alarms", [])
    def far(t):
        return all(abs(t - cp) > alarm_tolerance for cp in change_points) if change_points else True
    out["false_actions"] = int(sum(far(t) for t in acted))
    out["false_alarms"] = int(sum(far(t) for t in alarms))
    delays = [min([a - cp for a in alarms if a >= cp], default=None) for cp in change_points]
    delays = [d for d in delays if d is not None]
    out["detection_delay"] = float(np.mean(delays)) if delays else float("nan")
    return out
