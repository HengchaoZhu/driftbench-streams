"""Prequential evaluation engine with label delay.

Order at each time t:  predict(x_t) -> (label y_{t-delay} arrives) score -> update.
Nothing with index > t - delay is ever passed to a model, conformal object or controller.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from aas.conformal import ACI
from aas.control import ControlledModel
from aas.data.synthetic import Stream
from aas.models import AdaptiveModel


@dataclass
class RunLog:
    t: np.ndarray
    y: np.ndarray
    yhat: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    regime: np.ndarray
    wall_time: float
    n_refits: int
    extra: dict


def run_stream(stream: Stream, model: AdaptiveModel, aci: ACI | None = None, verbose: bool = False) -> RunLog:
    T, delay = stream.T, stream.delay
    yhat = np.full(T, np.nan)
    lo = np.full(T, -np.inf)
    hi = np.full(T, np.inf)
    call_ids: dict[int, int] = {}
    revealed_cov: list[float] = []
    if isinstance(model, ControlledModel) and aci is not None:
        model.coverage_hook = lambda: float(np.mean(revealed_cov[-100:])) if revealed_cov else None
    t0, c0 = time.perf_counter(), time.thread_time()
    for t in range(T):
        x = stream.X[t]
        yhat[t] = model.predict(x)
        if isinstance(model, ControlledModel):
            call_ids[t] = model._call
        if aci is not None:
            lo[t], hi[t] = aci.interval(yhat[t])
        s = t - delay
        if s < 0:
            continue
        y_s = float(stream.y[s])
        if aci is not None:
            aci.update(y_s, lo[s], hi[s], yhat[s])
            if np.isfinite(lo[s]):
                revealed_cov.append(1.0 if lo[s] <= y_s <= hi[s] else 0.0)
        if isinstance(model, ControlledModel):
            model.n_seen += 1
            model.observe_with(stream.X[s], y_s, model.take_pending(call_ids.pop(s)))
        else:
            model.observe(stream.X[s], y_s)
        if verbose and t % 1000 == 0:
            print(f"t={t}")
    wall, cpu = time.perf_counter() - t0, time.thread_time() - c0
    extra = {}
    if isinstance(model, ControlledModel):
        extra = {
            "switches": model.switches, "actions": model.actions_taken, "decisions": model.n_decisions,
            "invalid_actions": model.n_invalid, "history": model.history,
            "rejections": model.validator.rejections, "remaining_budget": model.budget,
            "llm_calls": getattr(model.controller, "n_calls", 0), "llm_tokens": getattr(model.controller, "n_tokens", 0),
            "llm_cached_tokens": getattr(model.controller, "n_cached_tokens", 0), "llm_errors": getattr(model.controller, "n_errors", 0),
            "llm_refusals": getattr(model.controller, "n_refusals", 0),
        }
    elif hasattr(model, "alarms"):
        extra = {"alarms": list(model.alarms)}
    extra["cpu_time"] = cpu  # this thread's CPU seconds: unlike wall_time it excludes waiting for an API or a lock
    return RunLog(t=np.arange(T), y=stream.y.copy(), yhat=yhat, lo=lo, hi=hi, regime=stream.regime.copy(),
                  wall_time=wall, n_refits=model.n_refits, extra=extra)
