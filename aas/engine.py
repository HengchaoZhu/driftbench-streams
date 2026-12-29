"""Prequential evaluation engine with label delay.

Order at each time t:  predict(x_t) -> (label y_{t-delay} arrives) score -> update.
Nothing with index > t - delay is ever passed to a model, conformal object or controller.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from aas.conformal import ACI
from aas.control import ControlledModel
from aas.data.synthetic import Stream
from aas.models import AdaptiveModel, DriftRefit, HedgeEnsemble


@dataclass
class RunLog:
    t: np.ndarray
    y: np.ndarray
    yhat: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    regime: np.ndarray
    wall_time: float
    n_refits: int  # Fits during this run, including warm-up and shadow members.
    extra: dict
    # Row s holds B3's prediction at issue and its pre-update prediction when y_s arrived.
    b3_predictions: np.ndarray | None = None


def _drift_candidate(model: AdaptiveModel) -> tuple[DriftRefit | None, int | None]:
    """Locate B3 once, including the named shadow candidate in a built-in library."""
    if isinstance(model, DriftRefit):
        return model, None
    if isinstance(model, (ControlledModel, HedgeEnsemble)):
        pool = model.lib if isinstance(model, ControlledModel) else model.members
        candidate = pool.get(DriftRefit.name)
        if isinstance(candidate, DriftRefit):
            return candidate, model.names.index(DriftRefit.name)
    return None, None


def run_stream(stream: Stream, model: AdaptiveModel, aci: ACI | None = None, verbose: bool = False) -> RunLog:
    """Evaluate a separate stream while retaining the model's learned state."""
    if not isinstance(model, HedgeEnsemble):
        return _run_stream(stream, model, aci, verbose)

    # Hedge pairs labels by FIFO order. Neither a previous prediction nor this
    # run's unrevealed tail has a matching label in another stream.
    caller_pending = model.pending
    model.pending = deque()
    try:
        return _run_stream(stream, model, aci, verbose)
    finally:
        model.pending = caller_pending


def _run_stream(stream: Stream, model: AdaptiveModel, aci: ACI | None, verbose: bool) -> RunLog:
    T, delay = stream.T, stream.delay
    initial_refits = model.n_refits
    drift, member_index = _drift_candidate(model)
    initial_alarms = len(drift.alarms) if drift is not None else 0
    initial_seen = drift.n_seen if drift is not None else 0
    pairs = np.empty((max(T - delay, 0), 2)) if drift is not None else None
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
        issued = yhat[s]
        if isinstance(model, ControlledModel):
            pending = model.take_pending(call_ids.pop(s))
            if member_index is not None:
                issued = pending[0][member_index]
            model.n_seen += 1
            model.observe_with(stream.X[s], y_s, pending)
        else:
            if isinstance(model, HedgeEnsemble) and member_index is not None:
                # Hedge consumes the oldest member predictions during observe.
                issued = model.pending[0][member_index]
            model.observe(stream.X[s], y_s)
        if drift is not None:
            pairs[s] = (issued, drift.prediction_at_reveal)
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
    elif isinstance(model, DriftRefit):
        # Alarm times use the count of revealed labels within this run.
        extra = {"alarms": [n - initial_seen for n in model.alarms[initial_alarms:]]}
    elif hasattr(model, "alarms"):
        extra = {"alarms": list(model.alarms)}
    if drift is not None:
        extra["b3_n_alarms"] = len(drift.alarms) - initial_alarms
    extra["cpu_time"] = cpu  # this thread's CPU seconds: unlike wall_time it excludes waiting for an API or a lock
    return RunLog(t=np.arange(T), y=stream.y.copy(), yhat=yhat, lo=lo, hi=hi, regime=stream.regime.copy(),
                  wall_time=wall, n_refits=model.n_refits - initial_refits, extra=extra, b3_predictions=pairs)
