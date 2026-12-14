"""Layer 3/2 glue: controller state, actions, the action validator, the controlled model and rule controllers.

Every controller (rule, random, greedy, oracle, LLM) receives the *same* ControllerState and may only
*propose* an Action. The ActionValidator decides whether it is executed; rejected proposals become Keep.
"""
from __future__ import annotations

from collections import deque
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aas.drift import make_detector
from aas.models import AdaptiveModel, HedgeEnsemble

ActionType = Literal["keep", "update", "retune", "switch", "ensemble"]
ACTIONS: tuple[str, ...] = ("keep", "update", "retune", "switch", "ensemble")


class Action(BaseModel):
    action: ActionType = "keep"
    target_model: str | None = None
    requested_window: int | None = Field(default=None, ge=1, le=1_000_000)  # bounded: an absurd integer must not reach retune
    reason: str = ""


class ControllerState(BaseModel):
    t: int
    n_labeled: int
    recent_rmse: float
    baseline_rmse: float
    drift_score: float  # fraction of recent residual variance vs baseline (ratio), >1 means worse
    drift_alarm: bool
    coverage_90: float | None
    active_model: str
    candidate_models: list[str]
    candidate_recent_rmse: dict[str, float]
    remaining_update_budget: int
    steps_since_last_switch: int
    history: list[dict]  # last five consultations {t, proposed, target, executed, rejected, reason}


class ValidatorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt key in a config must not fall back to the default

    update_budget: int = 20
    cooldown: int = 100  # minimum labeled steps between switch/ensemble actions
    min_window: int = 50
    max_window: int = 2000
    enabled: bool = True


class ActionValidator:
    """Statistical guardrails. Returns (accepted_action, rejection_reason)."""

    def __init__(self, cfg: ValidatorConfig):
        self.cfg = cfg
        self.rejections: list[dict] = []

    def validate(self, action: Action, state: ControllerState, model: "ControlledModel") -> tuple[Action, str | None]:
        why = self._check(action, state, model)
        if why is None:
            return action, None
        self.rejections.append({"t": state.t, "proposed": action.model_dump(), "reason": why})
        if not self.cfg.enabled:  # G2: guardrails off -> execute anyway (reason still logged) unless it would crash
            if why.startswith("fatal"):
                return Action(action="keep", reason=f"forced keep: {why}"), why
            return action, why
        return Action(action="keep", reason=f"rejected: {why}"), why

    def _check(self, a: Action, s: ControllerState, m: "ControlledModel") -> str | None:
        if a.action == "keep":
            return None
        # fatal checks first: executing these would crash or corrupt the model, so a budget/cooldown
        # rejection must not mask them when the guardrails are disabled (G2 executes non-fatal rejections)
        if a.action == "switch" and a.target_model not in s.candidate_models:
            return f"fatal: unknown target model {a.target_model!r}"
        if a.action == "retune":
            if a.requested_window is None:
                return "fatal: retune needs requested_window"
            if not m.active_supports_retune():
                return f"fatal: active model {s.active_model} has no tunable window"
        if s.remaining_update_budget <= 0:
            return "budget exhausted"
        if a.action in ("switch", "ensemble") and s.steps_since_last_switch < self.cfg.cooldown:
            return f"cooldown ({s.steps_since_last_switch} < {self.cfg.cooldown})"
        if a.action == "switch" and a.target_model == s.active_model:
            return "switch to the already active model"
        if a.action == "ensemble" and s.active_model == "ensemble":
            return "already in ensemble mode"
        if a.action == "retune":
            if a.requested_window < self.cfg.min_window or a.requested_window > self.cfg.max_window:
                return f"window {a.requested_window} outside [{self.cfg.min_window}, {self.cfg.max_window}]"
            if a.requested_window > s.n_labeled:
                return f"window {a.requested_window} exceeds available labels {s.n_labeled} (future data)"
        if a.action == "update" and s.n_labeled < self.cfg.min_window:
            return "not enough labels for update"
        return None


class ControlledModel(AdaptiveModel):
    """A candidate library where every member is shadow-trained on all revealed labels and one is active.

    The controller is consulted every `decision_interval` revealed labels, or immediately when the drift
    detector (on the active model's squared residuals) fires. Prequential losses of *all* members are
    tracked from their stored predictions so that controllers see fair, leak-free candidate statistics.
    """

    name = "controlled"

    def __init__(self, library: dict[str, AdaptiveModel], controller, validator: ActionValidator,
                 initial: str = "rolling_lasso", decision_interval: int = 100, recent_window: int = 100,
                 detector: str = "adwin", hedge_eta: float = 0.1, hedge_share: float = 0.01,
                 reference_window: int = 1000):
        super().__init__()
        self.lib = library
        self.names = list(library)
        self.active = initial
        self.controller, self.validator = controller, validator
        self.decision_interval, self.recent_window = decision_interval, recent_window
        self.detector = make_detector(detector)
        self.hedge = HedgeEnsemble(library, eta=hedge_eta, share=hedge_share)
        self.ensemble_mode = False
        self.pending: dict[int, tuple[np.ndarray, float]] = {}  # call_id -> (member predictions, emitted yhat)
        self._call = 0
        self.recent: dict[str, deque] = {n: deque(maxlen=recent_window) for n in self.names}
        self.recent_active: deque = deque(maxlen=recent_window)
        # reference window: the `reference_window` active losses that precede the recent window
        self.reference_window = reference_window
        self.loss_tail: deque = deque(maxlen=recent_window + reference_window)
        self.budget = validator.cfg.update_budget
        self.last_switch_at = -10**9
        self.alarm_pending = False
        self.history: list[dict] = []
        self.coverage_hook = None  # set by engine: callable -> float|None
        self.n_decisions = 0
        self.n_invalid = 0
        self.switches = 0
        self.actions_taken = 0

    # ---- prediction ----
    def predict(self, x):
        preds = np.array([self.lib[n].predict(x) for n in self.names])
        yhat = float(self.hedge.w @ preds) if self.ensemble_mode else float(preds[self.names.index(self.active)])
        self._call += 1
        self.pending[self._call] = (preds, yhat)
        return yhat

    def take_pending(self, call_id: int) -> tuple[np.ndarray, float]:
        return self.pending.pop(call_id)

    # ---- learning ----
    def _observe(self, x, y):
        # engine passes member predictions via observe_with; plain observe recomputes (no delay case)
        preds = np.array([self.lib[n].predict(x) for n in self.names])
        yhat = float(self.hedge.w @ preds) if self.ensemble_mode else float(preds[self.names.index(self.active)])
        self.observe_with(x, y, (preds, yhat))

    def observe(self, x, y):  # override so n_seen is counted once
        self.n_seen += 1
        self._observe(x, y)

    def observe_with(self, x: np.ndarray, y: float, pending: tuple[np.ndarray, float]) -> None:
        member_preds, yhat = pending
        losses = (member_preds - y) ** 2
        for n, l in zip(self.names, losses):
            self.recent[n].append(float(l))
        active_loss = float((yhat - y) ** 2)  # loss of the prediction actually emitted at predict-time
        self.recent_active.append(active_loss)
        self.loss_tail.append(active_loss)
        self.hedge.update_weights(losses)
        alarm = self.detector.update(active_loss)
        for n in self.names:
            self.lib[n].observe(x, y)
        if alarm and self._loss_increased():
            self.alarm_pending = True
        if self.n_seen % self.decision_interval == 0 or self.alarm_pending:
            self._decide()

    # ---- control ----
    def _reference_mse(self) -> float:
        older = list(self.loss_tail)[:-self.recent_window]
        return float(np.mean(older)) if len(older) >= self.recent_window else float("nan")

    def _loss_increased(self) -> bool:
        """ADWIN also fires on loss *decreases* (e.g. right after the first fit); only increases count as drift."""
        ref = self._reference_mse()
        return bool(np.isfinite(ref)) and float(np.mean(self.recent_active)) > ref

    def state(self) -> ControllerState:
        recent = float(np.sqrt(np.mean(self.recent_active))) if self.recent_active else float("nan")
        base = float(np.sqrt(self._reference_mse()))
        cov = self.coverage_hook() if self.coverage_hook else None
        return ControllerState(
            t=self.n_seen, n_labeled=self.n_seen, recent_rmse=recent, baseline_rmse=base,
            drift_score=float(recent**2 / base**2) if np.isfinite(base) and base > 0 else 1.0,
            drift_alarm=self.alarm_pending, coverage_90=cov,
            active_model="ensemble" if self.ensemble_mode else self.active,
            candidate_models=list(self.names),
            candidate_recent_rmse={n: float(np.sqrt(np.mean(self.recent[n]))) if self.recent[n] else float("nan") for n in self.names},
            remaining_update_budget=self.budget,
            steps_since_last_switch=self.n_seen - self.last_switch_at,
            history=self.history[-5:],
        )

    def active_supports_retune(self) -> bool:
        return (not self.ensemble_mode) and self.lib[self.active].tunable_window

    def _decide(self) -> None:
        s = self.state()
        self.n_decisions += 1
        try:
            proposed = self.controller.propose(s)
            if not isinstance(proposed, Action):
                proposed = Action.model_validate(proposed)
        except ValidationError as e:  # a malformed proposal only; a bug inside a controller raises
            proposed = Action(action="keep", reason=f"unparseable proposal: {e}")
            self.n_invalid += 1
        action, why = self.validator.validate(proposed, s, self)
        if why is not None:
            self.n_invalid += 1
        self._execute(action)
        # `violation` is the guardrail reason; with guardrails on the action was replaced by keep,
        # with guardrails off (G2) it was executed anyway and counts as an invalid executed action.
        self.history.append({"t": s.t, "proposed": proposed.action, "target": proposed.target_model,
                             "executed": action.action, "rejected": why, "reason": proposed.reason[:120]})
        self.alarm_pending = False

    def _execute(self, a: Action) -> None:
        if a.action == "keep":
            return
        self.budget -= 1
        self.actions_taken += 1
        if a.action == "update":
            (self.lib[self.active] if not self.ensemble_mode else self.lib[self.names[int(np.argmax(self.hedge.w))]]).refit()
        elif a.action == "retune":
            self.lib[self.active].retune(int(a.requested_window))
        elif a.action == "switch":
            self.active, self.ensemble_mode = a.target_model, False
            self.last_switch_at, self.switches = self.n_seen, self.switches + 1
        elif a.action == "ensemble":
            self.ensemble_mode = True
            self.last_switch_at, self.switches = self.n_seen, self.switches + 1

    @property
    def n_refits(self):
        return sum(m.n_refits for m in self.lib.values())

    @n_refits.setter
    def n_refits(self, v):
        pass


# ---------------- controllers ----------------
class KeepController:
    """G-baseline: never acts (controlled model == its initial member, plus shadow cost)."""

    def propose(self, s: ControllerState) -> Action:
        return Action(action="keep")


class RuleController:
    """B5: hand-written rules on the same state the LLM sees."""

    def __init__(self, degrade_ratio: float = 1.3, improve_margin: float = 0.1):
        self.degrade_ratio, self.improve_margin = degrade_ratio, improve_margin

    def propose(self, s: ControllerState) -> Action:
        degraded = s.drift_alarm or (s.drift_score > self.degrade_ratio)
        if not degraded:
            return Action(action="keep", reason="no degradation")
        best = min(s.candidate_recent_rmse, key=lambda n: s.candidate_recent_rmse[n])
        if best != s.active_model and s.candidate_recent_rmse[best] < (1 - self.improve_margin) * s.recent_rmse:
            return Action(action="switch", target_model=best, reason="better candidate")
        return Action(action="update", reason="degraded, refit active")


class GreedyController:
    """Validation-based search control: always switch to the candidate with the best recent prequential loss."""

    def propose(self, s: ControllerState) -> Action:
        best = min(s.candidate_recent_rmse, key=lambda n: s.candidate_recent_rmse[n])
        if best == s.active_model:
            return Action(action="keep")
        return Action(action="switch", target_model=best, reason="greedy best recent")


class RandomController:
    """Control for 'more search = better': random valid-looking actions with probability p_act."""

    def __init__(self, seed: int = 0, p_act: float = 0.3):
        self.rng = np.random.default_rng(seed)
        self.p_act = p_act

    def propose(self, s: ControllerState) -> Action:
        if self.rng.random() > self.p_act:
            return Action(action="keep")
        a = self.rng.choice(["update", "retune", "switch", "ensemble"])
        if a == "switch":
            return Action(action="switch", target_model=str(self.rng.choice(s.candidate_models)), reason="random")
        if a == "retune":
            return Action(action="retune", requested_window=int(self.rng.choice([100, 250, 500, 1000])), reason="random")
        return Action(action=str(a), reason="random")


class OracleController:
    """Knows the true change points (synthetic only). Right after each change it shrinks the active window
    to `short` so old-regime data is discarded, then restores `long` once enough new data exists. Upper bound only."""

    def __init__(self, change_points: list[int], delay: int, decision_interval: int, short: int = 50, long: int = 500):
        self.cps = sorted(change_points)
        self.short, self.long = short, long
        self.plan: list[tuple[int, int]] = []  # (when n_labeled >= this, retune to window)
        for cp in self.cps:
            self.plan += [(cp + short, short), (cp + short + long, long)]
        self.plan.sort()

    def propose(self, s: ControllerState) -> Action:
        while self.plan and s.n_labeled >= self.plan[0][0]:
            due, window = self.plan.pop(0)
            if window <= s.n_labeled:
                return Action(action="retune", requested_window=window, reason=f"oracle: scheduled at {due}")
        return Action(action="keep")
