"""A1: LLM-backed controller behind a replaceable adapter.

The LLM receives exactly the same ControllerState as the rule controller, serialised as JSON, and must
answer with a JSON object matching the Action schema. It has proposal rights only; the ActionValidator
decides. Every prompt/response pair is appended to a JSONL trace for auditability.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Protocol

from aas.control import ACTIONS, Action, ControllerState

# v2 (cost only): the prompt documents the state fields and the validator rules so that it exceeds the
# minimum cacheable prefix, the state is serialised compactly, and reasons are asked to be short.
PROMPT_VERSION = "v2"
SYSTEM_PROMPT = """You are the model controller of an online regression system under distribution shift. A library of
candidate models is trained in the background on every label as it arrives, and exactly one of them (or their
weighted mixture) produces the forecasts. Each time you are consulted you receive a JSON state summary computed
only from labels that have already arrived. Propose exactly one action for the adaptive model.

Actions
- keep: do nothing.
- update: refit the active model on its current window (cheap, resets accumulated staleness).
- retune: change the active model's rolling window to requested_window (50-2000) and refit. Smaller windows
  adapt faster after a change, larger windows are more accurate when the process is stable.
- switch: make target_model (one of candidate_models) the active model. All candidates are kept warm.
- ensemble: predict with an exponentially weighted average of all candidates.

State fields
- t, n_labeled: number of labels revealed so far (labels can arrive with a delay).
- recent_rmse: RMSE of the forecasts actually issued, over the most recent labels.
- baseline_rmse: RMSE of the issued forecasts over the longer window before that; the reference level
  (null early in the stream).
- drift_score: recent mean squared error divided by the reference mean squared error. About 1 when nothing
  has changed, well above 1 when accuracy has degraded.
- drift_alarm: true when a change detector on the active model's loss has fired since the last consultation
  and the loss went up.
- coverage_90: recent empirical coverage of the 90 % prediction intervals (target 0.9), or null.
- active_model: the model currently producing forecasts, or "ensemble".
- candidate_models, candidate_recent_rmse: the library, and each member's RMSE over the most recent labels
  measured on forecasts it made before it saw those labels.
- remaining_update_budget: non-keep actions left for the whole stream.
- steps_since_last_switch: labels since the last switch or ensemble action.
- history: your most recent consultations: label count t, the proposed action and target, the action that
  was executed, and the reason if the proposal was refused.

Rules enforced after you answer (a refused proposal is executed as keep)
- every non-keep action consumes one unit of remaining_update_budget; with no budget left only keep works;
- switch and ensemble are refused during the cooldown that follows a switch or ensemble action;
- switch needs a target_model from candidate_models that is not already the active model;
- retune needs requested_window between 50 and 2000 and no larger than n_labeled, and applies only when the
  active model has a rolling window;
- ensemble is refused when the mixture is already active.

Acting in a stationary regime wastes budget and adds variance. Prefer keep unless the evidence (drift_alarm,
drift_score well above 1, a candidate with clearly lower candidate_recent_rmse than recent_rmse, or
coverage_90 far from 0.9) indicates degradation.

Answer with a single JSON object with keys action, target_model, requested_window, reason. Use null for
target_model and requested_window when the action does not need them. Keep reason to one short sentence of
at most 20 words."""

PROMPT_HASH = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:16]

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "target_model": {"type": ["string", "null"]},
        "requested_window": {"type": ["integer", "null"]},  # bounds live on Action: the API's schema subset rejects minimum/maximum
        "reason": {"type": "string"},
    },
    "required": ["action", "target_model", "requested_window", "reason"],
    "additionalProperties": False,
}


class FatalLLMError(RuntimeError):
    """A failure that every later call would repeat (bad request, credentials, billing, a failed batch).
    It aborts the run: falling back to `keep` here would write rows that look like LLM decisions but are not."""


REFUSAL = "refused by the API (stop_reason=refusal)"


def _keep(reason: str) -> dict:
    return {"action": "keep", "target_model": None, "requested_window": None, "reason": reason}


def render_state(state: ControllerState) -> str:
    """Compact JSON view of the state sent to the LLM: 4 decimals, non-finite -> null, no whitespace, and the
    free-text reasons of earlier proposals dropped from the history. The information is that of ControllerState."""

    def clean(v):
        if isinstance(v, float):
            return round(v, 4) if math.isfinite(v) else None
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        return v

    d = clean(state.model_dump())
    d["history"] = [{k: v for k, v in h.items() if k != "reason"} for h in d["history"]]
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


class LLMAdapter(Protocol):
    def complete(self, system: str, user: str, schema: dict) -> tuple[dict, dict | int]:
        """Return (parsed JSON object, token usage: a dict of counts or a total)."""


class MockAdapter:
    """Deterministic stand-in for tests and offline smoke runs. `policy` maps a state dict to an action dict."""

    def __init__(self, policy=None):
        self.policy = policy or (lambda state: _keep("mock"))
        self.tag = "mock"
        self.calls: list[dict] = []
        self.batch_sizes: list[int] = []

    def complete(self, system, user, schema):
        state = json.loads(user)
        out = self.policy(state)
        self.calls.append({"state": state, "out": out})
        return out, 0

    def complete_batch(self, requests):
        self.batch_sizes.append(len(requests))
        return [self.complete(*r) for r in requests]


class AnthropicAdapter:
    """Calls the Claude API with a JSON-schema constrained output and a cached system prompt.

    `complete` is one synchronous Messages call; `complete_batch` sends many requests through the Message
    Batches API (half price) and waits for them. No refusal fallback model is configured: a refusal is
    recorded as `keep`, because a different model answering would not be the treatment under test.
    """

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", max_tokens: int = 1024,
                 batch: bool = False, poll_seconds: float = 10.0):
        import anthropic  # imported lazily so the rest of the package has no hard dependency

        self._anthropic = anthropic
        key = os.environ.get("AAS_ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("Set AAS_ANTHROPIC_API_KEY to enable the optional provider.")
        self.client = anthropic.Anthropic(api_key=key, max_retries=5)
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.batch, self.poll_seconds = batch, poll_seconds
        self.tag = f"anthropic:{model}:{effort}"

    def _request(self, system: str, user: str, schema: dict) -> dict:
        # rounds of a batched run can be more than five minutes apart, so the batch path uses the 1-hour cache
        cache = {"type": "ephemeral", "ttl": "1h"} if self.batch else {"type": "ephemeral"}
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": cache}],
            "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        }

    @staticmethod
    def _parse(msg) -> tuple[dict, dict]:
        u = msg.usage
        usage = {"input": int(u.input_tokens or 0), "output": int(u.output_tokens or 0),
                 "cache_read": int(getattr(u, "cache_read_input_tokens", 0) or 0),
                 "cache_write": int(getattr(u, "cache_creation_input_tokens", 0) or 0)}
        if msg.stop_reason == "refusal":
            return _keep(REFUSAL), usage
        text = next(b.text for b in msg.content if b.type == "text")
        return json.loads(text), usage

    def _fatal(self):
        a = self._anthropic  # 400/401/403/404: the same request would fail again (schema, key, credit balance, model id)
        return (a.BadRequestError, a.AuthenticationError, a.PermissionDeniedError, a.NotFoundError)

    def complete(self, system, user, schema):
        try:
            msg = self.client.messages.create(**self._request(system, user, schema))
        except self._fatal() as e:
            raise FatalLLMError(f"{type(e).__name__}: {e}") from e
        return self._parse(msg)

    def complete_batch(self, requests):
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request

        try:
            batch = self.client.messages.batches.create(requests=[
                Request(custom_id=f"r{i}", params=MessageCreateParamsNonStreaming(**self._request(*r)))
                for i, r in enumerate(requests)])
        except self._fatal() as e:
            raise FatalLLMError(f"{type(e).__name__}: {e}") from e
        while self.client.messages.batches.retrieve(batch.id).processing_status != "ended":
            time.sleep(self.poll_seconds)
        out: list = [RuntimeError("no result returned for this request")] * len(requests)
        for r in self.client.messages.batches.results(batch.id):  # arrives in any order: keyed by custom_id
            i = int(r.custom_id[1:])
            if r.result.type == "succeeded":
                try:
                    out[i] = self._parse(r.result.message)
                except Exception as e:  # truncated or unparseable output of this one request
                    out[i] = e
            elif r.result.type == "errored" and "invalid_request" in str(r.result.error):
                raise FatalLLMError(f"batch {batch.id} request {r.custom_id}: {r.result.error}")
            else:
                out[i] = RuntimeError(f"batch request {r.result.type}")
        return out


class BatchBroker:
    """Lets streams that each run in their own thread share one batch per round of decisions.

    A stream thread calls `stream_start`, then `complete` (the adapter interface) whenever it needs a decision,
    and `stream_done` at the end. When every thread is either waiting for a decision or finished, `serve` sends
    all waiting requests as one batch and hands the answers back. Decisions inside a stream stay sequential;
    only independent streams are batched together. Threads compute one at a time (`cpu`): they are CPU-bound,
    and letting them contend for the interpreter lock costs more than it gains.
    """

    def __init__(self, adapter, n_streams: int):
        self.adapter = adapter
        self.tag = getattr(adapter, "tag", type(adapter).__name__)
        self.cond = threading.Condition()
        self.cpu = threading.Lock()
        self.running = n_streams
        self.pending: list[tuple[int, tuple]] = []
        self.results: dict[int, object] = {}
        self.n_batches = 0
        self._next_id = 0
        self._fatal: str | None = None

    def stream_start(self) -> None:
        self.cpu.acquire()

    def complete(self, system, user, schema):
        with self.cond:
            rid, self._next_id = self._next_id, self._next_id + 1
            self.pending.append((rid, (system, user, schema)))
            self.running -= 1
            self.cond.notify_all()
        self.cpu.release()
        with self.cond:
            while rid not in self.results:
                self.cond.wait()
            out = self.results.pop(rid)
        self.cpu.acquire()
        if isinstance(out, Exception):
            raise out
        return out

    def stream_done(self) -> None:
        self.cpu.release()
        with self.cond:
            self.running -= 1
            self.cond.notify_all()

    def serve(self) -> None:
        while True:
            with self.cond:
                while self.running > 0:
                    self.cond.wait()
                if not self.pending:
                    return
                batch, self.pending = self.pending, []
            if self._fatal is None:
                try:
                    outs = self.adapter.complete_batch([req for _, req in batch])
                    self.n_batches += 1
                except Exception as e:  # a batch that cannot be submitted or collected stops every stream
                    self._fatal = f"{type(e).__name__}: {e}"
            if self._fatal is not None:
                outs = [FatalLLMError(self._fatal) for _ in batch]
            with self.cond:
                for (rid, _), o in zip(batch, outs):
                    self.results[rid] = o
                self.running += len(batch)
                self.cond.notify_all()


class LLMController:
    """Asks the adapter for one proposal per consultation and journals every exchange to `trace_path`.

    With `resume=True` an existing journal is replayed first (same adapter, prompt and state -> stored answer,
    no API call), so an interrupted run continues where it stopped; without it the journal is started afresh.
    """

    def __init__(self, adapter: LLMAdapter, trace_path: str | os.PathLike | None = None, resume: bool = False):
        self.adapter = adapter
        self.trace_path = Path(trace_path) if trace_path else None
        self.n_calls = 0
        self.n_tokens = 0
        self.n_cached_tokens = 0
        self.n_errors = 0
        self.n_refusals = 0
        self.adapter_tag = getattr(adapter, "tag", type(adapter).__name__)  # which model answered: part of the journal key
        self._replay: list[dict] = []
        if self.trace_path:
            if resume and self.trace_path.exists():
                for line in self.trace_path.read_text().splitlines():
                    entry = json.loads(line)
                    if entry.get("error") or entry.get("prompt_hash") != PROMPT_HASH or entry.get("adapter") != self.adapter_tag:
                        break  # answers after a failed call, to another prompt or from another model are asked again
                    self._replay.append(entry)
            with open(self.trace_path, "w") as f:
                f.writelines(json.dumps(e) + "\n" for e in self._replay)

    def propose(self, state: ControllerState) -> Action:
        user = render_state(state)
        i, self.n_calls = self.n_calls, self.n_calls + 1
        if i < len(self._replay):
            entry = self._replay[i]
            if entry["user"] != user:
                raise RuntimeError(f"{self.trace_path}: journal entry {i} does not match this run; delete it to start afresh")
            raw, usage, error = entry["response"], entry["usage"], False
        else:
            try:
                raw, usage = self.adapter.complete(SYSTEM_PROMPT, user, ACTION_SCHEMA)
                error = False
            except FatalLLMError:
                raise
            except Exception as e:  # a transient failure of one call must not crash a 6000-step run: keep, and count it
                raw, usage, error = _keep(f"adapter error: {e}"), 0, True
                self.n_errors += 1
            if self.trace_path:
                with open(self.trace_path, "a") as f:
                    f.write(json.dumps({"t": state.t, "adapter": self.adapter_tag, "prompt_version": PROMPT_VERSION, "prompt_hash": PROMPT_HASH, "user": user,
                                        "state": state.model_dump(), "response": raw, "usage": usage, "error": error}) + "\n")
        if isinstance(usage, dict):
            self.n_cached_tokens += int(usage.get("cache_read", 0))
            usage = sum(int(v) for v in usage.values())
        self.n_tokens += int(usage)
        self.n_refusals += raw.get("reason") == REFUSAL
        return Action.model_validate(raw)  # ValidationError is handled by ControlledModel -> keep + invalid count


def rule_like_policy(state: dict) -> dict:
    """Mock policy mirroring RuleController; lets the whole LLM path run offline."""
    degraded = state["drift_alarm"] or state["drift_score"] > 1.3
    if not degraded:
        return _keep("stable")
    cands = state["candidate_recent_rmse"]
    best = min(cands, key=cands.get)
    if best != state["active_model"] and cands[best] < 0.9 * state["recent_rmse"]:
        return {"action": "switch", "target_model": best, "requested_window": None, "reason": "better candidate"}
    return {"action": "retune", "target_model": None, "requested_window": 100, "reason": "shrink window after drift"}


def make_adapter(spec: dict) -> LLMAdapter:
    kind = spec.get("kind")  # no default: a typo must not turn an API run into a mock run
    if kind == "mock":
        policy = spec.get("policy", "rule_like")
        if policy not in ("rule_like", "keep"):
            raise ValueError(f"unknown mock policy {policy!r}")
        return MockAdapter(rule_like_policy if policy == "rule_like" else None)
    if kind == "anthropic":
        return AnthropicAdapter(model=spec.get("model", "claude-opus-5-5"), effort=spec.get("effort", "low"),
                                batch=bool(spec.get("batch", False)), poll_seconds=float(spec.get("poll_seconds", 10.0)))
    raise ValueError(f"unknown adapter kind {kind!r}; set llm.kind to 'mock' or 'anthropic'")
