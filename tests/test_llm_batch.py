"""LLM arm plumbing: batched decisions, failure handling, journal resume and the request sent to the API.
Everything runs on mock adapters or a fake client; no network."""
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from aas.control import ActionValidator, ControlledModel, ControllerState, ValidatorConfig
from aas.data.synthetic import make_stream
from aas.engine import run_stream
from aas.experiments import run_grid, run_one
from aas.llm import (ACTION_SCHEMA, PROMPT_HASH, SYSTEM_PROMPT, BatchBroker, FatalLLMError, LLMController, MockAdapter,
                     render_state, rule_like_policy)
from aas.models import build_library

KEEP = {"action": "keep", "target_model": None, "requested_window": None, "reason": "ok"}


def _run(seed, adapter, trace=None, resume=False):
    s = make_stream("S1", d=5, T=1200, seed=seed)
    ctrl = LLMController(adapter, trace_path=trace, resume=resume)
    cm = ControlledModel(build_library(5, 200), ctrl, ActionValidator(ValidatorConfig()), decision_interval=100)
    return run_stream(s, cm), ctrl


def test_render_state_is_compact_and_finite():
    st = ControllerState(t=300, n_labeled=300, recent_rmse=1.23456789, baseline_rmse=float("nan"), drift_score=1.0,
                         drift_alarm=False, coverage_90=None, active_model="drift_refit", candidate_models=["a", "b"],
                         candidate_recent_rmse={"a": 1.000049, "b": 2.0}, remaining_update_budget=20, steps_since_last_switch=300,
                         history=[{"t": 200, "proposed": "keep", "target": None, "executed": "keep", "rejected": None, "reason": "long text"}])
    text = render_state(st)
    d = json.loads(text)
    assert " " not in text and "NaN" not in text and "long text" not in text
    assert d["recent_rmse"] == 1.2346 and d["baseline_rmse"] is None and d["candidate_recent_rmse"]["a"] == 1.0
    assert d["history"] == [{"t": 200, "proposed": "keep", "target": None, "executed": "keep", "rejected": None}]


def test_broker_batches_rounds_and_matches_sequential_runs():
    seeds = [0, 1, 2, 3]
    sequential = [_run(seed, MockAdapter(rule_like_policy)) for seed in seeds]
    adapter = MockAdapter(rule_like_policy)
    broker = BatchBroker(adapter, len(seeds))
    out = {}

    def work(seed):
        broker.stream_start()
        try:
            out[seed] = _run(seed, broker)
        finally:
            broker.stream_done()

    threads = [threading.Thread(target=work, args=(seed,)) for seed in seeds]
    for th in threads:
        th.start()
    broker.serve()
    for th in threads:
        th.join()
    calls = [ctrl.n_calls for _, ctrl in sequential]
    assert sum(adapter.batch_sizes) == sum(calls) and len(adapter.batch_sizes) == max(calls)  # one batch per round
    assert adapter.batch_sizes[0] == len(seeds)
    for seed, (log, ctrl) in zip(seeds, sequential):
        assert np.array_equal(out[seed][0].yhat, log.yhat) and out[seed][1].n_calls == ctrl.n_calls


def test_run_grid_batched_equals_unbatched(tmp_path):
    cfg = {"T": 900, "warmup": 200, "scenarios": ["S1"], "dims": [5], "delays": [0, 5], "seeds": 1, "methods": ["B5_rule", "A1_llm"],
           "validator": {"update_budget": 10, "cooldown": 50}, "controller": {"initial": "drift_refit"}, "llm": {"kind": "mock"}}
    a = run_grid(cfg, tmp_path / "a", progress=False)
    b = run_grid({**cfg, "llm": {"kind": "mock", "batch": True}}, tmp_path / "b", progress=False)
    key = lambda r: (r["method"], r["delay"], r["seed"])
    assert len(a) == len(b) == 4
    assert {key(r): (r["preq_mse"], r["actions"], r["llm_calls"]) for r in a} == {key(r): (r["preq_mse"], r["actions"], r["llm_calls"]) for r in b}
    assert len(list((tmp_path / "b").glob("llm_trace_A1_llm_S1_*.jsonl"))) == 2  # one journal per LLM stream, method in the name


class _Fails:
    def __init__(self, exc, every=1):
        self.exc, self.every, self.n = exc, every, 0

    def complete(self, system, user, schema):
        self.n += 1
        if self.n % self.every == 0:
            raise self.exc
        return dict(KEEP), {"input": 10, "output": 5, "cache_read": 100, "cache_write": 0}


def test_fatal_error_aborts_instead_of_keeping():
    with pytest.raises(FatalLLMError):
        _run(0, _Fails(FatalLLMError("credit balance is too low")))


def test_failed_batch_stops_every_stream():
    class Broken:
        def complete_batch(self, requests):
            raise ConnectionError("down")

    broker = BatchBroker(Broken(), 2)
    errors = []

    def work(seed):
        broker.stream_start()
        try:
            _run(seed, broker)
        except FatalLLMError as e:
            errors.append(e)
        finally:
            broker.stream_done()

    threads = [threading.Thread(target=work, args=(seed,)) for seed in (0, 1)]
    for th in threads:
        th.start()
    broker.serve()
    for th in threads:
        th.join()
    assert len(errors) == 2


def test_transient_error_is_a_counted_keep_and_too_many_abort_the_run():
    log, ctrl = _run(0, _Fails(TimeoutError("slow"), every=4))
    assert ctrl.n_errors == ctrl.n_calls // 4 > 0 and log.extra["llm_errors"] == ctrl.n_errors
    assert ctrl.n_cached_tokens == 100 * (ctrl.n_calls - ctrl.n_errors) and ctrl.n_tokens == 115 * (ctrl.n_calls - ctrl.n_errors)
    s = make_stream("S1", d=5, T=1200, seed=0)
    with pytest.raises(RuntimeError, match="LLM calls failed"):
        run_one("A1_llm", s, {"llm": {"kind": "mock"}}, 0, adapter=_Fails(TimeoutError("slow"), every=4))


def test_resume_replays_the_journal_without_calling_the_api(tmp_path):
    trace = tmp_path / "trace.jsonl"
    first, ctrl = _run(0, MockAdapter(rule_like_policy), trace)
    lines = trace.read_text().splitlines()
    assert len(lines) == ctrl.n_calls and json.loads(lines[0])["prompt_hash"] == PROMPT_HASH

    class NeverCalled:
        tag = "mock"  # same adapter identity as the journal

        def complete(self, *a):
            raise FatalLLMError("the journal should have answered")

    again, _ = _run(0, NeverCalled(), trace, resume=True)
    assert np.array_equal(again.yhat, first.yhat) and trace.read_text().splitlines() == lines

    trace.write_text("\n".join(lines[:3]) + "\n")  # interrupted after three decisions
    adapter = MockAdapter(rule_like_policy)
    resumed, _ = _run(0, adapter, trace, resume=True)
    assert len(adapter.calls) == len(lines) - 3 and np.array_equal(resumed.yhat, first.yhat)
    assert trace.read_text().splitlines() == lines

    other = MockAdapter(rule_like_policy)
    other.tag = "anthropic:another-model:low"  # answers of one model are never replayed as another's
    _run(0, other, trace, resume=True)
    assert len(other.calls) == len(lines) and json.loads(trace.read_text().splitlines()[0])["adapter"] == other.tag

    fresh = MockAdapter(rule_like_policy)
    _run(0, fresh, trace)  # without resume the journal is started afresh, not appended to
    assert len(fresh.calls) == len(lines) and len(trace.read_text().splitlines()) == len(lines)


def _message(text, stop_reason="end_turn"):
    usage = SimpleNamespace(input_tokens=200, output_tokens=40, cache_read_input_tokens=800, cache_creation_input_tokens=0)
    return SimpleNamespace(stop_reason=stop_reason, usage=usage, content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)])


def test_anthropic_request_shape_and_batch_mapping(monkeypatch):
    monkeypatch.setenv("AAS_ANTHROPIC_API_KEY", "test-only")
    pytest.importorskip("anthropic")
    from aas.llm import AnthropicAdapter

    sync, batch = AnthropicAdapter(), AnthropicAdapter(batch=True, poll_seconds=0)
    req = sync._request(SYSTEM_PROMPT, "{}", ACTION_SCHEMA)
    assert req["model"] == "claude-opus-5-5" and req["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": ACTION_SCHEMA}}
    assert req["system"] == [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
    assert batch._request(SYSTEM_PROMPT, "{}", ACTION_SCHEMA)["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "thinking" not in req and "temperature" not in req and "fallbacks" not in req

    out, usage = sync._parse(_message(json.dumps(KEEP)))
    assert out == KEEP and usage == {"input": 200, "output": 40, "cache_read": 800, "cache_write": 0}
    from aas.llm import REFUSAL

    refused = sync._parse(_message("", stop_reason="refusal"))[0]
    assert refused["action"] == "keep" and refused["reason"] == REFUSAL

    class FakeBatches:
        def create(self, requests):
            self.requests = requests
            self.polls = 0
            return SimpleNamespace(id="batch_1")

        def retrieve(self, batch_id):
            self.polls += 1
            return SimpleNamespace(processing_status="ended" if self.polls > 1 else "in_progress")

        def results(self, batch_id):  # out of order, one expired
            ok = lambda i, action: SimpleNamespace(custom_id=f"r{i}", result=SimpleNamespace(type="succeeded", message=_message(json.dumps({**KEEP, "action": action}))))
            yield ok(2, "update")
            yield SimpleNamespace(custom_id="r1", result=SimpleNamespace(type="expired"))
            yield ok(0, "keep")

    fake = FakeBatches()
    batch.client = SimpleNamespace(messages=SimpleNamespace(batches=fake))
    outs = batch.complete_batch([(SYSTEM_PROMPT, f'{{"i":{i}}}', ACTION_SCHEMA) for i in range(3)])
    assert [r["custom_id"] for r in fake.requests] == ["r0", "r1", "r2"] and fake.requests[2]["params"]["messages"][0]["content"] == '{"i":2}'
    assert outs[0][0]["action"] == "keep" and outs[2][0]["action"] == "update" and isinstance(outs[1], RuntimeError)

    def invalid(batch_id):
        yield SimpleNamespace(custom_id="r0", result=SimpleNamespace(type="errored", error=SimpleNamespace(type="invalid_request", message="bad schema")))

    fake.results = invalid
    with pytest.raises(FatalLLMError):
        batch.complete_batch([(SYSTEM_PROMPT, "{}", ACTION_SCHEMA)])


def test_prompt_is_long_enough_to_cache():
    # the smallest cacheable prefix on the benchmark model is 512 tokens; ~4 characters per token leaves a margin
    assert len(SYSTEM_PROMPT) > 2800
