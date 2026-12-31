"""Experiment grid, paired comparisons and report generation.

Usage:  python -m aas.experiments run --config configs/smoke.yaml --out results/smoke
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, InvalidOperation
from itertools import product

from threadpoolctl import threadpool_limits
import json
import math
import warnings
from pathlib import Path

import numpy as np
import yaml

from aas.conformal import ACI
from aas.control import (ActionValidator, ControlledModel, GreedyController, KeepController, OracleController,
                         RandomController, RuleController, ValidatorConfig)
from aas.data.synthetic import Stream, make_stream
from aas.engine import RunLog, run_stream
from aas.llm import PROMPT_HASH, BatchBroker, LLMController, make_adapter
from aas.metrics import summarize
from aas.models import (DriftRefit, FrozenLinear, HedgeEnsemble, OnlineRLS, RollingLinear,
                        RollingMean, build_library, linear_members)

# Pre-registered reference pool for paired comparisons: the non-controlled baselines only.
# B5 is evaluated against this pool.
BASELINE_POOL = ["B0_frozen", "B1_rolling", "B2_rls", "B3_drift_refit", "B4_hedge"]

METHODS = {
    "mean50": "Mean of the last 50 revealed labels",
    "B0_frozen": "Frozen ridge fitted on warmup",
    "B1_rolling": "Rolling-window LASSO",
    "B2_rls": "Online RLS with forgetting",
    "B3_drift_refit": "ADWIN-triggered refit",
    "B3_keep500": "ADWIN-triggered refit with the entire 500-label rolling buffer",
    "B4_light": "Hedge / fixed-share over B1 rolling regression and B2 online RLS",
    "B4_hedge": "Hedge / fixed-share over the candidate library",
    "B5_rule": "Rule-based controller (G1: guardrails on)",
    "A1_llm": "LLM controller with guardrails (G3)",
    "A1_llm_noguard": "LLM controller without guardrails (G2)",
    "C_keep": "Controlled model that never acts (initial member + shadow cost)",
    "C_random": "Random controller",
    "C_greedy": "Greedy best-recent-candidate controller",
    "ORACLE": "Change-point timing oracle on the initial model (synthetic only; bounds detection delay, not model choice)",
}


LLM_METHODS = ("A1_llm", "A1_llm_noguard")


def build_method(name: str, stream: Stream, cfg: dict, seed: int, out_dir: Path | None = None, adapter=None):
    d, warmup = stream.d, stream.warmup
    kind = cfg.get("linear_kind", "lasso")
    if name == "mean50":
        return RollingMean(window=50)
    if name == "B0_frozen":
        # fit once on the labels revealed during the warm-up period [0, warmup): under label delay these are
        # the first warmup - delay labels, so the model is fitted before the evaluation window starts
        return FrozenLinear(warmup=warmup - stream.delay, kind="ridge", alpha=1.0)
    if name == "B1_rolling":
        return RollingLinear(window=500, refit_every=50, kind=kind, alpha=0.05)
    if name == "B2_rls":
        return OnlineRLS(d=d)
    if name in ("B3_drift_refit", "B3_keep500"):
        keep = 50 if name == "B3_drift_refit" else None
        return DriftRefit(window=500, refit_every=50, keep_after_alarm=keep, kind=kind, alpha=0.05)
    if name in ("B4_hedge", "B4_light"):
        members = linear_members(d, kind) if name == "B4_light" else build_library(d, warmup, kind)
        return HedgeEnsemble(members, eta=0.1, share=0.01)
    vcfg = ValidatorConfig(**cfg.get("validator", {}))
    ctrl_cfg = cfg.get("controller", {})
    if name == "B5_rule":
        ctrl = RuleController()
    elif name == "C_keep":
        ctrl = KeepController()
    elif name == "C_random":
        ctrl = RandomController(seed=seed)
    elif name == "C_greedy":
        ctrl = GreedyController()
    elif name == "ORACLE":
        ctrl = OracleController(stream.change_points, stream.delay, ctrl_cfg.get("decision_interval", 100))
    elif name in LLM_METHODS:
        if "llm" not in cfg:
            raise ValueError(f"{name} needs an `llm` block in the config (kind: mock or anthropic)")
        llm_cfg = cfg["llm"]
        trace = out_dir / f"llm_trace_{name}_{stream.name}_d{d}_delay{stream.delay}_s{seed}.jsonl" if out_dir else None
        ctrl = LLMController(adapter or make_adapter(llm_cfg), trace_path=trace, resume=bool(llm_cfg.get("resume", False)))
        if name == "A1_llm_noguard":
            vcfg = vcfg.model_copy(update={"enabled": False})
    else:
        raise ValueError(f"unknown method {name}")
    return ControlledModel(build_library(d, warmup, kind), ctrl, ActionValidator(vcfg),
                           initial=ctrl_cfg.get("initial", "rolling_lasso"),
                           decision_interval=ctrl_cfg.get("decision_interval", 100),
                           recent_window=ctrl_cfg.get("recent_window", 100))


def run_one(method: str, stream: Stream, cfg: dict, seed: int, out_dir: Path | None = None, adapter=None) -> tuple[dict, RunLog]:
    model = build_method(method, stream, cfg, seed, out_dir, adapter)
    aci = ACI(alpha=cfg.get("aci", {}).get("alpha", 0.1), gamma=cfg.get("aci", {}).get("gamma", 0.01))
    log = run_stream(stream, model, aci)
    errors, calls = log.extra.get("llm_errors", 0), log.extra.get("llm_calls", 0)
    if errors > cfg.get("llm", {}).get("max_error_rate", 0.05) * max(calls, 1):  # keep-fallbacks are not LLM decisions
        raise RuntimeError(f"{method} {stream.name} d={stream.d} delay={stream.delay} seed={seed}: "
                           f"{errors} of {calls} LLM calls failed; no row written")
    t0 = max(stream.warmup, int(cfg.get("test_start", 0)))  # evaluation never includes the warmup/development period
    m = summarize(log, t0, stream.change_points, alpha=aci.alpha)
    m.update({"method": method, "scenario": stream.name, "d": stream.d, "delay": stream.delay, "seed": seed, "eval_start": t0})
    if method in LLM_METHODS:  # which model and prompt produced the row
        m.update({"llm_adapter": model.controller.adapter_tag, "llm_prompt": PROMPT_HASH})
    if out_dir is not None and "history" in log.extra:  # immutable action audit trail for every controlled run
        with open(out_dir / f"actions_{method}_{stream.name}_d{stream.d}_delay{stream.delay}_s{seed}.jsonl", "w") as f:
            for h in log.extra["history"]:
                f.write(json.dumps(h) + "\n")
    return m, log


def _job(args):
    scen, d, delay, seed, method, cfg, out_dir, keep_curve = args
    with threadpool_limits(limits=1):  # one BLAS/OpenMP thread per job; parallelism comes from processes
        return _job_inner(scen, d, delay, seed, method, cfg, out_dir, keep_curve)


def _job_inner(scen, d, delay, seed, method, cfg, out_dir, keep_curve, adapter=None):
    stream = make_stream(scen, d=d, T=cfg.get("T", 6000), seed=seed, delay=delay, warmup=cfg.get("warmup", 500))
    m, log = run_one(method, stream, cfg, seed, out_dir, adapter)
    curve = ((log.y - log.yhat) ** 2).tolist() if keep_curve else None
    return m, curve


def _batched_jobs(jobs):
    """Run LLM jobs as threads of one process that share a BatchBroker: every round of decisions, across all
    streams of this process, goes to the API as one batch. Returns the (metrics, curve) pairs in job order."""
    cfg = jobs[0][5]
    with threadpool_limits(limits=1):
        broker = BatchBroker(make_adapter(cfg["llm"]), len(jobs))
        out: list = [None] * len(jobs)
        failures: list[BaseException] = []

        def work(i, job):
            broker.stream_start()
            try:
                out[i] = _job_inner(*job, adapter=broker)
            except BaseException as e:  # reported after every thread has stopped
                failures.append(e)
            finally:
                broker.stream_done()

        threads = [threading.Thread(target=work, args=(i, job), daemon=True) for i, job in enumerate(jobs)]
        for th in threads:
            th.start()
        broker.serve()
        for th in threads:
            th.join()
        if failures:
            raise failures[0]
        return out


def _git_commit() -> str:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def run_grid(cfg: dict, out_dir: Path, progress: bool = True, workers: int = 1) -> list[dict]:
    """Run every (scenario, d, delay, seed, method) combination; jobs are independent and run in `workers` processes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config_used.yaml", "w") as f:  # provenance: effective config + code version
        yaml.safe_dump({**cfg, "git_commit": _git_commit(), "workers": workers}, f, sort_keys=False)
    seeds = list(range(cfg.get("seed_start", 0), cfg.get("seed_start", 0) + cfg["seeds"]))
    jobs = []
    for scen in cfg["scenarios"]:
        for d in cfg["dims"]:
            for delay in cfg["delays"]:
                for seed in seeds:
                    for method in cfg["methods"]:
                        keep_curve = seed == seeds[0] and d == cfg["dims"][0] and delay == cfg["delays"][0]
                        jobs.append((scen, d, delay, seed, method, cfg, out_dir, keep_curve))
    rows: list[dict] = []
    curves: dict[str, dict] = {}

    def _collect(m, curve):
        rows.append(m)
        if curve is not None:
            curves.setdefault(m["scenario"], {})[m["method"]] = curve
        if progress:
            print(f"[{len(rows)}/{len(jobs)}] {m['scenario']} d={m['d']} delay={m['delay']} seed={m['seed']} {m['method']:16s} "
                  f"mse={m['preq_mse']:.3f} cov={m.get('coverage', float('nan')):.3f} actions={m['actions']} {m['wall_time']:.1f}s", flush=True)

    batch_llm = bool(cfg.get("llm", {}).get("batch"))
    batched = [j for j in jobs if batch_llm and j[4] in LLM_METHODS]
    jobs_single = [j for j in jobs if not (batch_llm and j[4] in LLM_METHODS)]
    chunks = [c for c in (batched[i::max(workers, 1)] for i in range(max(workers, 1))) if c]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for m, curve in ex.map(_job, jobs_single, chunksize=1):
                _collect(m, curve)
            for results in ex.map(_batched_jobs, chunks):
                for m, curve in results:
                    _collect(m, curve)
    else:
        for j in jobs_single:
            _collect(*_job(j))
        for c in chunks:
            for m, curve in _batched_jobs(c):
                _collect(m, curve)
    rows.sort(key=lambda r: (r["scenario"], r["d"], r["delay"], r["seed"], cfg["methods"].index(r["method"])))
    with open(out_dir / "results.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "curves.json", "w") as f:
        json.dump(curves, f)
    return rows


def _result_integer(value: str | None) -> int:
    """Read integer-valued CSV fields without rounding distinct seeds together."""
    if not value or "_" in value:
        raise ValueError
    number = Decimal(value)
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError
    # Bound exponent expansion before constructing an integer for CSV output.
    limit = sys.get_int_max_str_digits() or sys.int_info.default_max_str_digits
    if number and number.adjusted() >= limit:
        raise ValueError
    return int(number)


def load_results(paths: list[str | Path]) -> list[dict]:
    """Read one or more results.csv files written by run_grid back into typed rows.

    If the same (method, scenario, d, delay, seed) appears in several files, the row from the file listed
    last wins, so a re-run slice (e.g. after a numerical fix) can override an earlier one.
    """
    required = {"method", "scenario", "d", "delay", "seed", "preq_mse"}
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            reader = csv.DictReader(f)
            missing = required.difference(reader.fieldnames or ())
            for r in reader:
                # Header-only slices are harmless when another slice has data.
                if missing:
                    raise ValueError(f"{Path(p).name}: missing required columns: {', '.join(sorted(missing))}")
                row = {}
                for k, v in r.items():
                    if k in ("method", "scenario", "llm_adapter", "llm_prompt"):
                        row[k] = v or ""
                    elif k in ("d", "delay", "seed", "eval_start"):
                        try:
                            row[k] = _result_integer(v)
                        except (InvalidOperation, ValueError) as exc:
                            raise ValueError(f"{Path(p).name}:{reader.line_num}: invalid integer for {k}") from exc
                    else:
                        row[k] = float(v) if v not in ("", None) else float("nan")
                rows.append(row)
    seen: dict[tuple, dict] = {}
    for row in rows:
        seen[(row["method"], row["scenario"], row["d"], row["delay"], row["seed"])] = row
    return list(seen.values())


# ---------------- analysis ----------------
def t_ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    from scipy import stats

    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return float(x.mean()), float("nan"), float("nan")
    se = x.std(ddof=1) / math.sqrt(n)
    q = stats.t.ppf(0.5 + level / 2, n - 1)
    return float(x.mean()), float(x.mean() - q * se), float(x.mean() + q * se)


def paired_comparison(rows: list[dict], treatment: str, reference: str, metric: str = "preq_mse") -> list[dict]:
    """Compare finite observations matched by scenario, dimension, delay and seed."""
    by = {}
    for r in rows:
        by.setdefault((r["scenario"], r["d"], r["delay"]), {}).setdefault(r["method"], {})[r["seed"]] = r[metric]
    out = []
    for (scen, d, delay), ms in sorted(by.items()):
        if treatment not in ms or reference not in ms:
            continue
        shared = ms[treatment].keys() & ms[reference].keys()
        seeds = sorted(s for s in shared if math.isfinite(ms[treatment][s]) and math.isfinite(ms[reference][s]))
        if not seeds:
            continue
        a = np.array([ms[treatment][s] for s in seeds])
        b = np.array([ms[reference][s] for s in seeds])
        # Keep the same seeds for both estimates. Even one zero reference
        # makes the mean of per-seed relative improvements undefined.
        if np.any(b == 0):
            m_rel = lo_rel = hi_rel = float("nan")
        else:
            m_rel, lo_rel, hi_rel = t_ci((b - a) / b)
        m_abs, lo_abs, hi_abs = t_ci(b - a)
        out.append({"scenario": scen, "d": d, "delay": delay, "n": len(seeds), "treatment": treatment, "reference": reference,
                    "rel_improvement": m_rel, "rel_lo": lo_rel, "rel_hi": hi_rel,
                    "abs_improvement": m_abs, "abs_lo": lo_abs, "abs_hi": hi_abs,
                    "wins": int((a < b).sum())})
    return out


def aggregate(rows: list[dict], metric: str) -> dict:
    agg = {}
    for r in rows:
        agg.setdefault((r["scenario"], r["d"], r["delay"], r["method"]), []).append(r.get(metric, float("nan")))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-nan cells are reported as "—"
        return {k: (float(np.nanmean(v)), float(np.nanstd(v)), int(np.sum(~np.isnan(v)))) for k, v in agg.items()}


def _completeness(rows: list[dict], cfg: dict) -> str:
    """Check seed identities against the requested grid, even for entirely absent cells."""
    methods = cfg["methods"]
    expected = cfg.get("methods_expected", methods)
    cells = set(product(cfg["scenarios"], cfg["dims"], cfg["delays"]))
    start = cfg.get("seed_start", 0)
    seeds = set(range(start, start + cfg["seeds"]))
    observed = {}
    for r in rows:
        cell = (r["scenario"], r["d"], r["delay"])
        valid = observed.setdefault((cell, r["method"]), set())
        if math.isfinite(r["preq_mse"]):
            valid.add(r["seed"])

    gaps = [f"`{m}` is missing" for m in expected if m not in methods]
    gaps += [f"unexpected method `{m}`" for m in methods if m not in expected]
    for cell, method in sorted(observed):
        if cell not in cells:
            gaps.append(f"`{method}` unexpected cell {cell}")
    for method, cell in product(methods, sorted(cells)):
        actual = observed.get((cell, method), set())
        if actual == seeds:
            continue
        scen, d, delay = cell
        gap = f"`{method}` {scen} d={d} delay={delay}: {len(actual & seeds)} of {len(seeds)} seeds"
        if seeds - actual:
            gap += f", missing seeds {sorted(seeds - actual)}"
        if actual - seeds:
            gap += f", unexpected seeds {sorted(actual - seeds)}"
        gaps.append(gap)
    if gaps:
        return f"**INCOMPLETE ({len(gaps)} gaps):** " + "; ".join(gaps[:40]) + (" ..." if len(gaps) > 40 else "")
    return f"All {len(methods)} methods have {len(seeds)} seeds in each of the {len(cells)} cells."


def _paired_interval(estimate: float, lo: float, hi: float) -> str:
    if not math.isfinite(estimate):
        return "—"
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return f"{estimate:+.3f}"
    return f"{estimate:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def write_report(rows: list[dict], cfg: dict, out_dir: Path) -> Path:
    methods = cfg["methods"]
    lines = ["# Benchmark report", "", f"Config: `{json.dumps({k: v for k, v in cfg.items() if k != 'llm'})}`", ""]
    lines += [f"LLM adapter: `{cfg.get('llm', 'none')}`", ""]
    lines += ["## Completeness", "", _completeness(rows, cfg), ""]
    for metric in ("preq_mse", "coverage", "rolling_coverage_min", "interval_width", "interval_score", "recovery_time", "switches", "actions", "false_actions", "invalid_actions", "wall_time", "cpu_time", "llm_calls", "llm_errors", "llm_refusals"):
        agg = aggregate(rows, metric)
        if all(np.isnan(v[0]) for v in agg.values()):
            continue
        note = "; n = runs in which at least one change point recovered" if metric == "recovery_time" else ""
        lines += [f"## {metric} (mean ± sd over seeds{note})", "", "| scenario | d | delay | " + " | ".join(methods) + " |",
                  "|---|---|---|" + "---|" * len(methods)]
        keys = sorted({(k[0], k[1], k[2]) for k in agg})
        for scen, d, delay in keys:
            cells = []
            for m in methods:
                v = agg.get((scen, d, delay, m))
                n = f" (n={v[2]})" if metric == "recovery_time" and v is not None else ""
                cells.append("—" if v is None or np.isnan(v[0]) else f"{v[0]:.3f} ± {v[1]:.3f}{n}")
            lines.append(f"| {scen} | {d} | {delay} | " + " | ".join(cells) + " |")
        lines.append("")
    reference = cfg.get("reference_method")
    if reference is None:  # pre-registered rule: strongest baseline in BASELINE_POOL = lowest mean preq_mse over the grid
        pool = [m for m in methods if m in BASELINE_POOL]
        means = {m: np.nanmean([r["preq_mse"] for r in rows if r["method"] == m]) for m in pool}
        reference = min(means, key=means.get) if means else methods[0]
    lines += [f"## Paired comparisons vs reference `{reference}` (metric: preq_mse, 95% t-CI over seeds)", "",
              "| treatment | scenario | d | delay | n | rel. improvement [CI] | abs. improvement [CI] | wins |", "|---|---|---|---|---|---|---|---|"]
    comps = []
    for m in methods:
        if m == reference:
            continue
        for c in paired_comparison(rows, m, reference):
            comps.append(c)
            lines.append(f"| {m} | {c['scenario']} | {c['d']} | {c['delay']} | {c['n']} | "
                         f"{_paired_interval(c['rel_improvement'], c['rel_lo'], c['rel_hi'])} | "
                         f"{_paired_interval(c['abs_improvement'], c['abs_lo'], c['abs_hi'])} | {c['wins']}/{c['n']} |")
    no_pairs = "Not available because no shared seeds have finite scores for both methods."
    if not comps and len(methods) > 1:
        lines += ["", no_pairs]
    # pre-registered contrasts beyond the single reference (H2/H3): [treatment, reference, metric]
    target = 1 - cfg.get("aci", {}).get("alpha", 0.1)
    for r in rows:
        r["coverage_gap"] = abs(r.get("coverage", float("nan")) - target)
    for treatment, ref, metric in cfg.get("contrasts", []):
        cs = paired_comparison(rows, treatment, ref, metric) if {treatment, ref} <= set(methods) else []
        lines += ["", f"## Contrast `{treatment}` vs `{ref}` on {metric} (reference minus treatment, positive = treatment better; 95% t-CI over seeds)", ""]
        if not cs:
            lines.append(no_pairs)
            continue
        better, worse = sum(c["abs_lo"] > 0 for c in cs), sum(c["abs_hi"] < 0 for c in cs)
        lines += [f"Cells with the CI excluding 0: {better} better, {worse} worse, {len(cs) - better - worse} undecided of {len(cs)}.", "",
                  "| scenario | d | delay | n | abs. improvement [CI] | wins |", "|---|---|---|---|---|---|"]
        for c in cs:
            comps.append({**c, "metric": metric})
            lines.append(f"| {c['scenario']} | {c['d']} | {c['delay']} | {c['n']} | "
                         f"{_paired_interval(c['abs_improvement'], c['abs_lo'], c['abs_hi'])} | {c['wins']}/{c['n']} |")
    # JSON has no NaN or infinity. Preserve finite estimates even when a bound is unavailable.
    paired_rows = [
        {key: None if isinstance(value, float) and not math.isfinite(value) else value
         for key, value in comparison.items()}
        for comparison in comps
    ]
    (out_dir / "paired.json").write_text(json.dumps(paired_rows, indent=1, allow_nan=False), encoding="utf-8")
    lines += ["", "## Ablation mapping", "", "| group | method | drift detection | dynamic modeling | AI controller | guardrails |", "|---|---|---|---|---|---|",
              "| G0 | B0_frozen | — | — | — | — |", "| G1 | B5_rule | ✓ | ✓ | — | ✓ |",
              "| G2 | A1_llm_noguard | ✓ | ✓ | ✓ | — |", "| G3 | A1_llm | ✓ | ✓ | ✓ | ✓ |",
              "| G4 | C_random | ✓ | ✓ | random actions | ✓ |", "| G5 | C_greedy | ✓ | ✓ | validation-greedy search | ✓ |", ""]
    p = out_dir / "report.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def plot_curves(out_dir: Path, window: int = 100) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from aas.metrics import rolling_mean

    curves = json.load(open(out_dir / "curves.json"))
    for scen, by_method in curves.items():
        fig, ax = plt.subplots(figsize=(9, 4))
        for m, sq in by_method.items():
            ax.plot(rolling_mean(np.array(sq), window), label=m, lw=1)
        ax.set_yscale("log")
        ax.set_title(f"{scen}: rolling prequential MSE (window {window}), seed 0")
        ax.set_xlabel("t")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(out_dir / f"curve_{scen}.png", dpi=120)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--no-plots", action="store_true")
    r.add_argument("--workers", type=int, default=1, help="parallel worker processes (jobs are independent)")
    r.add_argument("--scenarios", nargs="+", help="override cfg scenarios (slice of the grid)")
    r.add_argument("--dims", type=int, nargs="+", help="override cfg dims")
    r.add_argument("--delays", type=int, nargs="+", help="override cfg delays")
    r.add_argument("--methods", nargs="+", help="override cfg methods")
    r.add_argument("--seeds", type=int, help="override number of seeds")
    r.add_argument("--seed-start", type=int, help="override first seed")
    p = sub.add_parser("report", help="merge results.csv files (e.g. grid slices) into one report")
    p.add_argument("--config", required=True)
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    out = Path(a.out)
    if a.cmd == "report":
        try:
            rows = load_results(a.results)
        except ValueError as exc:
            p.error(str(exc))
        if not rows:
            p.error("no result rows found in the supplied CSV files")
        present = {r["method"] for r in rows}
        unknown = present.difference(METHODS)
        if unknown:
            p.error("unknown result methods: " + ", ".join(repr(m) for m in sorted(unknown)))
        cfg["methods_expected"] = cfg["methods"]
        cfg["methods"] = [m for m in METHODS if m in present]
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "results.csv", "w", newline="") as f:
            keys = sorted({k for r in rows for k in r})
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"report: {write_report(rows, cfg, out)} ({len(rows)} runs, {len(present)} methods)")
        return
    for key in ("scenarios", "dims", "delays", "methods", "seeds"):
        if getattr(a, key) is not None:
            cfg[key] = getattr(a, key)
    if a.seed_start is not None:
        cfg["seed_start"] = a.seed_start
    rows = run_grid(cfg, out, workers=a.workers)
    rep = write_report(rows, cfg, out)
    if not a.no_plots:
        plot_curves(out)
    print(f"report: {rep}")


if __name__ == "__main__":
    main()
