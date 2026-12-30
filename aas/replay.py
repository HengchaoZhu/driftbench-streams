"""Offline, time-aligned replay of the two UCI regression streams."""
from __future__ import annotations

import argparse
import csv
import warnings
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from aas.conformal import ACI
from aas.control import ActionValidator, ControlledModel, RuleController, ValidatorConfig
from aas.data.real import BIKE_FEATURES, _assemble, _finish
from aas.data.synthetic import Stream
from aas.engine import run_stream
from aas.experiments import build_method
from aas.metrics import summarize
from aas.models import AdaptiveModel, DriftRefit, TreeModel, build_library
from aas.scaling import HistoryScale

# Use local sensors only. Exclude interpolated weather, lights and random columns.
SENSORS = [col for i in range(1, 10) for col in (f"T{i}", f"RH_{i}")]
PERIOD = {"bike": 24, "energy": 6}
METHODS = ("last", "B0_frozen", "B1_rolling", "B2_rls", "B3_drift_refit", "tree",
           "B4_hedge", "C_keep", "B5_rule", "B5_budget200", "B3_keep500",
           "B3_ridge", "B5_fallback", "B5_keep500", "B5_both")


class BudgetFallback(ControlledModel):
    """Experimental output policy. Use the existing Hedge weights after the last action."""

    def predict(self, x):
        if self.budget == 0:
            self.ensemble_mode = True
        return super().predict(x)


class LastRevealed(AdaptiveModel):
    """The engine reveals labels only after prediction, including at delay zero."""

    def __init__(self):
        super().__init__()
        self.last = 0.0

    def predict(self, x):
        return self.last

    def _observe(self, x, y):
        self.last = y


def read_series(dataset, path):
    columns, target = (BIKE_FEATURES, "cnt") if dataset == "bike" else (SENSORS, "Appliances")
    clock = ["dteday", "hr"] if dataset == "bike" else ["date"]
    times, values = [], []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        names = rows.fieldnames or ()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate column names")
        missing = set(columns + clock + [target]).difference(names)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"Wrong field count at line {rows.line_num}")
            if dataset == "bike":
                stamp = datetime.fromisoformat(row["dteday"]).replace(hour=int(row["hr"]))
                if float(row["workingday"]) not in (0, 1):
                    raise ValueError("Invalid workingday flag")
            else:
                stamp = datetime.fromisoformat(row["date"])
            if times and stamp <= times[-1]:
                raise ValueError(f"Timestamps must increase strictly at line {rows.line_num}")
            times.append(stamp)
            values.append([float(row[k]) for k in columns + [target]])
    data = np.asarray(values)
    if not times or not np.isfinite(data).all():
        raise ValueError("Expected nonempty, finite observations")
    return times, data[:, :-1], data[:, -1]


def aligned_stream(dataset, features, y, delay, warmup, *, calibration_rows=0):
    """Align both delays. Keep raw targets so evaluate can report input units."""
    period = PERIOD[dataset]
    if calibration_rows != 0 and calibration_rows < 2:
        raise ValueError("Use zero or at least two calibration rows")
    if delay not in (0, period) or warmup <= period or len(y) < 2 * period + warmup + 8:
        raise ValueError("Invalid delay or insufficient rows for warm-up and eight evaluation blocks")
    x, target = _assemble(features, y, [1, period], delay)
    start = 2 * period  # largest delay plus largest lag
    if not calibration_rows:
        return _finish(x[start:], target[start:], dataset, delay, warmup)

    # At the first warm-up prediction even the slowest feedback stream must
    # have received the last calibration label. Skip the same gap at delay zero.
    stop = start + calibration_rows
    first = stop + period
    if len(target) < first + warmup + 8:
        raise ValueError("Insufficient rows for calibration, feedback gap, warm-up and eight evaluation blocks")
    scale = HistoryScale.fit(x[start:stop], target[start:stop])
    X = scale.transform_features(x[first:])
    return Stream(X=X, y=target[first:], name=dataset, delay=delay, warmup=warmup,
                  regime=np.zeros(len(X), dtype=int), change_points=[],
                  meta={"n": len(X), "d": X.shape[1], "calibration_rows": calibration_rows,
                        "target_scale": scale.target_scale})


def evaluate(stream, method):
    if method == "last":
        model = LastRevealed()
    elif method == "tree":
        model = TreeModel()
    elif method == "B3_ridge":
        model = DriftRefit(kind="ridge")
    elif method in ("B5_fallback", "B5_keep500", "B5_both"):
        library = build_library(stream.d, stream.warmup)
        if method in ("B5_keep500", "B5_both"):
            library["drift_refit"] = build_method("B3_keep500", stream, {}, seed=0)
        model_type = ControlledModel if method == "B5_keep500" else BudgetFallback
        model = model_type(library, RuleController(), ActionValidator(ValidatorConfig()), initial="drift_refit")
    else:
        cfg = {"controller": {"initial": "drift_refit"}}
        if method == "B5_budget200":
            cfg["validator"] = {"update_budget": 200}
            method = "B5_rule"
        model = build_method(method, stream, cfg, seed=0)
    scale = stream.meta.get("target_scale", 1.0)
    training = replace(stream, y=stream.y / scale) if scale != 1.0 else stream
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as events:
        warnings.simplefilter("always", ConvergenceWarning)
        log = run_stream(training, model, ACI())
    if scale != 1.0:
        # Restore before scoring so intervals, paired B3 errors and block MAEs
        # all use the same original units, including predictions awaiting labels.
        log.y = stream.y.copy()
        log.yhat *= scale
        log.lo *= scale
        log.hi *= scale
        if log.b3_predictions is not None:
            log.b3_predictions *= scale
    log.extra["convergence_warnings"] = sum(issubclass(e.category, ConvergenceWarning) for e in events)
    for event in events:
        if not issubclass(event.category, ConvergenceWarning):
            warnings.warn(event.message, event.category)
    return log


def score(stream, method, log):
    start = stream.warmup
    m = summarize(log, start, [])
    error = log.yhat[start:] - log.y[start:]
    if not np.isfinite(error).all():
        raise ValueError(f"Nonfinite errors for {method}")
    # Match summarize's scoring mask. ACI may still be calibrating at the end of a short run.
    n_intervals = int(np.count_nonzero(np.isfinite(log.lo[start:])))
    if n_intervals == 0:
        m.update(coverage=None, interval_width=None, interval_score=None)
    stats = {k: m[k] for k in ("mae", "rmse", "preq_mse", "coverage", "interval_width",
                                "interval_score", "n_refits", "actions", "switches", "cpu_time")}
    # A fixed schema also covers runs where the first method has no drift candidate.
    for key in ("b3_n_alarms", "b3_n_revealed", "b3_n_changed", "b3_emitted_mse", "b3_recomputed_mse"):
        stats[key] = m.get(key)
    hist = log.extra.get("history", [])
    executed = [h for h in hist if h["executed"] != "keep"]
    exhausted = log.extra.get("remaining_budget") == 0 and bool(executed)
    return {
        "dataset": stream.name, "delay": stream.delay, "method": method, "n": len(error), **stats,
        "n_intervals": n_intervals,
        "budget_rejections": sum(h["rejected"] == "budget exhausted" for h in hist),
        "budget_spent_at": executed[-1]["t"] if exhausted else None,
        "convergence_warnings": log.extra["convergence_warnings"],
        **{f"mae_block_{i}": float(np.mean(np.abs(b))) for i, b in enumerate(np.array_split(error, 8), 1)},
    }


def calendar_stream(stream, features):
    """Add a fixed hour-by-working-day interaction to Bike Sharing."""
    raw = features[-stream.T:]
    codes = raw[:, BIKE_FEATURES.index("hr")] + 24 * raw[:, BIKE_FEATURES.index("workingday")]
    return replace(stream, X=np.column_stack([stream.X, np.eye(48)[codes.astype(int)]]))


def replay(dataset, path, warmup=1000, methods=None, *, calibration_rows=0):
    if methods is None:
        methods = METHODS + (("B1_clock",) if dataset == "bike" else ())
    if len(set(methods)) != len(methods):
        raise ValueError("Each method must appear only once")
    if dataset != "bike" and "B1_clock" in methods:
        raise ValueError("B1_clock requires the bike dataset")
    times, features, y = read_series(dataset, path)
    period = PERIOD[dataset]
    cadence = timedelta(minutes=60 if dataset == "bike" else 10)
    gaps = sum(b - a != cadence for a, b in zip(times, times[1:]))
    for delay in (0, period):
        stream = aligned_stream(dataset, features, y, delay, warmup, calibration_rows=calibration_rows)
        for method in methods:
            if method == "B1_clock":
                log = evaluate(calendar_stream(stream, features), "B1_rolling")
            else:
                log = evaluate(stream, method)
            row = score(stream, method, log)
            if calibration_rows:
                row["calibration_rows"] = calibration_rows
            yield {**row, "first": times[len(times) - stream.T + warmup].isoformat(),
                   "last": times[-1].isoformat(), "cadence_breaks": gaps}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=PERIOD)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--calibration-rows", type=int, default=0,
                        help="Reserve a historical prefix to scale features and targets before warm-up")
    parser.add_argument("--methods", nargs="+", choices=METHODS + ("B1_clock", "B4_light", "mean50"))
    args = parser.parse_args(argv)
    if args.csv.resolve() == args.out.resolve():
        parser.error("Choose an output file distinct from the input CSV")
    try:
        rows = list(replay(args.dataset, args.csv, args.warmup, args.methods,
                           calibration_rows=args.calibration_rows))
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} runs on {rows[0]['n']} aligned observations per run")


if __name__ == "__main__":
    main()
