"""Real-data loaders are tested on *mock* CSVs only; no dataset content is read here."""
import csv

import numpy as np

from aas.data.real import BIKE_FEATURES, load_appliances, load_bike_sharing
from aas.data.synthetic import make_stream
from aas.engine import run_stream
from aas.experiments import build_method, paired_comparison, run_grid, write_report


def _write_bike(path, n=300, seed=0):
    rng = np.random.default_rng(seed)
    cols = ["instant", "dteday"] + BIKE_FEATURES + ["casual", "registered", "cnt"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(n):
            feats = rng.random(len(BIKE_FEATURES)).round(3)
            casual, registered = int(rng.integers(0, 50)), int(rng.integers(0, 300))
            w.writerow([i + 1, "2011-01-01", *feats, casual, registered, casual + registered])


def test_bike_loader_excludes_leaky_columns_and_lags_respect_delay(tmp_path):
    p = tmp_path / "hour.csv"
    _write_bike(p)
    s = load_bike_sharing(str(p), delay=3, warmup=50, lags=[1, 24])
    assert s.d == len(BIKE_FEATURES) + 2  # casual/registered not included
    raw_rows = list(csv.DictReader(open(p)))
    cnt = np.array([float(r["cnt"]) for r in raw_rows])
    # first valid row is index 3+24=27 ; its lag-1 feature is cnt[27-3-1]
    lag1 = s.X[:, -2] * (s.X[:, -2].std() if False else 1)  # standardised; check ordering instead
    expected = cnt[27 - 4: 27 - 4 + len(s.y)]
    assert np.corrcoef(lag1, expected)[0, 1] > 0.999
    assert len(s.y) == 300 - 27


def test_loader_rows_do_not_depend_on_later_labels(tmp_path):
    """Scaling must not inject whole-series label statistics: perturbing cnt at one row may only change the rows
    whose lag features use that label (stream index >= row + delay + 1)."""
    p = tmp_path / "hour.csv"
    _write_bike(p)
    a = load_bike_sharing(str(p), delay=3, warmup=50, lags=[1, 24])
    rows = list(csv.DictReader(open(p)))
    rows[200]["cnt"] = str(float(rows[200]["cnt"]) + 1e6)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    b = load_bike_sharing(str(p), delay=3, warmup=50, lags=[1, 24])
    j = 200 - 27  # stream index of the perturbed row (the first 27 rows have no lag-24 feature)
    assert np.allclose(a.X[: j + 3 + 1], b.X[: j + 3 + 1]) and not np.allclose(a.X[j + 3 + 1], b.X[j + 3 + 1])


def test_loader_lags_count_stream_steps_when_rows_are_dropped(tmp_path):
    """A row with a missing feature is dropped before the lags are built; otherwise the lag of the following row
    would reach a label revealed only at t - delay + 1 or later."""
    p = tmp_path / "hour.csv"
    _write_bike(p)
    rows = list(csv.DictReader(open(p)))
    rows[150]["season"] = rows[151]["season"] = "nan"

    def write(rs):
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rs[0].keys())
            w.writeheader()
            w.writerows(rs)

    write(rows)
    a = load_bike_sharing(str(p), delay=3, warmup=50, lags=[1, 24])
    rows[148]["cnt"] = str(float(rows[148]["cnt"]) + 1e6)
    write(rows)
    b = load_bike_sharing(str(p), delay=3, warmup=50, lags=[1, 24])
    j = 148 - 27  # stream index of the perturbed label (rows 150-151 are dropped, so later rows shift by two)
    assert len(a.y) == 300 - 2 - 27
    assert np.allclose(a.X[: j + 3 + 1], b.X[: j + 3 + 1]) and not np.allclose(a.X[j + 3 + 1], b.X[j + 3 + 1])


def test_frozen_baseline_is_fitted_before_evaluation_starts_under_delay():
    s = make_stream("S0", d=4, T=600, seed=0, delay=50, warmup=200)
    m = build_method("B0_frozen", s, {}, seed=0)
    log = run_stream(s, m)
    assert m.n_refits == 1 and np.all(log.yhat[200:] != 0.0)  # no untrained (constant-0) predictions after warm-up


def test_appliances_loader(tmp_path):
    p = tmp_path / "energy.csv"
    rng = np.random.default_rng(1)
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "Appliances", "lights", "T1", "RH_1", "rv1", "rv2"])
        for i in range(100):
            w.writerow([f"2016-01-11 {i%24:02d}:00:00", int(rng.integers(10, 500)), 0, rng.random(), rng.random(), rng.random(), rng.random()])
    s = load_appliances(str(p), delay=0, warmup=20, lags=[1, 6])
    assert s.d == 3 + 2 and len(s.y) == 100 - 6


def test_grid_and_report(tmp_path):
    cfg = {"T": 500, "warmup": 100, "scenarios": ["S1"], "dims": [4], "delays": [0], "seeds": 2,
           "methods": ["B0_frozen", "B1_rolling", "B5_rule", "A1_llm"], "llm": {"kind": "mock"},
           "validator": {"min_window": 20}, "controller": {"decision_interval": 50}}
    rows = run_grid(cfg, tmp_path, progress=False)
    assert len(rows) == 2 * 4
    rep = write_report(rows, cfg, tmp_path)
    assert rep.exists() and (tmp_path / "results.csv").exists()
    comps = paired_comparison(rows, "B5_rule", "B0_frozen")
    assert comps and comps[0]["n"] == 2 and comps[0]["rel_improvement"] > 0


def test_merge_last_file_wins_and_report_flags_gaps_and_contrasts(tmp_path):
    from aas.experiments import load_results, main

    cfg = {"T": 700, "warmup": 200, "scenarios": ["S1"], "dims": [4], "delays": [0], "seeds": 2,
           "methods": ["B1_rolling", "B3_drift_refit", "B5_rule"], "controller": {"initial": "drift_refit"},
           "contrasts": [["B5_rule", "B3_drift_refit", "preq_mse"], ["B5_rule", "B1_rolling", "invalid_actions"], ["B5_rule", "B4_hedge", "preq_mse"]]}
    import yaml
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    run_grid(cfg, tmp_path / "a", progress=False)
    rows = list(csv.DictReader(open(tmp_path / "a" / "results.csv")))
    override = [dict(r, preq_mse="123.0") for r in rows if r["method"] == "B1_rolling" and r["seed"] == "0"]
    with open(tmp_path / "fix.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(override)
    a, fix = str(tmp_path / "a" / "results.csv"), str(tmp_path / "fix.csv")
    assert [r["preq_mse"] for r in load_results([a, fix]) if r["method"] == "B1_rolling" and r["seed"] == 0] == [123.0]
    assert [r["preq_mse"] for r in load_results([fix, a]) if r["method"] == "B1_rolling" and r["seed"] == 0] != [123.0]

    main(["report", "--config", str(tmp_path / "cfg.yaml"), "--results", a, "--out", str(tmp_path / "full")])
    text = (tmp_path / "full" / "report.md").read_text()
    assert "All 3 methods have 2 seeds in each of the 1 cells." in text
    assert "## Contrast `B5_rule` vs `B3_drift_refit` on preq_mse" in text and "Not available" in text  # B4 was not run

    with open(tmp_path / "partial.csv", "w", newline="") as f:  # one seed of one method missing
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(r for r in rows if not (r["method"] == "B5_rule" and r["seed"] == "1"))
    main(["report", "--config", str(tmp_path / "cfg.yaml"), "--results", str(tmp_path / "partial.csv"), "--out", str(tmp_path / "part")])
    assert "INCOMPLETE" in (tmp_path / "part" / "report.md").read_text() and "`B5_rule` S1 d=4 delay=0: 1 of 2 seeds" in (tmp_path / "part" / "report.md").read_text()
