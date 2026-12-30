"""The offline replay command uses generated CSV fixtures in CI."""
import csv
from datetime import datetime, timedelta

import numpy as np
import pytest

from aas.data.real import BIKE_FEATURES
from aas.control import ActionValidator, RuleController, ValidatorConfig
from aas.models import build_library
from aas.replay import (SENSORS, BudgetFallback, aligned_stream, calendar_stream,
                        evaluate, main, read_series, replay)


def _bike(tmp_path, rows=180):
    path = tmp_path / "bike.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dteday", *BIKE_FEATURES, "cnt", "casual", "registered"])
        for i in range(rows):
            ts = datetime(2020, 1, 1) + timedelta(hours=i + (i >= 100))
            features = dict.fromkeys(BIKE_FEATURES, 1)
            features.update(hr=ts.hour, workingday=int(ts.weekday() < 5))
            writer.writerow([ts.date(), *features.values(), i, i, 0])
    return path


def test_delays_share_the_same_target_rows_and_report_a_gap(tmp_path):
    path = _bike(tmp_path)
    rows = list(replay("bike", path, 60, ["last"]))
    assert [r["delay"] for r in rows] == [0, 24]
    assert [r["n"] for r in rows] == [72, 72]
    assert [r["mae"] for r in rows] == [1.0, 25.0]
    assert all(r["first"] == "2020-01-05T13:00:00" and r["cadence_breaks"] == 1 for r in rows)
    assert all("recovery_time" not in r and "false_alarms" not in r for r in rows)


@pytest.mark.parametrize("delay", [0, 24])
def test_first_scored_prediction_does_not_use_the_arriving_label(tmp_path, delay):
    _, x, y = read_series("bike", _bike(tmp_path))
    assert x.shape[1] == len(BIKE_FEATURES)
    s = aligned_stream("bike", x, y, delay, 60)
    perturbed = y.copy()
    perturbed[48 + 60 - delay:] += 500
    changed = aligned_stream("bike", x, perturbed, delay, 60)
    assert np.array_equal(s.X[:61], changed.X[:61])
    assert changed.X[61, -2] != s.X[61, -2]
    assert evaluate(s, "B0_frozen").yhat[60] == evaluate(changed, "B0_frozen").yhat[60]
    clock = calendar_stream(s, x)
    assert clock.d == s.d + 48
    assert np.all(clock.X[:, -48:].sum(axis=1) == 1)


def _energy(tmp_path, rows=130):
    path = tmp_path / "energy.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", *SENSORS, "lights", "T_out", "Appliances"])
        for i in range(rows):
            stamp = datetime(2020, 1, 1) + timedelta(minutes=10 * i)
            writer.writerow([stamp, *([i % 5] * 18), "unused", "unused", i])
    return path


def test_energy_uses_only_sensor_channels(tmp_path):
    path = _energy(tmp_path)
    _, x, _ = read_series("energy", path)
    assert x.shape == (130, 18)
    rows = list(replay("energy", path, 50, ["last"]))
    assert [r["mae"] for r in rows] == [1.0, 7.0]
    assert all(r["n_intervals"] == r["n"] for r in rows)
    assert all(r["n"] == 68 and r["cadence_breaks"] == 0 for r in rows)


@pytest.mark.parametrize("calibration", [0, 32])
def test_mean50_scores_in_source_units_after_label_delay(tmp_path, calibration):
    out = tmp_path / "scores.csv"
    main(["energy", "--csv", str(_energy(tmp_path, 200)), "--out", str(out), "--warmup", "60",
          "--calibration-rows", str(calibration), "--methods", "mean50"])
    with out.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["delay"]) for r in rows] == [0, 6]
    for r in rows:
        # The fixture increases by one per step. The available ages are delay+1 to delay+50.
        gap = 25.5 + int(r["delay"])
        assert r["method"] == "mean50"
        assert float(r["mae"]) == pytest.approx(gap)
        assert float(r["preq_mse"]) == pytest.approx(gap ** 2)
        assert int(r["n_refits"]) == 0 and r["b3_n_alarms"] == ""


@pytest.mark.parametrize("dataset,period", [("bike", 24), ("energy", 6)])
def test_calibrated_replay_has_aligned_rows_and_original_units(tmp_path, dataset, period):
    source = (_bike if dataset == "bike" else _energy)(tmp_path, 220)
    out = tmp_path / "out.csv"
    main([dataset, "--csv", str(source), "--out", str(out), "--warmup", "60",
          "--calibration-rows", "32", "--methods", "last", "B4_light"])
    with out.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    first = 3 * period + 32 + 60
    times, _, _ = read_series(dataset, source)
    assert len(rows) == 4
    for r in rows:
        assert r["first"] == times[first].isoformat() and r["last"] == times[-1].isoformat()
        assert int(r["calibration_rows"]) == 32 and int(r["n"]) == len(times) - first
        if r["method"] == "last":
            assert float(r["mae"]) == pytest.approx(1 + int(r["delay"]))
        else:
            assert r["method"] == "B4_light" and r["b3_n_alarms"] == ""
            assert np.isfinite(float(r["preq_mse"]))
    original = list(replay(dataset, source, 60, ["last"]))
    assert all("calibration_rows" not in r and r["n"] == 220 - 2 * period - 60 for r in original)


@pytest.mark.parametrize("size", [-1, 1, 65])
def test_bad_calibration_leaves_previous_output_intact(tmp_path, size):
    out = tmp_path / "out.csv"
    out.write_text("previous")
    with pytest.raises(SystemExit):
        main(["energy", "--csv", str(_energy(tmp_path)), "--out", str(out),
              "--warmup", "40", "--calibration-rows", str(size), "--methods", "B4_light"])
    assert out.read_text() == "previous"


@pytest.mark.parametrize("size,counts", [(28, (0, 0)), (43, (1, 0)), (49, (7, 1))])
def test_short_replay_keeps_point_scores_during_interval_calibration(tmp_path, size, counts):
    out = tmp_path / "scores.csv"
    main(["energy", "--csv", str(_energy(tmp_path, size)), "--out", str(out),
          "--warmup", "8", "--methods", "last"])
    with out.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["delay"]) for r in rows] == [0, 6]
    for row, count in zip(rows, counts):
        assert int(row["n"]) == size - 12 - 8
        assert float(row["mae"]) == float(row["rmse"]) == int(row["delay"]) + 1
        assert int(row["n_intervals"]) == count
        for key in ("coverage", "interval_width", "interval_score"):
            if count:
                assert np.isfinite(float(row[key]))
            else:
                assert row[key] == ""


@pytest.mark.parametrize("bad", ["timestamp", "nan", "short"])
def test_bad_inputs_preserve_results(tmp_path, bad):
    path = _bike(tmp_path, 50 if bad == "short" else 180)
    lines = path.read_text().splitlines()
    if bad == "timestamp":
        lines[2] = lines[1]
    if bad == "nan":
        lines[1] = lines[1].replace(",1,", ",nan,", 1)
    path.write_text("\n".join(lines))
    out = tmp_path / "result.csv"
    out.write_text("prior")
    with pytest.raises(SystemExit) as exc:
        main(["bike", "--csv", str(path), "--out", str(out), "--warmup", "60", "--methods", "last"])
    assert exc.value.code == 2
    assert out.read_text() == "prior"


def test_replay_writes_only_summary_rows(tmp_path):
    out = tmp_path / "results" / "score.csv"
    main(["bike", "--csv", str(_bike(tmp_path)), "--out", str(out), "--warmup", "60",
          "--methods", "last", "B1_clock", "B3_keep500", "B5_fallback", "B5_keep500", "B5_both"])
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    assert all(r["mae_block_8"] for r in rows)
    assert list(out.parent.iterdir()) == [out]


def test_csv_pairs_only_revealed_b3_predictions_even_when_first_method_has_no_b3(tmp_path):
    out = tmp_path / "scores.csv"
    main(["bike", "--csv", str(_bike(tmp_path, 120)), "--out", str(out), "--warmup", "60",
          "--methods", "last", "B3_keep500", "B4_hedge", "B5_rule"])
    with out.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    for row in rows:
        assert row["n"] == "12"
        if row["method"] == "last":
            assert all(row[k] == "" for k in ("b3_n_alarms", "b3_n_revealed", "b3_n_changed",
                                              "b3_emitted_mse", "b3_recomputed_mse"))
        elif int(row["delay"]) == 24:
            assert row["b3_n_revealed"] == row["b3_n_changed"] == "0"
            assert row["b3_emitted_mse"] == row["b3_recomputed_mse"] == ""
        else:
            assert row["b3_n_revealed"] == "12" and row["b3_n_changed"] == "0"
            assert float(row["b3_emitted_mse"]) == float(row["b3_recomputed_mse"])
        if row["method"] != "last":
            assert row["b3_n_alarms"] == "0"  # fewer than 100 observations for the loss check


def test_fallback_changes_output_only_when_the_budget_runs_out():
    pool = build_library(3, 100)
    model = BudgetFallback(pool, RuleController(), ActionValidator(ValidatorConfig()), initial="drift_refit")
    x = np.ones(3)
    pool["online_rls"].observe(x, 10.0)
    expected = float(model.hedge.w @ model.hedge.member_predictions(x))
    assert expected > 0
    assert model.predict(x) == 0
    model.budget = 0
    assert model.predict(x) == pytest.approx(expected)
    assert model.ensemble_mode and model.actions_taken == 0
