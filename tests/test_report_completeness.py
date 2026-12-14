"""Check merged reports against the requested grid, including absent slices."""
import csv

import pytest
import yaml

from aas.experiments import main


def _report(tmp_path, pairs):
    cfg = {"methods": ["B0_frozen"], "scenarios": ["S1"], "dims": [4],
           "delays": [0, 5], "seed_start": 100, "seeds": 2}
    config = tmp_path / "grid.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    source = tmp_path / "slice.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "scenario", "d", "delay", "seed", "preq_mse"])
        for delay, seed in pairs:
            writer.writerow(["B0_frozen", "S1", 4, delay, seed, 1.0])
    out = tmp_path / "merged"
    main(["report", "--config", str(config), "--results", str(source), "--out", str(out)])
    return (out / "report.md").read_text(encoding="utf-8")


def test_full_grid_with_nonzero_seed_start(tmp_path):
    report = _report(tmp_path, [(0, 100), (0, 101), (5, 100), (5, 101)])
    assert "INCOMPLETE" not in report
    assert "each of the 2 cells" in report


@pytest.mark.parametrize("second_slice, detail", [
    ([], "0 of 2 seeds"),
    ([(5, 100), (5, 102)], "missing seeds [101]"),
    ([(5, 100), (5, 101), (5, 102)], "unexpected seeds [102]"),
])
def test_merge_detects_missing_and_substituted_seeds(tmp_path, second_slice, detail):
    report = _report(tmp_path, [(0, 100), (0, 101), *second_slice])
    assert "INCOMPLETE" in report
    assert "`B0_frozen` S1 d=4 delay=5" in report
    assert detail in report


def test_report_flags_unconfigured_delay(tmp_path):
    report = _report(tmp_path, [(0, 100), (0, 101), (5, 100), (5, 101), (10, 100)])
    assert "INCOMPLETE" in report
    assert "unexpected cell ('S1', 4, 10)" in report


def test_empty_merge_preserves_previous_results(tmp_path, capsys):
    _report(tmp_path, [(0, 100)])
    out = tmp_path / "merged"
    previous = {f.name: f.read_bytes() for f in out.iterdir()}
    with pytest.raises(SystemExit) as exc:
        _report(tmp_path, [])
    assert exc.value.code == 2
    assert "no result rows" in capsys.readouterr().err
    assert {f.name: f.read_bytes() for f in out.iterdir()} == previous


def test_empty_slice_is_allowed_alongside_populated_slice(tmp_path):
    _report(tmp_path, [(0, 100), (0, 101)])
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    out = tmp_path / "partial"
    main(["report", "--config", str(tmp_path / "grid.yaml"), "--results",
          str(empty), str(tmp_path / "slice.csv"), "--out", str(out)])
    assert "INCOMPLETE" in (out / "report.md").read_text(encoding="utf-8")
