"""Check merged reports against the requested grid, including absent slices."""
import csv
import json

import pytest
import yaml

from aas.experiments import load_results, main, paired_comparison, write_report


def _report(tmp_path, pairs, methods=("B0_frozen",)):
    cfg = {"methods": ["B0_frozen"], "scenarios": ["S1"], "dims": [4],
           "delays": [0, 5], "seed_start": 100, "seeds": 2}
    config = tmp_path / "grid.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    source = tmp_path / "slice.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "scenario", "d", "delay", "seed", "preq_mse"])
        for method in methods:
            for delay, seed in pairs:
                writer.writerow([method, "S1", 4, delay, seed, 1.0])
    out = tmp_path / "merged"
    main(["report", "--config", str(config), "--results", str(source), "--out", str(out)])
    return (out / "report.md").read_text(encoding="utf-8")


def test_report_preserves_exact_seed_ids(tmp_path):
    low = 2**53
    path = tmp_path / "seeds.csv"
    path.write_text(
        "method,scenario,d,delay,seed,preq_mse\n"
        f"mean50,S0,10,5,{low},1\n"
        f"mean50,S0,10,5,{low + 1}.0,4\n"
        f"B2_rls,S0,10,5,{low},2\n",
        encoding="utf-8",
    )
    rows = load_results([path])
    assert {r["seed"] for r in rows} == {low, low + 1}
    pair, = paired_comparison(rows, "B2_rls", "mean50")
    assert pair["n"] == 1 and pair["abs_improvement"] == -1.0


@pytest.mark.parametrize("field, value", [
    ("seed", "100.5"), ("d", "4.0000000000000001"), ("delay", "inf"),
    ("eval_start", "1.5"), ("seed", ""), ("seed", "NaN"), ("seed", "1e9999"),
    ("seed", "bad"), ("seed", "10__0"),
])
def test_invalid_integer_leaves_previous_report_intact(tmp_path, capsys, field, value):
    report = _report(tmp_path, [(0, "1e2"), (0, "101.0"), (5, 100), (5, 101)])
    assert "INCOMPLETE" not in report
    out = tmp_path / "merged"
    previous = {p.name: p.read_bytes() for p in out.iterdir()}
    other = tmp_path / "later.csv"
    row = dict(method="B0_frozen", scenario="S1", d=4, delay=0, seed=100, eval_start=10, preq_mse=2)
    row[field] = value
    with other.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(SystemExit) as exc:
        main(["report", "--config", str(tmp_path / "grid.yaml"), "--results",
              str(tmp_path / "slice.csv"), str(other), "--out", str(out)])
    assert exc.value.code == 2
    assert f"later.csv:2: invalid integer for {field}" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous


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


@pytest.mark.parametrize("methods, message", [
    ((), "no result rows"),
    (("B0_frozn",), "B0_frozn"),
    (("B0_frozen", "B0_frozn"), "B0_frozn"),
])
def test_invalid_merge_preserves_previous_results(tmp_path, capsys, methods, message):
    _report(tmp_path, [(0, 100)])
    out = tmp_path / "merged"
    previous = {f.name: f.read_bytes() for f in out.iterdir()}
    with pytest.raises(SystemExit) as exc:
        _report(tmp_path, [(0, 100), (0, 101), (5, 100), (5, 101)], methods)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert {f.name: f.read_bytes() for f in out.iterdir()} == previous


@pytest.mark.parametrize("missing", ["seed", "preq_mse"])
def test_missing_column_in_later_slice_preserves_previous_results(tmp_path, capsys, missing):
    _report(tmp_path, [(0, 100)])
    out = tmp_path / "merged"
    previous = {f.name: f.read_bytes() for f in out.iterdir()}
    other = tmp_path / "other.csv"
    row = {"method": "B0_frozen", "scenario": "S1", "d": 4, "delay": 0, "seed": 101, "preq_mse": 2.0}
    del row[missing]
    with other.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(SystemExit) as exc:
        main(["report", "--config", str(tmp_path / "grid.yaml"), "--results",
              str(tmp_path / "slice.csv"), str(other), "--out", str(out)])
    assert exc.value.code == 2
    assert f"other.csv: missing required columns: {missing}" in capsys.readouterr().err
    assert {f.name: f.read_bytes() for f in out.iterdir()} == previous


@pytest.mark.parametrize("contents", ["", "method,scenario\n"])
def test_empty_slice_is_allowed_alongside_populated_slice(tmp_path, contents):
    _report(tmp_path, [(0, 100), (0, 101)])
    empty = tmp_path / "empty.csv"
    empty.write_text(contents, encoding="utf-8")
    out = tmp_path / "partial"
    main(["report", "--config", str(tmp_path / "grid.yaml"), "--results",
          str(empty), str(tmp_path / "slice.csv"), "--out", str(out)])
    assert "INCOMPLETE" in (out / "report.md").read_text(encoding="utf-8")


def test_unconfigured_known_method_is_visible_and_flagged(tmp_path):
    pairs = [(0, 100), (0, 101), (5, 100), (5, 101)]
    report = _report(tmp_path, pairs, ("B0_frozen", "B1_rolling"))
    assert "INCOMPLETE" in report
    assert "unexpected method `B1_rolling`" in report
    assert "| B0_frozen | B1_rolling |" in report


def test_paired_statistics_use_only_finite_shared_seeds():
    rows = [
        {"scenario": "S1", "d": 4, "delay": 5, "method": method, "seed": seed, "preq_mse": value}
        for method, scores in [("B0_frozen", [4, 2, 3, float("inf")]),
                               ("B5_rule", [2, 3, float("nan"), 1])]
        for seed, value in enumerate(scores)
    ]
    result, = paired_comparison(rows, "B5_rule", "B0_frozen")
    assert result["n"] == 2
    assert result["wins"] == 1
    assert result["abs_improvement"] == pytest.approx(0.5)
    assert result["rel_improvement"] == pytest.approx(0.0)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_disjoint_seeds_produce_no_paired_estimates(tmp_path):
    cfg = {"methods": ["B0_frozen", "B5_rule"], "scenarios": ["S1"], "dims": [4],
           "delays": [5], "seeds": 2, "contrasts": [["B5_rule", "B0_frozen", "preq_mse"]]}
    rows = [{"scenario": "S1", "d": 4, "delay": 5, "method": method, "seed": seed, "preq_mse": 1.0}
            for seed, method in enumerate(cfg["methods"])]
    report = write_report(rows, cfg, tmp_path).read_text(encoding="utf-8")
    assert "INCOMPLETE" in report
    assert "no shared seeds" in report
    assert "0/0" not in report
    assert json.loads((tmp_path / "paired.json").read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("reference, seeds, relative, bound", [
    (2.0, 1, 0.5, None),   # One pair has no confidence interval.
    (0.0, 1, None, None),  # Relative improvement is undefined at zero.
    (1.0, 2, 0.0, 0.0),   # Two identical ties give a genuine zero interval.
])
def test_paired_export_is_strict_json(tmp_path, reference, seeds, relative, bound):
    cfg = {"methods": ["B0_frozen", "B5_rule"], "reference_method": "B0_frozen",
           "scenarios": ["S1"], "dims": [4], "delays": [5], "seeds": seeds}
    rows = [{"scenario": "S1", "d": 4, "delay": 5, "method": method, "seed": seed, "preq_mse": value}
            for method, value in [("B0_frozen", reference), ("B5_rule", 1.0)]
            for seed in range(seeds)]
    report = write_report(rows, cfg, tmp_path).read_text(encoding="utf-8")
    if seeds == 1:
        rel = "—" if relative is None else f"{relative:+.3f}"
        assert f"| 1 | {rel} | {reference - 1.0:+.3f} |" in report
    raw = (tmp_path / "paired.json").read_text(encoding="utf-8")
    result, = json.loads(raw, parse_constant=lambda token: pytest.fail(f"Invalid JSON number {token}"))
    assert result["n"] == seeds
    assert result["rel_improvement"] == relative
    assert result["abs_improvement"] == reference - 1.0
    for key in ("rel_lo", "rel_hi", "abs_lo", "abs_hi"):
        assert result[key] == bound


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("first_error", [0.0, 1.0])
def test_perfect_mean_reference_preserves_all_absolute_pairs(tmp_path, first_error):
    cfg = {"methods": ["mean50", "B2_rls"], "reference_method": "mean50",
           "scenarios": ["S0"], "dims": [10], "delays": [5], "seeds": 2}
    rows = [
        {"scenario": "S0", "d": 10, "delay": 5, "method": method, "seed": seed, "preq_mse": value}
        for method, scores in [("mean50", [0.0, 4.0]), ("B2_rls", [first_error, 2.0])]
        for seed, value in enumerate(scores)
    ]
    report = write_report(rows, cfg, tmp_path).read_text(encoding="utf-8")
    assert "| B2_rls | S0 | 10 | 5 | 2 | — |" in report
    result, = json.loads((tmp_path / "paired.json").read_text(encoding="utf-8"))
    assert result["n"] == 2 and result["wins"] == 1
    assert result["abs_improvement"] == (2.0 - first_error) / 2
    assert result["abs_lo"] < result["abs_improvement"] < result["abs_hi"]
    assert all(result[key] is None for key in ("rel_improvement", "rel_lo", "rel_hi"))
