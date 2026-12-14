# DriftBench Streams release notes

## v0.1.0-rc.2 · Unreleased

- Compare online regression methods on six synthetic scenarios with delayed labels.
- Run a 20-row installation check or reproduce the 240-run example with the included chart generator.
- Inspect matched-seed results and guard against future-label leakage with the test suite.

## Quick verification

Run `python -m pip install -e ".[dev]"` and `python -m pytest -q` from the source directory. Use the commands in [the experiment guide](BENCHMARK.md) to regenerate the chart.

## Scope

The reference figure covers three synthetic scenarios. No real data or hosted-model results are included. The distribution name is `driftbench-streams`. Imports remain under `aas` in this candidate. Use a dedicated virtual environment.

Optional live provider integrations were not exercised in the offline checks. See [data handling](SECURITY.md) before using them.
