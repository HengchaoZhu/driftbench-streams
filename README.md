![DriftBench Streams](docs/banner.svg)

# DriftBench Streams

[Release notes](CHANGELOG.md) · [Security](SECURITY.md) · [MIT](LICENSE)

[中文说明](README.zh-CN.md) · [Experiment design](BENCHMARK.md) · [Contributing](CONTRIBUTING.md)

When a regression model starts making larger errors, should it retrain, switch models or wait for more labels? DriftBench tests those decisions on synthetic streams with known changes and delayed feedback. Compare controllers against adaptive baselines on the same random seeds.

Across ten seeds with abrupt changes and immediate labels, drift-triggered refitting reduced mean squared error from 11.801 for the frozen model to 2.406. On stationary streams the frozen model had the lowest mean error. These descriptive results apply to this synthetic grid.

![Prequential MSE by method and label delay](docs/results.svg)

## Run a small experiment

Use Python 3.11 or 3.12 in a fresh virtual environment. Run from the project root.

```sh
python -m pip install -e .
python -m aas.experiments run --config configs/tiny.yaml --out results/tiny --no-plots --workers 2
```

Open `results/tiny/report.md` for comparisons and `results/tiny/results.csv` for individual runs. Expect **20 rows** across two scenarios, two label delays and five methods. The single seed checks that the pipeline works. It cannot establish a performance ranking.

## Change one variable

Try an abrupt change with immediate feedback and then a 50-step delay. Compare the paired errors within each delay.

```sh
python -m aas.experiments run --config configs/smoke.yaml --scenarios S1 --delays 0 50 --methods B0_frozen B3_drift_refit B4_hedge B5_rule --out results/delay --no-plots
```

All bundled configs run without API credentials. The A1 rows in the tiny and smoke grids use a mock controller. The optional external adapter requires a separate installation and explicit configuration. See [data handling](SECURITY.md) before enabling it.

## Replay public observations

The [UCI replay guide and measurements](docs/real-replay.md) compare 62 runs on bike rentals and appliance energy use. Run the offline benchmark on your own copy of either CSV. All methods and label delays within a dataset share the same scoring timestamps.

For an opt-in comparison, [fit scales on earlier observations](docs/real-replay.md#calibrate-on-separate-history) and include `B4_light` alongside the full Hedge ensemble. To try both ensembles on generated data, run `python -m aas.experiments run --config configs/light.yaml --out results/light --no-plots`.

Use [`mean50`](docs/real-replay.md#rolling-mean-baseline) to check whether a model beats a forecast that uses only the last 50 available labels. Run `python -m aas.experiments run --config configs/mean.yaml --out results/mean --no-plots` to compare it with rolling regression, online recursive least squares (B2) and their lightweight ensemble.

## Where to start reading

- `aas/data/synthetic.py` creates the streams. `aas/engine.py` controls when labels become visible.
- `aas/control.py` defines controller inputs and validates actions. `aas/models.py` implements the model library.
- `aas/experiments.py` runs the grid and generates reports. `tests/test_leakage.py` checks the timing contract.

The package keeps the Python import name `aas`. MIT licensed.


## Architecture

![Runtime data flow](docs/architecture.svg)
