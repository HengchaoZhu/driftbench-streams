# Contributing to DriftBench

Work in a fresh Python 3.11 or 3.12 virtual environment. Run these checks from the project root before submitting changes.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m aas.experiments run --config configs/tiny.yaml --out results/tiny --no-plots --workers 2
```

Keep the predict, score, update order intact. Add a delayed-label test for changes to the engine. Document new scenarios in BENCHMARK.md.

For a bug report, give the Python version, a minimal synthetic example, expected behavior and observed behavior. For a pull request, describe the change and include the test that would have caught the issue. Keep credentials, generated reports, logs and personal records out of submissions.
