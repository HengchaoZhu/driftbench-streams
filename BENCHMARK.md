# Reading a run

For each step, predict first. Score a prediction only once its label arrives, then use revealed observations to update. Even with zero delay the current target cannot affect its own prediction. The controller observes summaries and proposes an action. The validator checks the proposal against the budget, cooldown and other constraints.

| Scenario | Change in the stream |
| --- | --- |
| S0 | Stationary reference |
| S1 | Abrupt switches A → B → C |
| S2 | Gradual transition A → B |
| S3 | Recurrence A → B → A |
| S4 | Increasing nonlinear structure |
| S5 | Sparse coefficients, shifting variance and coefficient drift |

Use B0 for the frozen reference, B1 for a rolling fit, B2 for recursive least squares, B3 for drift-triggered refitting and B4 for Hedge. B5 uses rules to control a model. The oracle has privileged information and should be reported separately.

| Config | Scope | Appropriate use |
| --- | --- | --- |
| tiny | 1 seed, 2 scenarios, 2 delays | Installation check |
| smoke | 3 seeds, 6 scenarios, no delay | Development and debugging |
| retention | 20 seeds, 6 scenarios, 2 dimensions, 2 delays, 3 methods | Compare alarm responses on 1,440 synthetic runs |
| full | 30 seeds, 6 scenarios, 3 dimensions, 3 delays, 10 methods | 16,200 individual runs without external models |

Keep the scenario, dimension, delay and seed paired. Check missing cells before comparing means. The smoke and full grids use different controller starting models. Keep results from each grid in a separate directory. Preserve the effective configuration and environment versions locally. No historical results are bundled.

## Compare delayed predictions for B3

B3 predicts at step `s`. When its label arrives at `s + delay`, the detector
evaluates the same input again, before learning that label. A refit in between
can change the prediction. The two measurements below describe the same model
on the same observations. The detector still uses the recomputed value.

| Field in results.csv | What it measures |
| --- | --- |
| `b3_n_revealed` | Predictions in the evaluation period whose labels arrived during the run |
| `b3_n_changed` | Pairs whose predictions differ by more than 1e-8 in absolute value |
| `b3_emitted_mse` | Mean squared error of B3's original predictions over those pairs |
| `b3_recomputed_mse` | Mean squared error of the predictions used by the detector over those pairs |

For Hedge and controlled runs, these fields follow the `drift_refit` member
even when a different model supplies the output. Runs without B3 have no
paired metrics. With zero eligible pairs the counts are zero and both errors
are unavailable. The main `preq_mse` still scores the system output over the
entire evaluation period, including the delayed tail.

Each `run_stream` call pairs Hedge predictions with labels from that run only.
Reusing the ensemble retains its fitted members and weights. Predictions still
awaiting labels at the end of a run are discarded. Predictions queued by direct
`predict` calls outside the run remain available to `observe`. To carry delayed
labels across a boundary, pass the continuous sequence in one call.

## Separate alarm refits from window truncation

Run the exploratory grid on seeds 20–39. The full benchmark and its reference
pool are unchanged.

```sh
python -m aas.experiments run --config configs/retention.yaml --out results/retention --no-plots --workers 4
```

All three methods refit after every 50 newly revealed labels and use a rolling
buffer of up to 500. An alarm refit restarts the periodic schedule.

| Method | Response to a confirmed loss increase |
| --- | --- |
| `B1_rolling` | No detector. Refit on the periodic schedule only. |
| `B3_drift_refit` | Keep the last 50 revealed labels and refit. This is the default B3. |
| `B3_keep500` | Refit on the entire current buffer. The Python equivalent is `DriftRefit(keep_after_alarm=None)`. |

Compare the two B3 rows to measure the effect of truncation. Compare
`B3_keep500` with B1 to measure the effect of alarm-driven refit timing.
The first alarm sees the same B3 history in each pair. Later alarms can
diverge as the fitted models change. The report pairs seeds within each
scenario, dimension and delay. Its confidence intervals are per comparison.

Check `b3_n_alarms` in `results.csv` before interpreting a tie. It counts
confirmed B3 alarms in this run, including warm-up and times when B3 is
inactive. It excludes earlier runs on a reused model. Methods without B3
leave this field blank. With no B3 alarm, both B3 policies follow B1's
periodic schedule in this grid.

## Read recovery time

For each change point in the evaluation period, compare the model's rolling
100-observation MSE with its MSE over the 100 observations just before the
change. Recovery occurs when a full post-change window reaches at most 1.5
times that baseline. Count observations starting with the first changed
sample, so the earliest recovery is 100.

The search ends after 1,500 observations, at the end of the stream or just
before the next change, whichever comes first. In S3 (A → B → A), returning
to A cannot count as recovery during B. Each run averages only changes that
recovered. If none recovered, the run has no recovery time.

## Check merged experiments

When merging slices, pass the configuration for the entire intended grid to
`python -m aas.experiments report`. The completeness section checks each
scenario, dimension and label delay against the configured seeds, starting at
`seed_start` (default 0). Only finite prequential MSE values count. For example,
if a run needs seeds 100 and 101 but contains 100 and 102, the report lists
101 as missing and 102 as unexpected. Resolve any gaps before interpreting
the comparisons. The report still displays available results for debugging.

In paired comparisons, `n` counts seeds with a finite value of the selected
metric for both methods in the same scenario, dimension and delay. A cell
with no such pairs contributes no estimate to the report or `paired.json`.
Individual method summaries may still be available for that cell.

In `paired.json`, `null` marks an unavailable statistic. With one matched
seed, the improvement is reported but its confidence bounds are `null`.
If the reference score is zero, use the absolute improvement because
relative improvement is undefined. A measured zero stays numeric.

A known method outside the configured grid remains visible in the report
and triggers an `INCOMPLETE` warning. Check the configuration and input
slices before comparing scores. An unrecognized method name stops the
merge so a typo cannot silently drop a column.

Each CSV with data rows must include `method`, `scenario`, `d`, `delay`,
`seed` and `preq_mse`. The command identifies the file and any missing
columns before writing output. Empty and header-only slices are allowed
alongside populated ones. If a populated slice lacks a required column,
there are no result rows at all, or a method name is unrecognized, the
command exits with status 2 and leaves previous output files unchanged.

The fields `d`, `delay`, `seed` and, when present, `eval_start` must contain
finite integers. Decimal forms such as `100.0` and `1e2` both mean `100`.
The report preserves distinct integer seeds even above 2⁵³. A fractional
value such as `100.5` stops the merge before any output changes. The error
identifies the input file, line and field.

## Reproduce the reference figure

Run from the repository root after installation. The script reads the per-run CSV, checks the six cells per method and requires the exact seeds 0 through 9.

```sh
python -m aas.experiments run --config configs/tiny.yaml --scenarios S0 S1 S2 --methods B0_frozen B1_rolling B3_drift_refit B5_rule --seeds 10 --out results/figure --no-plots --workers 4
python tools/plot_example.py results/figure/results.csv
```

![Prediction error across 240 runs](docs/results.svg)

Each bar starts at zero. Values show the mean and population standard deviation of per-stream prequential MSE across ten matched seeds. Each stream has 1,500 steps and 300 warm-up steps. The vertical order within each pair is delay 0 followed by delay 5. Small mean differences between the rule controller and drift refit do not establish statistical significance.

Reference environment: Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1 and River 0.27.0. Floating-point results may vary slightly across platforms.
