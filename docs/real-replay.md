# Real-stream replay

This offline benchmark asks whether the synthetic defaults transfer to two historical streams. It estimates the current target from contemporaneous inputs while feedback arrives late. It makes no multi-step forecast and uses no external model.

## Reproduce

Install the package as described in the README. Download and unzip the originals locally. Both datasets are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- H. Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894), UCI. Use `hour.csv` (17,379 rows). SHA-256 `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`.
- L. Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G), UCI. Use `energydata_complete.csv` (19,735 rows). SHA-256 `2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d`.

```sh
python -m aas.replay bike --csv data/hour.csv --out results/bike.csv
python -m aas.replay energy --csv data/energydata_complete.csv --out results/energy.csv
```

For a quick check add `--methods last B2_rls`. The full commands write 32 and 30 aggregate rows respectively. This run used Python 3.11.7, NumPy 2.4.6, scikit-learn 1.9.1 and river 0.27.0. Numerical differences can change detector and controller paths. Keep the raw CSVs outside version control.

## Calibrate on separate history

To compare the two-member Hedge baseline with its members and the full
ensemble, use the same calibration length and warm-up for every method.

```sh
python -m aas.replay energy --csv data/energydata_complete.csv --out results/calibrated.csv --calibration-rows 500 --methods B1_rolling B2_rls B4_light B4_hedge
```

This produces eight summary rows. `B4_light` combines rolling regression
and online RLS using the same delayed-loss weights as `B4_hedge`. It has
no drift detector or tree. Select it explicitly to include it in a replay.

With `--calibration-rows N`, the first N rows after lag alignment estimate
feature means and population standard deviations. A feature constant during
calibration stays zero. The target is divided by its own standard deviation
without subtracting its mean. Use at least two calibration rows with varying
targets. These statistics stay fixed throughout warm-up and scoring.
The optional bike calendar indicators remain binary.

Both delays skip another full period after calibration so every calibration
label is available before the first warm-up prediction. With period P and
warm-up W, the first scored source row has zero-based index `3*P + N + W`.
Keep at least eight rows after that prefix. The CSV includes `calibration_rows`
for calibrated runs. Compare `first`, `last` and `n` across files before
comparing errors.

Predictions, intervals and paired B3 predictions are restored to source units
before scoring. MSE is therefore in squared source units. The threshold for
counting changed B3 predictions is also applied in source units. Omitting
the flag or using zero preserves the original grid, scaling and CSV schema.

## Rolling mean baseline

Select `mean50` to check how much the features and model updates add over a
simple forecast. It predicts the arithmetic mean of the last 50 revealed
labels. Before 50 labels are available it uses all revealed labels, returning
zero for an empty history. Warm-up observations enter the window as their
labels arrive. The history starts empty after any calibration gap.

At prediction step `t` with delay `d`, the newest available label has index
`t - d - 1`. Even at delay zero the label at step `t` enters the window only
after that prediction. For a series increasing by one per step, a full
window therefore gives an absolute error of `d + 25.5`.

```sh
python -m aas.replay energy --csv data/energydata_complete.csv --out results/mean-energy.csv --methods mean50 B1_rolling B2_rls B4_light
```

The optional synthetic grid in [configs/mean.yaml](../configs/mean.yaml)
uses `mean50` as its explicit reference. It includes paired comparisons of
B2 with B1 and the lightweight ensemble. The default replay and the
pre-registered reference pool are unchanged.

If `mean50` has zero MSE on any paired seed, the relative improvement for
that cell is undefined. The report shows `—` and `paired.json` stores
`null`. Absolute improvement and wins still use all matched finite scores.
With a single pair, the report shows estimates without confidence intervals.

## Design

At step t the model predicts, then observes the label at t minus the feedback delay. The last available target before prediction has index t minus delay minus one. The two target lags use offsets 1 and 24 (bike) or 1 and 6 (energy), both shifted by the delay. The replay removes a common prefix of 48 or 12 observations before scaling on the first 1,000 retained rows. It scores all later predictions against the historical targets, including the last predictions whose labels have yet to reach the model.

- Bike uses the twelve calendar and weather inputs in `BIKE_FEATURES`. The two counts that sum to the target are excluded. There are 75 breaks in hourly cadence, so a delay of 24 records can exceed a day. All runs score the same 16,331 records from 2011-02-16 10:00 through 2012-12-31 23:00.
- Energy uses 18 temperature and humidity channels (T1–T9 and RH_1–RH_9). This excludes interpolated external weather, lights and random features. All runs score 18,723 records from 2016-01-18 17:40 through 2016-05-27 18:00. Six records span one hour.

The replay requires strictly increasing source timestamps and finite numeric inputs. Its stricter preparation is isolated from the existing CSV helpers. The eight block MAEs use consecutive `numpy.array_split` partitions within a run. They describe temporal stability on one path. There are no independent seed replicates or known drift times here, so the replay omits paired seed intervals, recovery times and false-alarm labels.

### Reading short replays

The CSV reports `n` scored predictions and `n_intervals` finite prediction intervals in the scoring window. Adaptive conformal inference needs 30 revealed scores before it can produce a finite interval. With a short warm-up or delayed feedback, only part of the scoring window may qualify. When `n_intervals` is zero, `coverage`, `interval_width` and `interval_score` are empty CSV fields. MAE and RMSE still use all `n` predictions.

### Checking delayed feedback

The CSV includes [four paired B3 diagnostics](../BENCHMARK.md#compare-delayed-predictions-for-b3).
For example, with 72 scored predictions and delay 24, only 48 of those
predictions have reached the detector. Use `b3_n_revealed` as the denominator
for `b3_n_changed`. A separate [alarm count](../BENCHMARK.md#separate-alarm-refits-from-window-truncation),
`b3_n_alarms`, covers the full run including warm-up. Methods without B3
leave all five cells blank.

## Measured MAE

Lower is better. Compare entries within each column. Bike units are rental counts and energy units are Wh. The headings give label delays in records.

| Method | Bike 0 | Bike 24 | Energy 0 | Energy 6 |
| --- | ---: | ---: | ---: | ---: |
| Last revealed target | 67.54 | 96.49 | **29.02** | **56.77** |
| B0 frozen | 61.31 | 104.99 | 47.53 | 252.97 |
| B1 rolling | 55.90 | 84.67 | 49.44 | 92.92 |
| B1 + hour × working day | **26.57** | **41.97** | — | — |
| B2 online RLS | 54.41 | 84.65 | 32.32 | 59.12 |
| B3 drift refit | 63.49 | 95.06 | 155.26 | 238.31 |
| B3 keep 500 | 55.71 | 84.60 | 49.70 | 91.38 |
| B3 ridge | 63.45 | 96.34 | 105.09 | 184.38 |
| Standalone tree | 40.90 | 61.93 | 45.11 | 73.83 |
| B4 Hedge | 41.68 | 64.06 | 32.19 | 58.78 |
| C keep | 63.49 | 95.06 | 155.26 | 238.31 |
| B5 rule | 40.93 | 83.44 | 133.97 | 63.18 |
| B5 budget 200 | 40.93 | 62.46 | 40.81 | 78.92 |
| B5 keep 500 | 40.93 | 62.25 | 47.24 | 63.75 |
| B5 fallback | 41.49 | 63.40 | 34.36 | 62.09 |
| B5 both | 41.53 | 63.44 | 35.68 | 62.14 |

## What to test next

1. **Retain history after alarms.** B3 normally keeps just 50 observations. Refitting at the alarm with the full rolling buffer (up to 500) lowered MAE in all 32 time blocks. It also brought scores close to ordinary rolling regression. The benefit of triggering an extra fit remains unclear. On energy data the default B3 logged 19 Lasso convergence warnings per delay and the longer window logged zero. The CSV counts warnings across all fitted candidates, including shadow models.
2. **Separate exhausted budgets from model health.** B5 starts on drift refit with 20 actions. C keep trains the same shadow models without intervening and reproduced B3 predictions. B5 fallback starts using the existing Hedge weights on the first prediction after the last action. This output change is outside the action counter. B5 both also retains the full buffer. Raising the budget to 200 helped on immediate energy feedback but increased MAE by 24.9% at delay six. A permanent fallback also slightly hurt immediate bike performance.
3. **Check context and the loss function.** The bike-only diagnostic appends 48 fixed hour-by-working-day indicators to B1. A standalone tree uses the controller library's tree defaults. With energy data the last available value won on MAE, while Hedge and online RLS had the lowest RMSE at delays zero and six respectively.

Actions, refits and thread CPU seconds cover the full run, including warm-up. The budget exhaustion index counts revealed labels. Forecast metrics cover the scoring window only. Treat all diagnostic variants as exploratory. Re-evaluate on independent periods and synthetic abrupt changes before modifying the benchmark defaults.
