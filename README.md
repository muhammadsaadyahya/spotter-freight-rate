# Freight rate prediction

Predicts `posted_rate` for freight loads. The model trains on January–October 2025 and predicts 12,000 loads from November–December, plus a fixed-lane December chart.

**Result:** mean absolute error of $29 per load (1.2%) on unseen months without outliers, and $83 with them. The best simple baseline scores $104 and $157. A perfect model would still be off by about 1.2%, because near-identical loads differ in price. The full write-up is in [report/report.pdf](report/report.pdf).

## Add the data first

Spotter's raw input files are not in this repo. Copy them into the `data/` folder with exactly these names before running anything:

| File | Contents |
|---|---|
| `data/train_test.csv` | 48,000 loads with prices, January–October |
| `data/validation.csv` | 12,000 loads to predict, November–December |
| `data/validation_predictions_template.csv` | Empty template for the predictions |

If your copies use hyphens, such as `train-test.csv`, rename them to match. `data/december_chart_inputs.csv` is already included, with its predictions filled in.

## Run it

You need Python 3.11 or newer. From the repo folder:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS or Linux
python -m pip install -r requirements.txt
python run_all.py
```

`run_all.py` takes about 4 minutes. It runs every check and model comparison, the final predictions, the charts and `score.py`.

Price one load and see what drives the price:

```bash
python predict.py --pickup Lexington --delivery "Fort Wayne" --distance 360 --equipment Flatbed --weight 42000 --date 2025-12-29
```

```
Base rate: $2.25 per mile x 360 miles                       $   811.70
  Equipment: Flatbed (against Dry Van)                   +7.5%     +60.97
  Weight: 42,000 lb (against 31,508)                     +2.8%     +24.37
  Locations (against an average pickup and delivery)     -2.3%     -20.74
  Quarter-end climb (0 outside Mar, Jun, Sep, Dec)       +7.6%     +66.88
  ...
Final price                                                    $ 1,004.39

Likely range (holds about 80% of prices): $985 to $1,024
```

It takes 5–10 seconds, because it trains the model first.

Run the tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```


## Outputs

| File | Contents |
|---|---|
| `validation_predictions.csv` | `load_id,predicted_rate` for the 12,000 loads |
| `prediction_ranges.csv` | The same loads with an 80% price range |
| `data/december_chart_inputs.csv` | December rows with `predicted_rate` filled in |
| `scorer_results/candidate_december.png` | December chart from `score.py` |
| `report/results.csv` | Every model and experiment on the same folds |
| `report/error_by_segment.csv` | Error by equipment, distance, month and new or seen city |
| `report/report.pdf`, `report/report.docx` | The report |

## Results

Average of three time-based folds, without outliers unless stated:

| Model | MAE | RMSE | MAPE | MAE, all loads |
|---|---|---|---|---|
| Best baseline (lane + equipment median) | $104 | $143 | 4.4% | $157 |
| **Ridge + lane history (final)** | **$29** | **$42** | **1.2%** | **$83** |
| Ridge | $33 | $48 | 1.4% | $87 |
| HistGradientBoosting | $45 | $65 | 1.9% | $99 |

## Key decisions

- **`quote_signal` is dropped.** It is a copy of the rate per mile in five months, a mirror of it ($4.15 minus the rate) in four, and noise in August, November and December.
- **`market_index` is used only with calendar features.** Without them it made September–October much worse.
- **Sudden jumps in `market_index` are remembered,** because prices stay shifted afterwards.
- **Splits follow time.** Each fold trains on earlier months and tests on the next two. A random split would have made the final model look 3% better than it really is, and gradient boosting 25% better.
- **The target is log(rate per mile),** converted back to dollars.

## Code

| File | What it does |
|---|---|
| `src/common.py` | Loading, cleaning, outlier rule, metrics |
| `src/models.py` | Features, Ridge, gradient boosting, final model |
| `src/validate.py` | Time folds, hidden-city test, scoring |
| `src/baselines.py` | Three median baselines |
| `src/compare.py` | The full results table |
| `src/experiments.py` | Improvement ideas, each kept or dropped by a fixed rule |
| `src/outlier_classifier.py` | Tests whether extreme prices are predictable |
| `src/make_predictions.py` | Final training and both prediction files |
| `src/error_analysis.py` | Where the model fails |
| `src/intervals.py` | Price ranges and how often they hold |
| `src/quote_signal_check.py` | Shows when `quote_signal` is a copy, a mirror or noise |
| `src/split_checks.py` | Random split against time folds, and training error against test error |
| `src/adversarial_validation.py` | Checks whether November–December loads look different from training |
| `src/drift_check.py` | Monitoring check that catches the change in `quote_signal` |
| `src/explain.py` | Breaks a price into a base rate and the effect of each input |
| `src/extreme_prices.py` | Looks for error patterns in the extreme prices |
| `src/metric_sensitivity.py` | Shows how scaling the predictions affects MAE, RMSE and MAPE |
| `src/noise_floor.py` | Estimates the lowest possible error |
| `src/business_checks.py` | Money backtest and the numbers behind the recommendations |
| `src/retraining.py` | Tests monthly retraining |
| `src/data_checks.py` | Data-quality findings |
| `src/robustness.py` | Repeats the calendar search on January–June only |
| `src/sanity_checks.py` | Compares predictions with training prices |
| `src/plot_*.py` | Report figures |
| `predict.py` | Prices and explains one load from the command line |
| `tests/` | Tests for the cleaning rules, outlier rule, jump level, time split and price breakdown |
