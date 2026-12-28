# Freight rate prediction

Predicts `posted_rate` for freight loads. The model trains on January–October 2025 and predicts 12,000 loads from November–December, plus a fixed-lane December chart.

**Result:** mean absolute error of $34 per load (1.4%) on unseen months without outliers, and $88 with them. The best simple baseline scores $104 and $157. The full write-up is in [report/report.pdf](report/report.pdf).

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

`run_all.py` takes 2–3 minutes. It runs every check and model comparison, the final predictions, the charts and `score.py`.

Price one load, with a likely range:

```bash
python predict.py --pickup Lexington --delivery "Fort Wayne" --distance 360 --equipment "Dry Van" --weight 32000 --date 2025-12-15
```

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
| `report/results.csv` | Every model on the same folds |
| `report/error_by_segment.csv` | Error by equipment, distance, month and new or seen city |
| `report/report.pdf`, `report/report.docx` | The report |

## Results

Average of three time-based folds, without outliers unless stated:

| Model | MAE | RMSE | MAPE | MAE, all loads |
|---|---|---|---|---|
| Best baseline (lane + equipment median) | $104 | $143 | 4.4% | $157 |
| **Ridge + lane history (final)** | **$34** | **$49** | **1.4%** | **$88** |
| Ridge | $37 | $54 | 1.6% | $91 |
| HistGradientBoosting | $49 | $71 | 2.0% | $103 |

## Key decisions

- **`quote_signal` is dropped.** Its link to price flips between positive and negative from month to month.
- **`market_index` is used only with calendar features.** Without them it made September–October much worse.
- **Splits follow time.** Each fold trains on earlier months and tests on the next two.
- **The target is log(rate per mile),** converted back to dollars.

## Code

| File | What it does |
|---|---|
| `src/common.py` | Loading, cleaning, outlier rule, metrics |
| `src/models.py` | Features, Ridge, gradient boosting, final model |
| `src/validate.py` | Time folds, hidden-city test, scoring |
| `src/baselines.py` | Three median baselines |
| `src/compare.py` | The full results table |
| `src/make_predictions.py` | Final training and both prediction files |
| `src/error_analysis.py` | Where the model fails |
| `src/intervals.py` | Price ranges and how often they hold |
| `src/drift_check.py` | Monitoring check that catches the `quote_signal` flip |
| `src/retraining.py` | Tests monthly retraining |
| `src/data_checks.py` | Data-quality findings |
| `src/robustness.py` | Repeats the calendar search on January–June only |
| `src/sanity_checks.py` | Compares predictions with training prices |
| `src/plot_*.py` | Report figures |
| `predict.py` | Prices one load from the command line |
| `tests/` | Tests for the cleaning rules, outlier rule and time split |
