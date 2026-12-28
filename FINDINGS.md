# Findings so far

Running notes for the report and the Loom script.

## Headline: quote_signal flips sign

- Its correlation with rate per mile is about +0.99 in Jan, Feb, Mar, Jun and Sep, about -0.99 in Apr, May, Jul and Oct, and zero in Aug.
- In Nov-Dec it has no link to distance, as in August, so it is probably noise there. We can't confirm this without the real rates.
- Decision: dropped. A model that trusts it could test well and then fail on the real predictions.
- Chart: `report/quote_signal_by_month.png`

## Data quality

| Issue | Size | What we did |
|---|---|---|
| Price outliers | 677 training loads (1.4%) | Removed from training; test scores shown with and without them |
| Negative weights | 292 train, 145 validation | Used the absolute value; range and link to price match normal weights |
| Missing market_index | 374 train, 249 validation | Filled with that day's median |
| Missing weight | 300 train, 165 validation | Filled with the training median |
| City coordinates are off the real map | All 12 large cities checked | Left alone: `distance` agrees with the given coordinates, not the real ones |
| Duplicates | None | Nothing needed |

**Outlier rule in one sentence:** a load is an outlier if its rate per mile is less than half, or more than double, the median for the same equipment and distance band.

There is a clear gap: every other load is between 0.80x and 1.27x of that median.

## Split

- Three time folds: train to Apr, Jun or Aug, then test on the next two months. The real task has the same gap (train to Oct, predict Nov-Dec).
- No random split: it would let the model learn from days it is later tested on.
- Outlier medians and baseline medians come from the training part only.
- Hidden-city test: 12% of validation loads touch 8 cities that are not in training. We copy that by hiding 8 cities at a time and scoring only their loads in Sep-Oct.

## Baselines (step 2)

Mean of the three time folds:

| Baseline | MAE | RMSE | MAPE | MAE, no outliers | RMSE, no outliers | MAPE, no outliers |
|---|---|---|---|---|---|---|
| Global median rate per mile | $249 | $677 | 11.6% | $198 | $277 | 9.4% |
| Equipment + distance band | $160 | $644 | 7.0% | $107 | $144 | 4.7% |
| Lane + equipment, with fallback | $157 | $645 | 6.7% | $104 | $143 | 4.4% |

- **Number to beat: $104 MAE without outliers, $157 with them.**
- About 1.4% of loads add roughly $53 to MAE and raise RMSE from $143 to $645. We found no pattern that predicts them.
- May-Jun is the hardest fold ($145, against $79 in Sep-Oct). The market index averaged 1.29 there and 1.05 in training, and the equipment baseline priced 89% of loads too low. The model needs `market_index` and calendar features together.
- On hidden cities, the best baseline scores $86 without outliers. Lane history adds nothing there.

## Models

Mean of the same three time folds. "All" includes outliers; every other column leaves them out. The last four columns are MAE.

| Model | MAE all | RMSE all | MAPE all | MAE | RMSE | MAPE | May-Jun | Jul-Aug | Sep-Oct | Hidden cities |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline 1 global median | 249.2 | 676.9 | 11.6 | 197.6 | 276.9 | 9.4 | 189.8 | 199.2 | 203.7 | 204.2 |
| Baseline 2 equipment + distance band | 159.9 | 644.2 | 7.0 | 106.7 | 144.3 | 4.7 | 145.1 | 90.0 | 85.0 | 85.6 |
| Baseline 3 lane + equipment | 157.1 | 645.1 | 6.7 | 103.8 | 143.0 | 4.4 | 145.1 | 87.3 | 78.8 | 85.6 |
| Ridge + lane history (final) | 87.9 | 625.5 | 3.8 | 33.8 | 48.9 | 1.4 | 34.1 | 35.1 | 32.3 | 36.1 |
| Ridge | 91.2 | 626.1 | 3.9 | 37.1 | 53.8 | 1.6 | 37.1 | 38.3 | 36.0 | 36.1 |
| Ridge, no market_index | 152.5 | 633.9 | 6.6 | 99.5 | 131.2 | 4.2 | 36.6 | 151.3 | 110.5 | 110.1 |
| Ridge, no coordinates | 107.6 | 628.5 | 4.9 | 53.7 | 72.2 | 2.5 | 54.5 | 54.1 | 52.6 | 53.8 |
| Ridge, no calendar | 124.2 | 635.8 | 5.3 | 70.5 | 96.1 | 3.0 | 50.8 | 50.8 | 110.0 | 109.6 |
| Ridge, no market_index or calendar | 131.4 | 638.0 | 5.5 | 77.9 | 104.6 | 3.2 | 141.4 | 50.7 | 41.6 | 41.6 |
| HGB | 103.0 | 628.4 | 4.4 | 49.0 | 70.9 | 2.0 | 51.4 | 52.1 | 43.5 | 45.3 |
| HGB, no market_index | 119.8 | 630.7 | 5.1 | 66.1 | 92.3 | 2.8 | 53.8 | 100.6 | 44.0 | 45.8 |
| HGB, no coordinates | 115.8 | 630.6 | 5.2 | 62.0 | 84.6 | 2.8 | 64.5 | 62.8 | 58.6 | 60.8 |
| HGB, no calendar | 130.6 | 637.9 | 5.5 | 77.1 | 105.3 | 3.2 | 60.5 | 54.8 | 116.0 | 115.3 |
| HGB robust loss | 103.1 | 628.7 | 4.5 | 49.2 | 70.5 | 2.1 | 52.5 | 50.5 | 44.5 | 47.2 |
| HGB robust loss, no market_index | 120.0 | 630.6 | 5.2 | 66.3 | 92.2 | 2.8 | 55.4 | 97.4 | 46.1 | 47.4 |

- **Final model: Ridge + lane history.** MAE $34 without outliers and $88 with them, against $104 and $157 for the best baseline.
- **Target: log(rate per mile),** so short and long loads are comparable and effects act as percentages.
- **Ridge beats gradient boosting** ($37 against $49 before lane history). Three other HGB settings scored $47-48. HGB uses one quarter-end column because it scored worse with one per equipment type ($55).
- **Coordinates help.** On hidden cities, Ridge goes from $54 to $36 and HGB from $61 to $45.
- **Robust loss did not help HGB,** because outliers were already removed from training.

## Second headline: market_index misleads without calendar features

- Without calendar features, adding `market_index` moved Sep-Oct error from $42 to $110. With them, it falls to $36.
- Prices drift up about 6-7% from January to October.
- Prices climb through March, June and September: about 2% for Dry Van, 5% for Reefer and 8% for Flatbed.
- The climb also shows up using Jan-Jun alone (+3.9% in Mar and Jun). That model scores $36 on Sep-Oct, against $130 without calendar features.

## Where the model fails

- The market jumped about 1% around July 25 and October 2, and the model stayed off until the end of the test period.
- Error is about 1.4-1.5% at every distance: $7 on short loads, $68 over 2,000 miles.
- Outliers are 1.4% of loads but 62% of all dollar error.
- This analysis led to two fixes (Flatbed quarter-end climb, curved weight effect) that cut MAE from $37 to $34.

## Price ranges

- The prediction plus or minus about 2.2% holds 80% of true prices. Quantile models held only 62%.

## Production

- Monthly retraining cuts MAE from $34 to $31 (August: $39 to $28).
- `src/drift_check.py` flags quote_signal in every month it changed, and nothing else.

## December chart

- Range $833 to $877. Without the quarter-end climb, December 31 would be $19 lower.
- Chart median $855; real Jan-Oct prices for similar loads have a median of $838.

## Limits

- No Nov-Dec prices in training, so no holiday effect can be learned.
- The December quarter-end climb is an assumption, and the yearly trend continues two months past the data.
- December `market_index` is observed in `validation.csv`, not forecast.
- Feature shapes and the two later fixes were chosen after seeing results on the test months.
