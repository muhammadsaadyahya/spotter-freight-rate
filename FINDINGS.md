# Findings so far

Running notes for the report and the Loom script.

## Headline: quote_signal is a copy, a mirror or noise

- **Copy** in Jan, Feb, Mar, Jun and Sep: quote_signal = rate per mile, give or take $0.02. Correlation about +0.99.
- **Mirror** in Apr, May, Jul and Oct: quote_signal = 4.15 - rate per mile, give or take $0.03. Correlation about -0.99.
- **Noise** in Aug, Nov and Dec. In Nov-Dec its correlation with the model's predicted rate per mile is -0.01. The same test on October gives -0.98, so the test would have found a copy or a mirror.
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

### Extreme prices

- 340 are 2.3 to 5.3 times the expected price; 337 are divided by 2.3 to 5.7. None is near 10x, 0.1x, 2x or 0.5x, and none looks like a unit mistake.
- There is no clear link to month, weekday, equipment or city (delivery city is borderline, p = 0.05, but it is one of six tests). There is a mild cluster around 3.1-3.3x, but nothing in the data explains it.
- quote_signal still matches the expected price on these loads (0.99), not the posted one (0.21), so they look like errors in the price column. The cause can't be confirmed.

## Split

- Three time folds: train to Apr, Jun or Aug, then test on the next two months. The real task has the same gap (train to Oct, predict Nov-Dec).
- No random split: it would let the model learn from days it is later tested on. It makes the final model look 3% better ($28.2 against $29.2) and HGB 25% better ($33.6 against $45.0). Part of the gap is that random folds train on more data.
- Overfitting is small. Training against test, average of the folds: MAE $26.3 against $29.2, MAPE 1.12% against 1.23%.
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

| Model | MAE all | RMSE all | MAPE all | MAE | RMSE | MAPE | May-Jun | Jul-Aug | Sep-Oct | hidden cities |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline 1 global median | 249.2 | 676.9 | 11.6 | 197.6 | 276.9 | 9.4 | 189.8 | 199.2 | 203.7 | 204.2 |
| Baseline 2 equipment + distance band | 159.9 | 644.2 | 7.0 | 106.7 | 144.3 | 4.7 | 145.1 | 90.0 | 85.0 | 85.6 |
| Baseline 3 lane + equipment | 157.1 | 645.1 | 6.7 | 103.8 | 143.0 | 4.4 | 145.1 | 87.3 | 78.8 | 85.6 |
| Ridge + lane history (final) | 83.3 | 624.8 | 3.6 | 29.2 | 42.4 | 1.2 | 30.8 | 28.4 | 28.4 | 33.0 |
| Ridge | 87.2 | 625.4 | 3.8 | 33.1 | 48.1 | 1.4 | 34.1 | 32.5 | 32.8 | 33.0 |
| Ridge, no market_index | 152.5 | 633.9 | 6.6 | 99.5 | 131.2 | 4.2 | 36.6 | 151.3 | 110.5 | 110.1 |
| Ridge, no jump level | 91.2 | 626.1 | 3.9 | 37.1 | 53.8 | 1.6 | 37.1 | 38.3 | 36.0 | 36.1 |
| Ridge, no coordinates | 104.9 | 627.8 | 4.8 | 51.0 | 68.0 | 2.4 | 52.4 | 50.1 | 50.4 | 51.6 |
| Ridge, no calendar | 130.5 | 637.9 | 5.5 | 77.0 | 104.1 | 3.2 | 58.0 | 49.4 | 123.5 | 123.1 |
| Ridge, no market_index or calendar | 131.4 | 638.0 | 5.5 | 77.9 | 104.6 | 3.2 | 141.4 | 50.7 | 41.6 | 41.6 |
| HGB | 99.0 | 628.1 | 4.2 | 45.0 | 65.5 | 1.9 | 51.4 | 46.6 | 37.0 | 38.9 |
| HGB, no market_index | 119.8 | 630.7 | 5.1 | 66.1 | 92.3 | 2.8 | 53.8 | 100.6 | 44.0 | 45.8 |
| HGB, no coordinates | 113.9 | 630.5 | 5.1 | 60.0 | 82.1 | 2.8 | 64.5 | 60.7 | 55.0 | 55.8 |
| HGB, no calendar | 116.1 | 633.5 | 4.9 | 62.4 | 89.1 | 2.6 | 59.8 | 53.5 | 73.8 | 73.0 |
| HGB robust loss | 100.2 | 628.2 | 4.3 | 46.2 | 66.7 | 2.0 | 52.5 | 48.0 | 38.2 | 39.9 |
| HGB robust loss, no market_index | 120.0 | 630.6 | 5.2 | 66.3 | 92.2 | 2.8 | 55.4 | 97.4 | 46.1 | 47.4 |

- **Final model: Ridge + lane history.** MAE $29 without outliers and $83 with them, against $104 and $157 for the best baseline.
- **Target: log(rate per mile),** so short and long loads are comparable and effects act as percentages.
- **Ridge beats gradient boosting** ($33 against $45 before lane history). Three other HGB settings scored $43-44.
- **Coordinates help.** On hidden cities, Ridge goes from $52 to $33 and HGB from $56 to $39.
- **Robust loss did not help HGB,** because outliers were already removed from training.

## Second headline: market_index misleads without calendar features

- Without calendar features, adding `market_index` moved Ridge's Sep-Oct error from $42 to $124. With them, it falls to $33.
- Prices drift up about 6-7% from January to October.
- Prices climb through March, June and September: about 2% for Dry Van, 5% for Reefer and 8% for Flatbed.
- The climb also shows up using Jan-Jun alone (+3.9% in Mar and Jun). That model scores $29 on Sep-Oct, against $131 without calendar features.

## Third headline: market jumps

- `market_index` jumped suddenly on April 16, July 25 and October 3. Prices shifted by more than the index alone suggests, and stayed shifted.
- A "jump level" that remembers past jumps cut MAE from $34 to $29. There were no jumps in Nov-Dec.

## Experiment log

Rule: choose on folds 1-2 (MAE must fall by at least $0.25), then confirm on fold 3. Round 1 starts from the model without the jump level. Round 2 starts from the final model.

| Experiment | MAE | Gain, folds 1-2 | Gain, fold 3 | Decision |
|---|---|---|---|---|
| Round 1 start | 33.82 |  |  | starting model |
| Round 1: jump level | 29.18 | +5.00 | +3.94 | kept |
| Round 1: daily change in market_index | 33.78 | +0.07 | -0.02 | dropped: no real gain on folds 1-2 |
| Round 1: 3-day average of market_index | 33.32 | +1.06 | -0.59 | dropped: failed on fold 3 |
| Round 1: 5-day average of market_index | 32.99 | +1.62 | -0.73 | dropped: failed on fold 3 |
| Round 1: 7-day average of market_index | 32.79 | +2.00 | -0.90 | dropped: failed on fold 3 |
| Round 1: equipment x distance | 33.82 | +0.00 | -0.01 | dropped: no real gain on folds 1-2 |
| Round 1: equipment x market_index | 33.84 | -0.02 | +0.01 | dropped: no real gain on folds 1-2 |
| Round 1: blend 90% Ridge, 10% HGB | 34.60 | -0.89 | -0.54 | dropped: no real gain on folds 1-2 |
| Round 1: blend 80% Ridge, 20% HGB | 35.52 | -1.97 | -1.17 | dropped: no real gain on folds 1-2 |
| Round 1: blend 70% Ridge, 30% HGB | 36.60 | -3.23 | -1.87 | dropped: no real gain on folds 1-2 |
| Round 2 start | 29.18 |  |  | starting model |
| Round 2: daily change in market_index | 29.17 | +0.01 | +0.00 | dropped: no real gain on folds 1-2 |
| Round 2: 3-day average of market_index | 29.18 | -0.01 | -0.00 | dropped: no real gain on folds 1-2 |
| Round 2: 5-day average of market_index | 29.18 | -0.00 | -0.00 | dropped: no real gain on folds 1-2 |
| Round 2: 7-day average of market_index | 29.18 | +0.00 | -0.00 | dropped: no real gain on folds 1-2 |
| Round 2: equipment x distance | 29.18 | +0.00 | +0.01 | dropped: no real gain on folds 1-2 |
| Round 2: equipment x market_index | 29.19 | -0.01 | -0.00 | dropped: no real gain on folds 1-2 |
| Round 2: blend 90% Ridge, 10% HGB | 29.40 | -0.34 | +0.03 | dropped: no real gain on folds 1-2 |
| Round 2: blend 80% Ridge, 20% HGB | 29.93 | -1.08 | -0.09 | dropped: no real gain on folds 1-2 |
| Round 2: blend 70% Ridge, 30% HGB | 30.76 | -2.21 | -0.33 | dropped: no real gain on folds 1-2 |
| Outlier classifier: gradient boosting | | | | dropped: AUC 0.48, precision 0.7%, recall 0.9% |
| Outlier classifier: logistic regression | | | | dropped: AUC 0.51, precision 2.3%, recall 2.3% |

Extreme prices are not predictable from the inputs: AUC is about 0.5, which is guessing.

Caution: the October jump had already been seen in the error chart, so fold 3 was not a fully blind test of the jump level.

## Where the model fails

- Outliers are 1.4% of loads but 65% of all dollar error.
- Error is 1.2-1.3% at every distance: $6 on short loads, $58 over 2,000 miles.
- New cities cost about $5 more per load.
- Error analysis improved the model twice: $37 to $34 (Flatbed quarter-end climb, curved weight effect), then $34 to $29 (jump level).

## Price ranges

- The prediction plus or minus about 2.0% holds 80% of true prices. Quantile models held only 66%.

## Production

- Monthly retraining now makes almost no difference ($29.2 against $29.1), because the jump level handles sudden shifts. Keep it as a safety net.
- `src/drift_check.py` flags quote_signal in every month it changed, and nothing else.

## December chart

- Range $839 to $884. Without the quarter-end climb, December 31 would be $21 lower.
- Chart median $861; real Jan-Oct prices for similar loads have a median of $838.

## Metric choice

- Submitted unchanged, because the model targets the typical price. Raising predictions by about 1.2% cuts RMSE from $624.8 to $623.8 (0.2%) but raises MAE from $83.3 to $92.3 (11%).

## Noise floor

- 166 pairs of near-identical loads (same lane, equipment and day, weights within 5,000 lb) give a floor of about 1.16% (95% range 1.05-1.28%). The model is at 1.23%.

## Business numbers

- Sep-Oct error per 1,000 loads without outliers: $28,300 for the model, $78,800 for the lane-median baseline. With outliers: $84,600 and $134,400.
- Price drop after quarter-end: Flatbed 7.6%, Reefer 4.9%, Dry Van 2.4%.
- Checking prices more than 5% from the model flags 1.5% of loads and catches every extreme price.
- New cities: 1.4% average error, 99.4% within 5% of the real price.

## Do Nov-Dec loads look different?

- A classifier separates them from Jan-Oct with AUC 1.00, but only because of the date. Without the date-based inputs it is 0.80, and market_index alone gives 0.78. Without market_index as well it is 0.56, and 0.50 once loads touching the 8 new cities are left out.
- market_index is lower in Nov-Dec (median 0.92 against 1.06) but stays inside the training range (0.72-1.10 against 0.68-1.47).
- Past test loads with an index up to 1.10 had a MAPE of 1.21%, against 1.25% above that, so the model works at these levels.

## Limits

- No Nov-Dec prices in training, so no holiday effect can be learned.
- The December quarter-end climb is an assumption, and the yearly trend continues two months past the data.
- December `market_index` is observed in `validation.csv`, not forecast.
- Feature shapes were chosen after seeing errors on the test months.
