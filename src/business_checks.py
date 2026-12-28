"""Numbers behind the business recommendations.

Run from the repo root:  python src/business_checks.py
"""
import numpy as np
import pandas as pd

from baselines import lane_equipment
from common import is_outlier, load
from error_analysis import fold_errors
from models import EQUIPMENT, QUARTER_END, final_model, make_features
from validate import hidden_city_folds, time_folds

data = load("data/train_test.csv")
normal_data = data[~is_outlier(data, data)]
folds = list(time_folds(data))
errors = fold_errors(folds)

print("1. Money backtest, Sep-Oct: size of the misses, not profit")
name, train, test = folds[2]
last = errors[errors["fold"] == name]
quotes = {"final model": last["predicted"],
          "lane-median baseline": lane_equipment(train[~is_outlier(train, train)], test)}
rows = []
for scope, keep in [("no outliers", ~last["outlier"]), ("all loads", last["outlier"] | True)]:
    for quote, price in quotes.items():
        miss = (price - last["posted_rate"])[keep].abs()
        rows.append({"loads": scope, "quote": quote, "error per load $": miss.mean(),
                     "error per 1,000 loads $": miss.mean() * 1000,
                     "within 5% of real price": (miss / last["posted_rate"][keep] < 0.05).mean() * 100})
print(pd.DataFrame(rows).round(1).to_string(index=False))

print("\n2. Price drop after quarter-end: first 5 days of Apr, Jul, Oct against the 5 days before")
model = final_model().fit(normal_data)
X = make_features(normal_data, model.weight_median)
without_climb = np.exp(model.model.predict(X.assign(**dict.fromkeys(QUARTER_END, 0))))
relative = np.log(normal_data["rpm"] / without_climb)    # real price against a price with no climb
date = normal_data["date"].dt
before = date.month.isin([3, 6, 9]) & (date.day > date.days_in_month - 5)
after = date.month.isin([4, 7, 10]) & (date.day <= 5)
for equipment in EQUIPMENT:
    kind = normal_data["equipment"] == equipment
    drop = np.exp(relative[kind & after].mean() - relative[kind & before].mean()) - 1
    print(f"   {equipment}: {drop:+.1%} ({(kind & before).sum()} loads before, {(kind & after).sum()} after)")

print("\n3. New cities against seen cities, Sep-Oct, no outliers")
hidden = fold_errors(hidden_city_folds(data))
for group, part in [("new", hidden[~hidden["outlier"]]), ("seen", last[~last["outlier"]])]:
    size = part["percent"].abs()
    print(f"   {group}: average error {size.mean():.2f}%, within 5% of real price {(size < 5).mean():.1%}")

print("\n4. Rule: a person checks a load when its price is more than 5% from the model's")
flagged = (errors["posted_rate"] / errors["predicted"] - 1).abs() > 0.05
print(f"   flags {flagged.mean():.1%} of loads, catches {flagged[errors['outlier']].mean():.0%} of extreme prices, "
      f"and {errors.loc[flagged, 'outlier'].mean():.0%} of flagged loads really are extreme")
