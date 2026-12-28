"""Do the Nov-Dec loads look different from the Jan-Oct loads the model learned from?

A classifier tries to tell them apart from the model's own inputs.
AUC 0.5 means it can't (they look the same); 1.0 means it always can.

Run from the repo root:  python src/adversarial_validation.py
"""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from common import is_outlier, load
from error_analysis import fold_errors, summarise
from models import QUARTER_END, final_model, make_features
from validate import time_folds

old = load("data/train_test.csv")
new = load("data/validation.csv", earlier=old)
loads = pd.concat([old, new], ignore_index=True)
is_new = pd.Series(loads.index >= len(old)).astype(int)
X = make_features(loads, old["weight"].median())


def auc(columns, rows=slice(None)):
    """Whole days stay together, so the classifier can't just memorise each day's market_index."""
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    chance = cross_val_predict(HistGradientBoostingClassifier(max_iter=60, random_state=0),
                               X.loc[rows, columns], is_new[rows], groups=loads.loc[rows, "date"],
                               cv=folds, method="predict_proba")[:, 1]
    return roc_auc_score(is_new[rows], chance)


# These come from the date, so they differ between the two periods by design.
from_date = ["trend", "jump_level", "day_of_week"] + QUARTER_END
other = [c for c in X if c not in from_date]
no_index = [c for c in other if c != "market_index"]
seen = set(old["pickup"]) | set(old["delivery"])
known = loads["pickup"].isin(seen) & loads["delivery"].isin(seen)

print("Can a classifier spot Nov-Dec loads?  AUC")
print(f"  All model inputs                    {auc(list(X)):.2f}")
print(f"  trend alone (days since January 1)  {auc(['trend']):.2f}")
print(f"  Without the date-based inputs       {auc(other):.2f}")
print(f"  market_index alone                  {auc(['market_index']):.2f}")
print(f"  Also without market_index           {auc(no_index):.2f}")
print(f"  Also without the 8 new cities       {auc(no_index, known):.2f}")

print("\nmarket_index   lowest  median  highest")
for name, part in [("Jan-Oct", old), ("Nov-Dec", new)]:
    index = part["market_index"]
    print(f"  {name}      {index.min():.2f}    {index.median():.2f}    {index.max():.2f}")

# Does the model still work when the index is low?
errors = fold_errors(time_folds(old))
errors = errors[~errors["outlier"]]
low = errors["market_index"].le(new["market_index"].max()).map({True: "in the Nov-Dec range", False: "higher"})
print(f"\nPast test loads by market_index, no outliers\n{summarise(errors, low).rename_axis(None).to_string()}")

model = final_model().fit(old[~is_outlier(old, old)])
print("\nMedian predicted rate per mile for Nov-Dec loads if market_index were")
for index in [0.7, 0.8, 0.9, 1.0, 1.1]:
    print(f"  {index}: ${(model.predict(new.assign(market_index=index)) / new['distance']).median():.3f}")
