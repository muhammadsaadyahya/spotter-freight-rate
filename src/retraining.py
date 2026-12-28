"""Does monthly retraining help? Compare it with the two-month folds, month by month.

Run from the repo root:  python src/retraining.py
"""
import pandas as pd

from common import load
from error_analysis import fold_errors
from validate import time_folds

data = load("data/train_test.csv")
month = data["date"].dt.month
monthly = [(f"month {m}", data[month < m], data[month == m]) for m in range(5, 11)]

table = pd.DataFrame()
for name, folds in [("retrain every 2 months", time_folds(data)), ("retrain every month", monthly)]:
    errors = fold_errors(folds)
    errors = errors[~errors["outlier"]]
    table[name] = errors["error"].abs().groupby(errors["date"].dt.month).mean()
table.loc["average"] = table.mean()
print("MAE by test month, no outliers")
print(table.round(1).to_string())
