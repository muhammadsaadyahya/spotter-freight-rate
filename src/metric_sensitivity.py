"""Would scaling the predictions score better on MAE, RMSE or MAPE?

Run from the repo root:  python src/metric_sensitivity.py
"""
import pandas as pd

from common import is_outlier, load, metrics
from error_analysis import fold_errors
from models import final_model
from validate import time_folds

data = load("data/train_test.csv")
errors = fold_errors(time_folds(data))

# Smearing: multiply by the average of real / predicted in training, so that predictions
# match the average price instead of the typical one.
smear_normal, smear_all = {}, {}
for fold, train, _ in time_folds(data):
    normal = ~is_outlier(train, train)
    ratio = train["posted_rate"] / final_model().fit(train[normal]).predict(train)
    smear_normal[fold], smear_all[fold] = ratio[normal].mean(), ratio.mean()

versions = {f"x {k:.2f}": errors["fold"].map(lambda _, k=k: k) for k in [0.98, 0.99, 1.0, 1.01, 1.02, 1.03]}
versions["smearing, normal loads"] = errors["fold"].map(smear_normal)
versions["smearing, all loads"] = errors["fold"].map(smear_all)

for scope, keep in [("All loads", errors["outlier"] | True), ("No outliers", ~errors["outlier"])]:
    rows = {}
    for name, factor in versions.items():
        scaled = errors.assign(scaled=errors["predicted"] * factor)[keep]
        rows[name] = pd.DataFrame([metrics(g["posted_rate"], g["scaled"]) for _, g in scaled.groupby("fold")]).mean()
    print(f"\n{scope} (mean of 3 folds)\n{pd.DataFrame(rows).T.round(2).to_string()}")
print(f"\nAverage smearing factors: normal loads {sum(smear_normal.values()) / 3:.4f}, all loads {sum(smear_all.values()) / 3:.4f}")
square = errors["error"] ** 2
print(f"Share of all squared error that comes from outliers: {square[errors['outlier']].sum() / square.sum():.1%}")
