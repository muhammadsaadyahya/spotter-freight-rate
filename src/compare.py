"""Step 3: one results table for every model, all on the same folds.

Run from the repo root:  python src/compare.py
"""
from functools import partial

import pandas as pd
from joblib import Parallel, delayed

from baselines import BASELINES
from common import load
from models import RateModel, boosting, final_model, ridge
from validate import evaluate, hidden_city_folds, time_folds

# HGB gets a single quarter-end column: it scores better with that than with one per equipment.
robust = partial(boosting, loss="absolute_error")
MODELS = {
    **{f"Baseline {name}": model for name, model in BASELINES.items()},
    "Ridge + lane history (final)": final_model(),
    "Ridge": RateModel(ridge),
    "Ridge, no market_index": RateModel(ridge, market=False),
    "Ridge, no jump level": RateModel(ridge, jumps=False),
    "Ridge, no coordinates": RateModel(ridge, coords=False),
    "Ridge, no calendar": RateModel(ridge, calendar=False),
    "Ridge, no market_index or calendar": RateModel(ridge, market=False, calendar=False),
    "HGB": RateModel(boosting, climb_by_equipment=False),
    "HGB, no market_index": RateModel(boosting, climb_by_equipment=False, market=False),
    "HGB, no coordinates": RateModel(boosting, climb_by_equipment=False, coords=False),
    "HGB, no calendar": RateModel(boosting, climb_by_equipment=False, calendar=False),
    "HGB robust loss": RateModel(robust, climb_by_equipment=False),
    "HGB robust loss, no market_index": RateModel(robust, climb_by_equipment=False, market=False),
}


def score(name, model, data, hidden=True):
    """One table row: averages over the time folds, plus the hidden-city test if asked."""
    time = evaluate({name: model}, time_folds(data))
    every = time[time["scope"] == "all loads"]
    normal = time[time["scope"] == "no outliers"]
    row = {"model": name}
    row.update({f"{m} all": every[m].mean() for m in ["MAE", "RMSE", "MAPE"]})
    row.update({m: normal[m].mean() for m in ["MAE", "RMSE", "MAPE"]})
    row.update(dict(zip(["May-Jun", "Jul-Aug", "Sep-Oct"], normal["MAE"])))
    if hidden:
        cities = evaluate({name: model}, hidden_city_folds(data))
        row["hidden cities"] = cities.loc[cities["scope"] == "no outliers", "MAE"].mean()
    return row


if __name__ == "__main__":
    data = load("data/train_test.csv")
    rows = Parallel(n_jobs=2)(delayed(score)(n, m, data) for n, m in MODELS.items())
    table = pd.DataFrame(rows).round(2)
    table.to_csv("report/results.csv", index=False)
    print("'all' = every test load. Other columns leave out outliers. Last four are MAE.")
    print(table.to_string(index=False))
