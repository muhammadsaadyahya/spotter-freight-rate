"""Step 2: time-based folds and the hidden-city test.

Run from the repo root:  python src/validate.py
"""
import numpy as np
import pandas as pd

from baselines import BASELINES
from common import is_outlier, load, metrics

# (last training month, test months). Each test is the 2 months right after training,
# the same gap as the real task: train to October, predict November-December.
FOLDS = [(4, (5, 6)), (6, (7, 8)), (8, (9, 10))]


def time_folds(df):
    month = df["date"].dt.month
    for last, test_months in FOLDS:
        name = f"test months {test_months[0]}-{test_months[1]}"
        yield name, df[month <= last], df[month.isin(test_months)]


def hidden_city_folds(df, group_size=8, seed=0):
    """Same Sep-Oct test, but hide 8 cities from training and score only their loads.

    This copies validation.csv, where 8 cities are new. With 64 cities in 8 groups,
    every city is hidden exactly once.
    """
    cities = np.array(sorted(set(df["pickup"]) | set(df["delivery"])))
    np.random.default_rng(seed).shuffle(cities)
    month = df["date"].dt.month
    for i in range(0, len(cities), group_size):
        hidden = cities[i:i + group_size]
        touches = df["pickup"].isin(hidden) | df["delivery"].isin(hidden)
        yield (f"hidden group {i // group_size + 1}",
               df[(month <= 8) & ~touches], df[(month >= 9) & touches])


def evaluate(models, folds):
    """Fit and score each model on each fold, with and without outliers in the test part."""
    rows = []
    for fold, train, test in folds:
        train_clean = train[~is_outlier(train, train)]
        test_normal = ~is_outlier(test, train_clean)
        for name, model in models.items():
            predicted = model(train_clean, test)
            for scope, keep in [("all loads", test_normal | True), ("no outliers", test_normal)]:
                rows.append({"model": name, "fold": fold, "scope": scope, "loads": keep.sum(),
                             **metrics(test.loc[keep, "posted_rate"], predicted[keep])})
    return pd.DataFrame(rows)


def show(results):
    """Print the mean over folds, and the lowest and highest MAE among them."""
    grouped = results.groupby(["scope", "model"])
    table = grouped[["MAE", "RMSE", "MAPE"]].mean()
    table["MAE lowest"] = grouped["MAE"].min()
    table["MAE highest"] = grouped["MAE"].max()
    print(table.round(1).to_string())


if __name__ == "__main__":
    data = load("data/train_test.csv")

    folds = list(time_folds(data))
    for name, train, test in folds:
        assert train["date"].max() < test["date"].min()   # never train on the future
        print(f"{name}: train {len(train):,} (to {train['date'].max().date()}), "
              f"test {len(test):,}, outliers in train {is_outlier(train, train).sum()}, "
              f"in test {is_outlier(test, train).sum()}")

    print("\nTIME FOLDS (mean of 3)")
    time_results = evaluate(BASELINES, folds)
    show(time_results)
    print("\nMAE per fold, no outliers")
    normal = time_results[time_results["scope"] == "no outliers"]
    print(normal.pivot(index="model", columns="fold", values="MAE").round(1).to_string())

    print("\nHIDDEN CITIES, Sep-Oct (mean of 8 groups)")
    show(evaluate(BASELINES, hidden_city_folds(data)))
