"""An 80% price range for each load, and how often true prices fall inside it.

Run from the repo root, after make_predictions.py:  python src/intervals.py
"""
from functools import partial

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from common import is_outlier, load
from error_analysis import fold_errors
from models import RateModel
from validate import time_folds


def range_margin(errors):
    """Half-width of the range: 80% of past log errors were smaller than this.

    `errors` come from months the model had not seen, so they include the slow shifts in
    price level. The same margin is used up and down, because those shifts go both ways.
    """
    normal = errors[~errors["outlier"]]
    return np.log(normal["predicted"] / normal["posted_rate"]).abs().quantile(0.8)


def price_range(predicted, margin):
    return predicted * np.exp(-margin), predicted * np.exp(margin)


def quantile_model(quantile, X):
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=quantile, learning_rate=0.1, max_iter=200, max_leaf_nodes=15,
        min_samples_leaf=40, random_state=0, categorical_features=[c == "equipment" for c in X])


if __name__ == "__main__":
    data = load("data/train_test.csv")
    errors = fold_errors(time_folds(data))

    rows = []
    for fold, train, _ in time_folds(data):
        test = errors[errors["fold"] == fold]
        train = train[~is_outlier(train, train)]
        low_high = {
            "quantile models (10th, 90th)": [RateModel(partial(quantile_model, q), climb_by_equipment=False)
                                             .fit(train).predict(test) for q in (0.1, 0.9)],
            # The margin comes from the other two folds, never from the fold being tested.
            "final model +/- past error": price_range(test["predicted"],
                                                      range_margin(errors[errors["fold"] != fold]))}
        for method, (low, high) in low_high.items():
            inside = test["posted_rate"].between(low, high)
            rows.append({"method": method, "fold": fold,
                         "inside, no outliers": inside[~test["outlier"]].mean() * 100,
                         "inside, all loads": inside.mean() * 100,
                         "width % of price": ((high - low) / test["predicted"]).median() * 100})
    result = pd.DataFrame(rows).round(1)
    print("Share of true prices inside the range (target 80%)")
    print(result.to_string(index=False))
    print("\nAverage of the folds")
    print(result.groupby("method").mean(numeric_only=True).round(1).to_string())

    # Final ranges for the validation loads, with the margin from all three folds.
    margin = range_margin(errors)
    predictions = pd.read_csv("validation_predictions.csv")
    low, high = price_range(predictions["predicted_rate"], margin)
    predictions.assign(low=low.round(2), high=high.round(2)).to_csv("prediction_ranges.csv", index=False)
    print(f"\nFinal margin: {np.exp(-margin) - 1:+.1%} to {np.exp(margin) - 1:+.1%} (saved prediction_ranges.csv)")
