"""Check: are the calendar features visible in Jan-Jun alone, and do they hold in Sep-Oct?

We first saw these patterns using all of Jan-Oct, so this repeats the search without
the later months.

Run from the repo root:  python src/robustness.py
"""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from common import is_outlier, load, metrics
from models import COORDS, final_model, make_features


def daily_price_level(df):
    """Price level of each day, in percent, after removing load features and market_index.

    One regression where every date gets its own effect. The date effects are the answer.
    """
    X = make_features(df, df["weight"].median(), calendar=False, jumps=False).drop(columns="day_of_week")
    X["weight"] = X["weight"] / 10_000
    X["date"] = df["date"]
    model = make_pipeline(
        make_column_transformer((OneHotEncoder(), ["date"]),
                                (SplineTransformer(n_knots=6), ["log_distance"] + COORDS),
                                (OneHotEncoder(), ["equipment"]),
                                remainder="passthrough"),
        Ridge(alpha=1.0)).fit(X, np.log(df["rpm"]))
    dates = np.sort(df["date"].unique())
    return pd.Series(model[-1].coef_[:len(dates)] * 100, index=pd.DatetimeIndex(dates))


if __name__ == "__main__":
    data = load("data/train_test.csv")
    month = data["date"].dt.month
    early = data[month <= 6]
    early = early[~is_outlier(early, early)]
    late = data[month >= 9]
    late = late[~is_outlier(late, early)]

    print("1. Jan-Jun only: price change within each month (last 5 days minus first 5 days)")
    level = daily_price_level(early)
    for m, days in level.groupby(level.index.month):
        print(f"   month {m}: {days.iloc[-5:].mean() - days.iloc[:5].mean():+.1f}%")
    april_drop = level["2025-04-01":"2025-04-05"].mean() - level["2025-03-27":"2025-03-31"].mean()
    print(f"   change from the end of March to the start of April: {april_drop:+.1f}%")

    print("\n2. Train on Jan-Jun, score Sep-Oct (no outliers)")
    versions = {"both calendar features": {}, "trend only": {"quarter_end": False},
                "no calendar features": {"calendar": False}}
    for name, options in versions.items():
        predicted = final_model(**options).fit(early).predict(late)
        score = metrics(late["posted_rate"], predicted)
        sep = late["date"].dt.month == 9
        error = (predicted - late["posted_rate"])
        print(f"   {name}: MAE ${score['MAE']:.1f}, RMSE ${score['RMSE']:.1f}, MAPE {score['MAPE']:.2f}% "
              f"(Sep ${error[sep].abs().mean():.1f}, Oct ${error[~sep].abs().mean():.1f}), "
              f"average error ${error.mean():+.1f}")
