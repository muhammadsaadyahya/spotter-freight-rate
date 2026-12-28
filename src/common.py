"""Shared helpers: loading, cleaning, the outlier rule and the metrics."""
import numpy as np
import pandas as pd

DISTANCE_BANDS = [0, 250, 500, 1000, 2000, np.inf]


def load(path):
    """Read a load file and fix the known data problems."""
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.drop(columns="quote_signal")          # its link to price flips sign by month
    df["weight"] = df["weight"].abs()             # negative weights are flipped signs
    # market_index is close to one value per day, so a gap takes that day's median.
    # This uses only the input column, never the price.
    daily = df.groupby("date")["market_index"].transform("median")
    df["market_index"] = df["market_index"].fillna(daily)
    df["band"] = pd.cut(df["distance"], DISTANCE_BANDS, labels=False)
    if "posted_rate" in df:
        df["rpm"] = df["posted_rate"] / df["distance"]
    return df


def is_outlier(df, reference):
    """True if rate per mile is under half or over double the median for similar loads.

    "Similar" = same equipment and distance band. The medians come from `reference`
    (always the training part), so test prices never influence the rule.
    """
    typical = reference.groupby(["equipment", "band"])["rpm"].median().rename("typical")
    ratio = df["rpm"] / df.join(typical, on=["equipment", "band"])["typical"]
    return (ratio < 0.5) | (ratio > 2)


def metrics(actual, predicted):
    error = predicted - actual
    return {"MAE": error.abs().mean(),
            "RMSE": np.sqrt((error ** 2).mean()),
            "MAPE": (error.abs() / actual).mean() * 100}
