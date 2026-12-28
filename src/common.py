"""Shared helpers: loading, cleaning, the outlier rule and the metrics."""
import numpy as np
import pandas as pd

DISTANCE_BANDS = [0, 250, 500, 1000, 2000, np.inf]


JUMP_SIZE = 0.05   # a normal daily change is around 0.01, and the three jumps in 2025 are above 0.1


def jump_level(daily_index):
    """Running total of sudden jumps in market_index: 0 until the first jump, then it holds.

    Prices shift when the index jumps and stay shifted, so the model must remember it.
    Each day uses only that day and earlier days.
    """
    change = daily_index.diff()
    # The index has a weekly pattern, so compare with the usual change for that weekday so far.
    usual = change.groupby(change.index.dayofweek).transform(lambda s: s.shift(1).expanding().median())
    surprise = (change - usual).fillna(0)
    return surprise.where(surprise.abs() > JUMP_SIZE, 0).cumsum()


def load(path, earlier=None):
    """Read a load file and fix the known data problems.

    `earlier` is the data before this file, so that past jumps carry over into it.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.drop(columns="quote_signal")          # its link to price flips sign by month
    df["weight"] = df["weight"].abs()             # negative weights are flipped signs
    # market_index is close to one value per day, so a gap takes that day's median.
    # This uses only the input column, never the price.
    daily = df.groupby("date")["market_index"].transform("median")
    df["market_index"] = df["market_index"].fillna(daily)
    history = df if earlier is None else pd.concat([earlier, df])
    df["jump_level"] = df["date"].map(jump_level(history.groupby("date")["market_index"].median()))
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
