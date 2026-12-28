"""Where does the final model fail? Errors by segment, and one residual chart.

Run from the repo root:  python src/error_analysis.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import is_outlier, load
from models import final_model
from validate import hidden_city_folds, time_folds


def fold_errors(folds, **options):
    """Final-model predictions for every test load, with the error in dollars and percent."""
    parts = []
    for name, train, test in folds:
        train = train[~is_outlier(train, train)]
        test = test.assign(fold=name, outlier=is_outlier(test, train),
                           predicted=final_model(**options).fit(train).predict(test))
        parts.append(test)
    result = pd.concat(parts)
    result["error"] = result["predicted"] - result["posted_rate"]
    result["percent"] = result["error"] / result["posted_rate"] * 100
    return result


def summarise(df, by):
    """MAE, MAPE and average error (negative = priced too low) for each group."""
    groups = df.groupby(by, observed=True)
    return pd.DataFrame({"loads": groups.size(),
                         "MAE $": groups["error"].apply(lambda e: e.abs().mean()).round(1),
                         "MAPE %": groups["percent"].apply(lambda e: e.abs().mean()).round(2),
                         "average error %": groups["percent"].mean().round(2)})


if __name__ == "__main__":
    data = load("data/train_test.csv")
    every = fold_errors(time_folds(data))
    normal = every[~every["outlier"]]

    hidden = fold_errors(hidden_city_folds(data))
    late = normal[normal["date"].dt.month >= 9]          # same months as the hidden-city test
    cities = pd.concat([late.assign(cities="seen in training"),
                        hidden[~hidden["outlier"]].assign(cities="new (hidden)")])

    band_names = normal["band"].map({0: "a) under 250 mi", 1: "b) 250-500 mi", 2: "c) 500-1,000 mi",
                                     3: "d) 1,000-2,000 mi", 4: "e) over 2,000 mi"})
    tables = {"equipment": summarise(normal, "equipment"),
              "distance": summarise(normal, band_names),
              "month": summarise(normal, normal["date"].dt.month),
              "test period": summarise(normal, "fold"),
              "cities (Sep-Oct)": summarise(cities, "cities")}
    for name, table in tables.items():
        print(f"\nBy {name}, no outliers\n{table.rename_axis(None).to_string()}")
    pd.concat(tables, names=["segment", "group"]).to_csv("report/error_by_segment.csv")

    typical = normal["posted_rate"]
    outliers = every[every["outlier"]]
    print(f"\nTypical load: median ${typical.median():,.0f}, mean ${typical.mean():,.0f}")
    print(f"Outliers: {len(outliers) / len(every):.1%} of loads, "
          f"{outliers['error'].abs().sum() / every['error'].abs().sum():.0%} of all dollar error")

    # Residual chart: each day's average error, before and after adding the jump level.
    # Random errors would hug the zero line.
    before = fold_errors(time_folds(data), jumps=False)
    before = before[~before["outlier"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=200)
    ax.axhline(0, color="#666666", linewidth=0.8)
    for name, part in normal.groupby("fold", sort=False):
        old = before[before["fold"] == name].groupby("date")["percent"].mean()
        daily = part.groupby("date")["percent"].mean()
        first = name == normal["fold"].iloc[0]
        ax.plot(old.index, old, color="#f47230", linewidth=1.5, label="Without the jump level" if first else None)
        ax.plot(daily.index, daily, color="#257de0", linewidth=2, label="Final model" if first else None)
        ax.axvline(daily.index[0], color="#bbbbbb", linewidth=0.8, linestyle=":")
        ax.text(daily.index[0], 2.6, f" {name.capitalize()}", fontsize=8.5, color="#666666")
    ax.set_ylim(-3, 3)
    ax.set_yticks([-2, -1, 0, 1, 2], ["-2%", "-1%", "0", "+1%", "+2%"])
    ax.set_ylabel("Average error (+ = too high)", color="#666666")
    ax.set_title("Remembering market jumps keeps the error near zero",
                 loc="left", fontsize=11, fontweight="bold")
    ax.legend(loc="lower left", ncols=2, frameon=False, fontsize=8.5)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, colors="#666666")
    fig.tight_layout()
    fig.savefig("report/error_by_day.png")
