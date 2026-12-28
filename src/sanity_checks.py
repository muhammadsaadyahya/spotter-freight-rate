"""Check the final predictions against prices seen in training.

Run from the repo root, after make_predictions.py:  python src/sanity_checks.py
"""
import pandas as pd

from common import is_outlier, load

train = load("data/train_test.csv")
train = train[~is_outlier(train, train)]
valid = load("data/validation.csv")
predictions = pd.read_csv("validation_predictions.csv")
valid = valid.merge(predictions, on="load_id", validate="one_to_one")
valid["rpm"] = valid["predicted_rate"] / valid["distance"]
chart = pd.read_csv("data/december_chart_inputs.csv")["predicted_rate"]

print(f"1. Predictions: {len(valid):,}, missing {valid['predicted_rate'].isna().sum()}, "
      f"zero or negative {(valid['predicted_rate'] <= 0).sum()}")

print("\n2. Training prices against validation predictions")
points = [0, .01, .05, .25, .5, .75, .95, .99, 1]
print(pd.DataFrame({"train rate $": train["posted_rate"].quantile(points).round(0),
                    "predicted rate $": valid["predicted_rate"].quantile(points).round(0),
                    "train $/mile": train["rpm"].quantile(points).round(2),
                    "predicted $/mile": valid["rpm"].quantile(points).round(2)}).to_string())
print("\n   median $/mile by equipment")
print(pd.DataFrame({"train": train.groupby("equipment")["rpm"].median(),
                    "train Sep-Oct": train[train["date"].dt.month >= 9].groupby("equipment")["rpm"].median(),
                    "predicted": valid.groupby("equipment")["rpm"].median()}).round(2).to_string())


def similar(df):
    """Dry Van loads close to the chart's 360 miles and 32,000 lb."""
    return df[(df["equipment"] == "Dry Van") & df["distance"].between(340, 380)
              & df["weight"].between(27_000, 37_000)]


print("\n3. December chart against similar loads (Dry Van, 340-380 mi, 27,000-37,000 lb)")
december = similar(valid[valid["date"].dt.month == 12])
for name, rates in [("chart", chart),
                    ("our Dec predictions, similar loads", december["predicted_rate"]),
                    ("real Jan-Oct prices, similar loads", similar(train)["posted_rate"]),
                    ("real September prices, similar loads", similar(train[train["date"].dt.month == 9])["posted_rate"])]:
    print(f"   {name}: n={len(rates)}, median ${rates.median():,.0f}, "
          f"5th-95th percentile ${rates.quantile(.05):,.0f}-${rates.quantile(.95):,.0f}")
for name, df, rate in [("train, real price", train, "posted_rate"), ("validation, our prediction", valid, "predicted_rate")]:
    lane = df[(df["pickup"] == "Lexington") & (df["delivery"] == "Fort Wayne") & (df["equipment"] == "Dry Van")]
    print(f"\n   Lexington to Fort Wayne, Dry Van, last loads ({name})")
    print(lane[["date", "distance", "weight", rate]].tail(8).to_string(index=False))
