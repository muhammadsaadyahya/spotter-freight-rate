"""A monitoring check that would have caught the change in quote_signal.

For each month, compare how every input relates to distance with how it did in Jan-Mar.
It needs no prices, so it also works on new loads before their real rates are known.

Run from the repo root:  python src/drift_check.py
"""
import pandas as pd

INPUTS = ["weight", "market_index", "quote_signal",
          "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
LIMIT = 0.3   # alert if a correlation moves by more than this


def link_to_distance(df):
    return pd.Series({c: df[c].corr(df["distance"], method="spearman") for c in INPUTS})


loads = pd.concat([pd.read_csv("data/train_test.csv", parse_dates=["date"]),
                   pd.read_csv("data/validation.csv", parse_dates=["date"])])
loads["weight"] = loads["weight"].abs()
month = loads["date"].dt.month
reference = link_to_distance(loads[month <= 3])

for m in range(4, 13):
    now = link_to_distance(loads[month == m])
    alerts = now[(now - reference).abs() > LIMIT]
    text = ", ".join(f"{name} moved from {reference[name]:+.2f} to {value:+.2f}" for name, value in alerts.items())
    print(f"month {m}: {'ALERT ' + text if text else 'ok'}")
first_day = loads[loads["date"] == "2025-04-01"]
print(f"April 1 alone ({len(first_day)} loads): quote_signal at {link_to_distance(first_day)['quote_signal']:+.2f}")
