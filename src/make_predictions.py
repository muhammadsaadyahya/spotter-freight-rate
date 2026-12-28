"""Train the chosen model on all of Jan-Oct, then predict validation and December loads.

Run from the repo root:  python src/make_predictions.py
"""
import pandas as pd

from common import is_outlier, load
from models import COORDS, final_model

DECEMBER = "data/december_chart_inputs.csv"


def december_loads(train, valid):
    """The 31 chart rows, plus the inputs their file does not have."""
    december = pd.read_csv(DECEMBER, parse_dates=["date"])
    # market_index: that day's median across the validation loads (observed, not forecast).
    december["market_index"] = december["date"].map(valid.groupby("date")["market_index"].median())
    december["jump_level"] = december["date"].map(valid.groupby("date")["jump_level"].first())
    # Coordinates: every city has one fixed location in the training data.
    for column in COORDS:
        city = column.split("_")[0]                      # "pickup" or "delivery"
        december[column] = december[city].map(train.groupby(city)[column].first())
    return december


if __name__ == "__main__":
    train = load("data/train_test.csv")
    valid = load("data/validation.csv", earlier=train)
    model = final_model().fit(train[~is_outlier(train, train)])

    # 1. The 12,000 validation loads, in the template's order.
    template = pd.read_csv("data/validation_predictions_template.csv")
    rates = model.predict(valid).round(2)
    rates.index = valid["load_id"]
    template["predicted_rate"] = template["load_id"].map(rates)
    template.to_csv("validation_predictions.csv", index=False)

    # 2. The December chart: fill predicted_rate and keep the file's other columns as they were.
    chart = pd.read_csv(DECEMBER)
    chart["predicted_rate"] = model.predict(december_loads(train, valid)).round(2)
    chart.to_csv(DECEMBER, index=False)

    print(f"Validation: {len(template):,} predictions, ${template['predicted_rate'].min():,.0f} "
          f"to ${template['predicted_rate'].max():,.0f}")
    print(f"December: ${chart['predicted_rate'].min():,.0f} to ${chart['predicted_rate'].max():,.0f}")
