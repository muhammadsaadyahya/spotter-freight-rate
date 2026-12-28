"""Price one load from the command line and show what drives the price. Example:

python predict.py --pickup Lexington --delivery "Fort Wayne" --distance 360 --equipment "Dry Van" --weight 32000 --date 2025-12-15
"""
import argparse
import sys

import pandas as pd

sys.path.insert(0, "src")
from common import is_outlier, load
from error_analysis import fold_errors
from explain import explain, show
from intervals import price_range, range_margin
from models import EQUIPMENT, final_model
from validate import time_folds

parser = argparse.ArgumentParser(description="Price one freight load.")
parser.add_argument("--pickup", required=True)
parser.add_argument("--delivery", required=True)
parser.add_argument("--distance", required=True, type=float, help="miles")
parser.add_argument("--equipment", required=True, choices=EQUIPMENT)
parser.add_argument("--weight", required=True, type=float, help="pounds")
parser.add_argument("--date", required=True, type=pd.Timestamp, help="YYYY-MM-DD")
parser.add_argument("--market-index", type=float, help="default: that day's median in the data")
args = parser.parse_args()
if args.distance <= 0 or args.weight <= 0:
    parser.error("distance and weight must be above 0")

train = load("data/train_test.csv")
known = pd.concat([train, load("data/validation.csv", earlier=train)])


def coordinates(side, city):
    match = known[known[side] == city]
    if match.empty:
        parser.error(f"unknown {side} city: {city}")
    return {f"{side}_lat": match[f"{side}_lat"].iloc[0], f"{side}_lon": match[f"{side}_lon"].iloc[0]}


market_index = args.market_index
if market_index is None:
    market_index = known.loc[known["date"] == args.date, "market_index"].median()
    if pd.isna(market_index):
        parser.error("no market_index for this date, so please give --market-index")

# Past market jumps still count, so take the level on this date or the last one before it.
levels = known.groupby("date")["jump_level"].first()
jump = levels[levels.index <= args.date].iloc[-1] if args.date >= levels.index[0] else 0.0

one_load = pd.DataFrame([{"pickup": args.pickup, "delivery": args.delivery, "distance": args.distance,
                          "equipment": args.equipment, "weight": args.weight, "date": args.date,
                          "market_index": market_index, "jump_level": jump,
                          **coordinates("pickup", args.pickup), **coordinates("delivery", args.delivery)}])
model = final_model().fit(train[~is_outlier(train, train)])
price = model.predict(one_load).iloc[0]
low, high = price_range(price, range_margin(fold_errors(time_folds(train))))

print(f"\n{args.pickup} to {args.delivery}, {args.distance:,.0f} miles, {args.equipment}, "
      f"{args.weight:,.0f} lb, {args.date.date()}")
show(explain(model, train, one_load), args.distance)
print(f"\nLikely range (holds about 80% of prices): ${low:,.0f} to ${high:,.0f}")
if args.pickup not in set(train["pickup"]) or args.delivery not in set(train["delivery"]):
    print("Note: a city is new to the model, so expect a slightly larger error.")
