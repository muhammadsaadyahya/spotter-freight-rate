"""What do the extreme prices look like, compared with the price the model expects?

The model never trains on them, so its prediction is a fair "expected price".

Run from the repo root:  python src/extreme_prices.py
"""
import pandas as pd
from scipy.stats import chi2_contingency

from common import is_outlier, load
from models import final_model

data = load("data/train_test.csv")
extreme = is_outlier(data, data)
data["expected"] = final_model().fit(data[~extreme]).predict(data)
data["ratio"] = data["posted_rate"] / data["expected"]
loads = data[extreme]
high, low = loads[loads["ratio"] > 1], loads[loads["ratio"] < 1]

print(f"Too high: {len(high)} loads, {high['ratio'].min():.2f}x to {high['ratio'].max():.2f}x")
print(f"Too low:  {len(low)} loads, {low['ratio'].min():.2f}x to {low['ratio'].max():.2f}x "
      f"(divided by {1 / low['ratio'].max():.2f} to {1 / low['ratio'].min():.2f})")

print("\nLoads within 3% of an exact multiple")
for multiple in [0.1, 0.5, 2, 10]:
    print(f"  {multiple}x: {((loads['ratio'] / multiple - 1).abs() < 0.03).sum()}")
print(f"Total under $10, as if a rate per mile was entered: {(loads['posted_rate'] < 10).sum()}")
print(f"Ratio close to the distance, as if a total was entered per mile: "
      f"{((loads['ratio'] / loads['distance'] - 1).abs() < 0.1).sum()}")
whole = (data["posted_rate"] * 100).round() % 100 == 0
print(f"Whole-dollar prices: extreme {whole[extreme].mean():.1%}, normal {whole[~extreme].mean():.1%}")

# A p-value above 0.05 means the differences between groups could easily be chance.
print("\nShare of extreme prices by group (overall 1.4%)")
groups = {"month": data["date"].dt.month, "weekday": data["date"].dt.dayofweek,
          "equipment": data["equipment"], "distance band": data["band"],
          "pickup city": data["pickup"], "delivery city": data["delivery"]}
for name, group in groups.items():
    share = extreme.groupby(group).mean()
    p_value = chi2_contingency(pd.crosstab(group, extreme))[1]
    print(f"  {name}: {share.min():.1%} to {share.max():.1%}, p = {p_value:.3f}")

# In these months quote_signal closely tracks the normal rate per mile.
quote = pd.read_csv("data/train_test.csv")["quote_signal"]
copies = extreme & data["date"].dt.month.isin([1, 2, 3, 6, 9])
expected_rpm = data["expected"] / data["distance"]
print(f"\nquote_signal on {copies.sum()} extreme loads: correlation with the expected rate per mile "
      f"{quote[copies].corr(expected_rpm[copies], method='spearman'):.2f}, "
      f"with the posted one {quote[copies].corr(data.loc[copies, 'rpm'], method='spearman'):.2f}")
