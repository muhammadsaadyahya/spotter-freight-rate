"""What is quote_signal? A copy of the rate per mile, a mirror of it, or noise.

Copy:    quote_signal = rate per mile + small noise
Mirror:  quote_signal = C - rate per mile + small noise

Run from the repo root:  python src/quote_signal_check.py
"""
import numpy as np
import pandas as pd

from common import is_outlier, load
from models import final_model

data = load("data/train_test.csv")
data["quote"] = pd.read_csv("data/train_test.csv")["quote_signal"]    # load() drops it
data = data[~is_outlier(data, data)]

print("Straight line per month: quote_signal = start + slope x rate per mile")
print("month   slope   start  typical miss  verdict")
for month, loads in data.groupby(data["date"].dt.month):
    slope, start = np.polyfit(loads["rpm"], loads["quote"], 1)
    miss = (loads["quote"] - start - slope * loads["rpm"]).std()
    verdict = "copy" if slope > 0.9 else "mirror" if slope < -0.9 else "noise"
    print(f"{month:5} {slope:7.3f} {start:7.3f} {miss:13.3f}  {verdict}")

mirror = data[data["date"].dt.month.isin([4, 5, 7, 10])]
print(f"\nMirror months: C = {(mirror['quote'] + mirror['rpm']).median():.3f}")

# Nov-Dec have no real prices, so compare quote_signal with the model's predictions instead.
# October is the control: a model trained to September should still reveal the mirror there.
october = data["date"].dt.month == 10
new = load("data/validation.csv", earlier=load("data/train_test.csv"))
new["quote"] = pd.read_csv("data/validation.csv")["quote_signal"]
tests = [("October (control)", data[~october], data[october])]
tests += [(name, data, new[new["date"].dt.month == m]) for name, m in [("November", 11), ("December", 12)]]
print("\nCorrelation of quote_signal with the PREDICTED rate per mile")
for name, train, loads in tests:
    predicted = final_model().fit(train).predict(loads) / loads["distance"]
    print(f"  {name}: {loads['quote'].corr(predicted, method='spearman'):+.2f}")
