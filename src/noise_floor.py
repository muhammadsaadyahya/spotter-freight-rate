"""How low could the error go? An estimate from near-identical loads.

Two loads on the same lane, equipment and day, with similar weight, should cost the same.
Any price gap left between them is random, and no model with these inputs can predict it.

Run from the repo root:  python src/noise_floor.py
"""
import numpy as np

from common import is_outlier, load
from error_analysis import fold_errors
from models import final_model
from validate import time_folds

MAX_WEIGHT_GAP = 5_000


def floor(gap):
    """Turn log-price gaps between twins into the average % error of a perfect model.

    A gap holds the noise of two loads, so divide its variance by 2. For bell-shaped
    noise, the average absolute error is sqrt(2 / pi) = 0.8 times the standard deviation.
    """
    return np.sqrt((gap ** 2).mean() / 2) * np.sqrt(2 / np.pi) * 100


data = load("data/train_test.csv")
loads = data[~is_outlier(data, data) & data["weight"].notna()].copy()
model = final_model().fit(data[~is_outlier(data, data)])
loads["raw"] = np.log(loads["rpm"])
# Removing the model's estimate takes out small known differences, such as 800 lb of weight.
loads["adjusted"] = np.log(loads["posted_rate"] / model.predict(loads))

keys = ["pickup", "delivery", "equipment", "date"]
pairs = loads.merge(loads, on=keys, suffixes=("", "_2"))
pairs = pairs[(pairs["load_id"] < pairs["load_id_2"])
              & ((pairs["weight"] - pairs["weight_2"]).abs() <= MAX_WEIGHT_GAP)]
gaps = {name: pairs[name] - pairs[f"{name}_2"] for name in ["raw", "adjusted"]}

# Resample the pairs to see how uncertain the estimate is.
rng = np.random.default_rng(0)
values = gaps["adjusted"].to_numpy()
low, high = np.percentile([floor(rng.choice(values, len(values))) for _ in range(1000)], [2.5, 97.5])

errors = fold_errors(time_folds(data))
ours = errors.loc[~errors["outlier"], "percent"].abs().mean()
print(f"Near-identical pairs: {len(pairs)}")
print(f"Noise floor, raw prices: {floor(gaps['raw']):.2f}%")
print(f"Noise floor, after small known differences: {floor(gaps['adjusted']):.2f}% (95% range {low:.2f}-{high:.2f}%)")
print(f"Final model on unseen months: {ours:.2f}%")
