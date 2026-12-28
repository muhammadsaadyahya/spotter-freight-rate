"""Report figure: permutation importance for the final model.

Train on Jan-Aug. Then shuffle one input at a time in Sep-Oct and see how much worse
the rate-per-mile error gets. A big rise means the model relies on that input.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import is_outlier, load
from models import COORDS, QUARTER_END, final_model, make_features

GROUPS = {"Distance": ["log_distance"], "Equipment": ["equipment"], "Weight": ["weight"],
          "City locations": COORDS, "market_index": ["market_index"], "Market jumps": ["jump_level"],
          "Quarter-end climb": QUARTER_END, "Yearly trend": ["trend"],
          "Day of week": ["day_of_week"]}

data = load("data/train_test.csv")
early = data["date"].dt.month <= 8
train = data[early]
train = train[~is_outlier(train, train)]
test = data[~early]
test = test[~is_outlier(test, train)]

model = final_model().fit(train)
X = make_features(test, model.weight_median)
actual = np.log(test["rpm"])


def error(X):
    """Average error of log rate per mile, in percent (roughly the percentage error)."""
    return np.abs(model.model.predict(X) - actual).mean() * 100


rng = np.random.default_rng(0)
rise = {}
for name, columns in GROUPS.items():
    scores = []
    for _ in range(5):
        shuffled = X.copy()
        shuffled[columns] = X[columns].to_numpy()[rng.permutation(len(X))]
        scores.append(error(shuffled) - error(X))
    rise[name] = np.mean(scores)
rise = pd.Series(rise).sort_values()
print(rise.round(2).to_string())

fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=200)
ax.barh(rise.index, rise, color="#257de0", height=0.6)
for y, value in enumerate(rise):
    ax.text(max(value, 0) + rise.max() * 0.01, y, f"{value:.1f}", va="center", fontsize=9, color="#191919")
ax.set_title("What the model relies on to set the rate per mile", loc="left",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Rise in error when shuffled (percentage points)", color="#666666")
ax.spines[["top", "right", "bottom"]].set_visible(False)
ax.set_xticks([])
ax.tick_params(length=0, colors="#444444")
fig.tight_layout()
fig.savefig("report/feature_importance.png")
