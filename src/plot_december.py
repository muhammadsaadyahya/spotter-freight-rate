"""Report figure: the December chart with and without the quarter-end climb.

Both lines use the same trained model. The second one sets the quarter-end input to 0,
so the gap between the lines is exactly what that assumption adds.

Run from the repo root:  python src/plot_december.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import is_outlier, load
from models import QUARTER_END, final_model, make_features
from make_predictions import december_loads

train = load("data/train_test.csv")
december = december_loads(train, load("data/validation.csv", earlier=train))
model = final_model().fit(train[~is_outlier(train, train)])

X = make_features(december, model.weight_median)
effect = model.model.predict(X) - model.model.predict(X.assign(**dict.fromkeys(QUARTER_END, 0)))
with_climb = model.predict(december)
without_climb = with_climb / np.exp(effect)
print(f"with: ${with_climb.min():,.0f} to ${with_climb.max():,.0f}   "
      f"without: ${without_climb.min():,.0f} to ${without_climb.max():,.0f}   "
      f"gap on Dec 31: ${with_climb.iloc[-1] - without_climb.iloc[-1]:,.0f}")

days = december["date"].dt.day
fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=200)
for rates, color, label in [(with_climb, "#257de0", "With quarter-end\nclimb (submitted)"),
                            (without_climb, "#f47230", "Without it")]:
    ax.plot(days, rates, color=color, linewidth=2)
    ax.text(31.5, rates.iloc[-1], f"{label}\n${rates.iloc[-1]:,.0f}", va="center",
            fontsize=9, color="#191919")
ax.set_xlim(1, 38)
ax.set_xticks([1, 5, 10, 15, 20, 25, 31])
ax.set_xlabel("Day in December 2025", color="#666666", x=0.4)
ax.set_ylabel("Predicted rate ($)", color="#666666")
ax.set_title("What the quarter-end assumption adds to December", loc="left",
             fontsize=12, fontweight="bold")
ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(length=0, colors="#666666")
fig.tight_layout()
fig.savefig("report/december_with_without.png")
