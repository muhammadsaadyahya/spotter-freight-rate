"""Report figure: how quote_signal's link to price flips from month to month."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import is_outlier, load

data = load("data/train_test.csv")
data["quote_signal"] = pd.read_csv("data/train_test.csv")["quote_signal"]  # load() drops it
data = data[~is_outlier(data, data)]
corr = pd.Series({m: g["quote_signal"].corr(g["rpm"], method="spearman")
                  for m, g in data.groupby(data["date"].dt.month)})

labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"]
colors = ["#257de0" if c > 0 else "#ec4647" for c in corr]
fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=200)
ax.bar(labels, corr, color=colors, width=0.6)
for x, c in enumerate(corr):
    ax.text(x, c + (0.06 if c > 0 else -0.06), f"{c:+.2f}", ha="center",
            va="bottom" if c > 0 else "top", fontsize=9, color="#191919")
ax.axhline(0, color="#666666", linewidth=0.8)
ax.set_ylim(-1.25, 1.25)
ax.set_yticks([-1, 0, 1])
ax.set_ylabel("Correlation with rate per mile", color="#666666")
ax.set_title("quote_signal tracks price, but its direction flips by month",
             loc="left", fontsize=12, fontweight="bold")
ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
ax.tick_params(length=0, colors="#666666")
fig.tight_layout()
fig.savefig("report/quote_signal_by_month.png")
print(corr.round(2).to_dict())
