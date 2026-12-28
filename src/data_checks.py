"""Step 1: data checks. Prints findings only; it changes no files.

Run from the repo root:  python src/data_checks.py
"""
import numpy as np
import pandas as pd

train = pd.read_csv("data/train_test.csv", parse_dates=["date"])
valid = pd.read_csv("data/validation.csv", parse_dates=["date"])

# Rate per mile (rpm) removes most of the distance effect, so loads are comparable.
train["rpm"] = train["posted_rate"] / train["distance"]

# "Typical" rpm for similar loads: same equipment and distance band.
bands = pd.cut(train["distance"], [0, 250, 500, 1000, 2000, 4000])
typical = train.groupby(["equipment", bands], observed=True)["rpm"].transform("median")
train["ratio"] = train["rpm"] / typical  # 1.0 = normal price
normal = train["ratio"].between(0.5, 2.0)


def title(text):
    print(f"\n=== {text} ===")


title("1. Size, dates, duplicates, missing values")
for name, df in [("train", train), ("validation", valid)]:
    repeats = df.drop(columns="load_id").duplicated().sum()
    print(f"{name}: {len(df):,} rows, {df['date'].min().date()} to {df['date'].max().date()}, "
          f"duplicate ids {df['load_id'].duplicated().sum()}, duplicate rows {repeats}, "
          f"missing weight {df['weight'].isna().sum()}, "
          f"missing market_index {df['market_index'].isna().sum()}")

title("2. Price outliers (rpm / typical rpm for similar loads)")
print(f"below 0.5x: {(train['ratio'] < 0.5).sum()}   above 2x: {(train['ratio'] > 2).sum()}   "
      f"share: {(~normal).mean():.2%}")
print(f"all other rows sit between {train.loc[normal, 'ratio'].min():.2f}x "
      f"and {train.loc[normal, 'ratio'].max():.2f}x")

title("3. Negative weights: is it only a flipped sign?")
print(f"negative: train {(train['weight'] < 0).sum()}, validation {(valid['weight'] < 0).sum()}")
ok = train[normal & train["weight"].notna()]
for name, part in [("positive", ok[ok["weight"] > 0]), ("negative", ok[ok["weight"] < 0])]:
    corr = part["weight"].abs().corr(part["ratio"])
    print(f"  {name}: |weight| range {part['weight'].abs().min():,.0f}-{part['weight'].abs().max():,.0f}, "
          f"corr(|weight|, price ratio) = {corr:.2f}")

title("4. quote_signal: correlation with the target's rate per mile, by month")
month = train["date"].dt.month
by_month = train[normal].groupby(month[normal]).apply(
    lambda g: pd.Series({"corr_with_rpm": g["quote_signal"].corr(g["rpm"], method="spearman"),
                         "corr_with_distance": g["quote_signal"].corr(g["distance"], method="spearman")}))
print(by_month.round(2).to_string())
print("validation has no rates, so only the distance correlation can be checked there:")
for m, g in valid.groupby(valid["date"].dt.month):
    print(f"  month {m}: corr_with_distance = {g['quote_signal'].corr(g['distance'], method='spearman'):.2f}")

title("5. Coordinates: does 'distance' agree with the given or the real locations?")


def miles(lat1, lon1, lat2, lon2):
    """Straight-line (haversine) distance in miles."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


REAL = {"Baltimore": (39.29, -76.61), "Richmond": (37.54, -77.44), "Philadelphia": (39.95, -75.17),
        "Dallas": (32.78, -96.80), "Houston": (29.76, -95.37), "Phoenix": (33.45, -112.07),
        "Atlanta": (33.75, -84.39), "Los Angeles": (34.05, -118.24), "Boston": (42.36, -71.06),
        "Kansas City": (39.10, -94.58), "Detroit": (42.33, -83.05), "Memphis": (35.15, -90.05)}
sub = train[train["pickup"].isin(REAL) & train["delivery"].isin(REAL)]
given = sub["distance"] / miles(sub["pickup_lat"], sub["pickup_lon"], sub["delivery_lat"], sub["delivery_lon"])
p = np.array([REAL[c] for c in sub["pickup"]])
d = np.array([REAL[c] for c in sub["delivery"]])
real = sub["distance"] / miles(p[:, 0], p[:, 1], d[:, 0], d[:, 1])
print(f"distance / straight line, 12 large cities, {len(sub)} loads (small spread = consistent)")
for name, r in [("given coordinates", given), ("real coordinates", real)]:
    print(f"  {name}: median {r.median():.2f}, 5th-95th percentile {r.quantile(.05):.2f}-{r.quantile(.95):.2f}")

title("6. Lanes and cities not seen in training")
lane_t = train["pickup"] + " > " + train["delivery"]
lane_v = valid["pickup"] + " > " + valid["delivery"]
known = set(train["pickup"]) | set(train["delivery"])
new = sorted((set(valid["pickup"]) | set(valid["delivery"])) - known)
has_new_city = valid["pickup"].isin(new) | valid["delivery"].isin(new)
new_lane = ~lane_v.isin(set(lane_t))
print(f"new cities ({len(new)}): {', '.join(new)}")
print(f"validation loads on a new lane: {new_lane.mean():.2%}, "
      f"touching a new city: {has_new_city.mean():.2%}, "
      f"new lane between known cities: {(new_lane & ~has_new_city).sum()} loads")

title("7. market_index: a daily value, and is December covered?")
all_loads = pd.concat([train, valid])
daily = all_loads.groupby("date")["market_index"].agg(["median", "std", "count"])
print(f"typical spread within one day {daily['std'].median():.3f}, "
      f"spread between days {daily['median'].std():.3f}")
price_by_day = train[normal].groupby("date")["ratio"].median()
print(f"corr(daily market_index, daily price ratio) = {price_by_day.corr(daily['median']):.2f}")
dec = daily.loc["2025-12-01":"2025-12-31"]
print(f"December days with market_index in validation.csv: {len(dec)} of 31, "
      f"at least {dec['count'].min()} loads per day, daily median {dec['median'].min():.2f}-{dec['median'].max():.2f}")
