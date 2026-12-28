"""Step 3: Ridge and gradient boosting. Both predict log(rate per mile)."""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
QUARTER_END = [f"quarter_end_{name}" for name in EQUIPMENT]


def make_features(df, weight_median, market=True, coords=True, calendar=True, quarter_end=True,
                  climb_by_equipment=True, jumps=True):
    """Turn loads into model inputs. No price information is used here."""
    X = pd.DataFrame({
        "log_distance": np.log(df["distance"]),
        "weight": df["weight"].fillna(weight_median),
        "equipment": df["equipment"].map(EQUIPMENT.index),
        "day_of_week": df["date"].dt.dayofweek,
    })
    if market:
        X["market_index"] = df["market_index"]
    if market and jumps:
        X["jump_level"] = df["jump_level"]
    if coords:
        X[COORDS] = df[COORDS]
    if calendar:
        date = df["date"].dt
        # Slow drift in price level, as a straight line through the year.
        X["trend"] = (df["date"] - pd.Timestamp("2025-01-01")).dt.days
    if calendar and quarter_end:
        # Prices climb through the last month of each quarter, then reset.
        # 0 in other months; rises from near 0 to 1 through Mar, Jun, Sep and Dec.
        climb = np.where(date.month % 3 == 0, date.day / date.days_in_month, 0)
        if climb_by_equipment:
            # One column per equipment type, because Flatbed prices climb more than the others.
            for column, name in zip(QUARTER_END, EQUIPMENT):
                X[column] = climb * (df["equipment"] == name)
        else:
            X["quarter_end"] = climb      # trees find the equipment difference themselves
    return X


def ridge(X):
    """Linear model. Curves (splines) let distance, weight and location have a bent effect."""
    curved = [c for c in X if c in ["log_distance", "weight"] + COORDS]
    categories = ["equipment", "day_of_week"]
    straight = [c for c in X if c not in curved + categories]
    return make_pipeline(
        make_column_transformer((SplineTransformer(n_knots=6), curved),
                                (OneHotEncoder(handle_unknown="ignore"), categories),
                                (StandardScaler(), straight)),
        Ridge(alpha=1.0))


def boosting(X, loss="squared_error"):
    """Many small decision trees, each correcting the ones before it."""
    return HistGradientBoostingRegressor(
        loss=loss, learning_rate=0.1, max_iter=200, max_leaf_nodes=15,
        min_samples_leaf=40, random_state=0,
        categorical_features=[c == "equipment" for c in X])


class RateModel:
    """Fits log(rate per mile), then converts back: rate = exp(prediction) * distance.

    With lane_history=True, each lane also gets a small correction: the average error the
    model made on that lane in training. Dividing by (loads + 5) keeps it small for lanes
    with few loads, and a lane never seen before gets no correction.
    """

    def __init__(self, build, lane_history=False, **feature_options):
        self.build = build
        self.lane_history = lane_history
        self.options = feature_options

    def features(self, df):
        return make_features(df, self.weight_median, **self.options)

    def fit(self, train):
        self.weight_median = train["weight"].median()
        X = self.features(train)
        target = np.log(train["rpm"])
        self.model = self.build(X).fit(X, target)
        if self.lane_history:
            error = target - self.model.predict(X)
            lanes = error.groupby([train["pickup"], train["delivery"]]).agg(["sum", "count"])
            self.lane_effect = (lanes["sum"] / (lanes["count"] + 5)).rename("lane_effect")
        return self

    def predict(self, df):
        X = self.features(df)
        log_rpm = pd.Series(self.model.predict(X), index=df.index)
        if self.lane_history:
            log_rpm += df.join(self.lane_effect, on=["pickup", "delivery"])["lane_effect"].fillna(0)
        return np.exp(log_rpm) * df["distance"]

    def __call__(self, train, test):
        """Fit then predict, so it plugs into validate.evaluate like a baseline."""
        return self.fit(train).predict(test)


def final_model(**feature_options):
    """The setup chosen in compare.py."""
    return RateModel(ridge, lane_history=True, **feature_options)
