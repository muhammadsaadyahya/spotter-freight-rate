"""Three simple baselines. Each predicts a median rate per mile, times distance."""


def global_median(train, test):
    return test["distance"] * train["rpm"].median()


def equipment_band(train, test):
    """Median rate per mile for the same equipment and distance band."""
    medians = train.groupby(["equipment", "band"])["rpm"].median().rename("pred")
    return test["distance"] * test.join(medians, on=["equipment", "band"])["pred"]


def lane_equipment(train, test, min_loads=3):
    """Median for the same lane and equipment; falls back to equipment + band.

    The fallback covers lanes with fewer than `min_loads` past loads, including new ones.
    """
    keys = ["pickup", "delivery", "equipment"]
    stats = train.groupby(keys)["rpm"].agg(["median", "count"])
    medians = stats.loc[stats["count"] >= min_loads, "median"].rename("pred")
    lane_prediction = test["distance"] * test.join(medians, on=keys)["pred"]
    return lane_prediction.fillna(equipment_band(train, test))


BASELINES = {"1 global median": global_median,
             "2 equipment + distance band": equipment_band,
             "3 lane + equipment": lane_equipment}
