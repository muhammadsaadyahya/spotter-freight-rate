"""The quote breakdown must add up. Uses made-up loads, so no data files are needed."""
import numpy as np
import pandas as pd
import pytest

from explain import explain
from models import EQUIPMENT, final_model


@pytest.fixture
def loads():
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"pickup": rng.choice(["A", "B", "C"], n), "delivery": rng.choice(["D", "E"], n),
                       "distance": rng.uniform(100, 2000, n), "weight": rng.uniform(5000, 47000, n),
                       "equipment": rng.choice(EQUIPMENT, n), "market_index": rng.uniform(0.8, 1.3, n),
                       "date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D"),
                       "jump_level": rng.choice([0.0, 0.1], n)})
    for side in ["pickup", "delivery"]:
        df[f"{side}_lat"], df[f"{side}_lon"] = rng.uniform(28, 44, n), rng.uniform(-120, -70, n)
    df["rpm"] = 2 + 0.3 * (df["equipment"] == "Reefer") + rng.normal(0, 0.02, n)
    return df


def test_breakdown_adds_up_to_the_prediction(loads):
    model = final_model().fit(loads)
    for i in range(5):
        one = loads.iloc[[i]]
        table = explain(model, loads, one)
        assert table["dollars"].sum() == pytest.approx(model.predict(one).iloc[0])


def test_base_rate_does_not_depend_on_the_other_inputs(loads):
    model = final_model().fit(loads)
    one = loads.iloc[[0]]
    changed = one.assign(equipment="Flatbed", weight=6000, date=pd.Timestamp("2025-09-30"), market_index=1.25)
    assert explain(model, loads, one)["dollars"].iloc[0] == pytest.approx(
        explain(model, loads, changed)["dollars"].iloc[0])
