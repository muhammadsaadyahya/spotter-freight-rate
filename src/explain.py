"""Break one predicted price into a base rate and the effect of each input."""
import numpy as np
import pandas as pd

from models import COORDS, EQUIPMENT, QUARTER_END, make_features


def explain(model, train, load):
    """Return a table of steps from the base price to the final price for one load.

    The model adds effects on the log scale, so each effect is a percentage. To get one,
    replace an input with its reference value and see how much the prediction changes.
    The references are written in the step names below.
    """
    X = make_features(load, model.weight_median, **model.options)
    predict = model.model.predict
    now = predict(X)[0]

    def effect(**reference):
        """Change in log price between this load and the same load with reference values."""
        return now - predict(X.assign(**reference))[0]

    usual_index = train["market_index"].median()
    # Location and weekday have no natural reference, so compare with the average one.
    places = pd.concat([X] * len(train), ignore_index=True)
    places[COORDS] = train[COORDS].to_numpy()
    week = pd.concat([X] * 7, ignore_index=True).assign(day_of_week=range(7))
    lane = load[["pickup", "delivery"]].apply(tuple, axis=1).map(model.lane_effect).fillna(0).iloc[0]

    row = load.iloc[0]
    effects = {
        f"Equipment: {row['equipment']} (against Dry Van)": effect(equipment=EQUIPMENT.index("Dry Van")),
        f"Weight: {row['weight']:,.0f} lb (against {model.weight_median:,.0f})": effect(weight=model.weight_median),
        "Locations (against an average pickup and delivery)": now - predict(places).mean(),
        "Quarter-end climb (0 outside Mar, Jun, Sep, Dec)": effect(**dict.fromkeys(QUARTER_END, 0)),
        f"market_index: {row['market_index']:.2f} (against {usual_index:.2f})": effect(market_index=usual_index),
        "Market jumps so far this year": effect(jump_level=0),
        "Yearly trend since January 1": effect(trend=0),
        "Day of week (against an average day)": now - predict(week).mean(),
        "Lane correction (past errors on this lane)": lane}

    base = now + lane - sum(effects.values())          # what is left: a plain load of this distance
    rows = [("Base rate", np.nan, np.exp(base) * row["distance"], np.exp(base) * row["distance"])]
    price = rows[0][3]
    for name, value in effects.items():
        new_price = price * np.exp(value)
        rows.append((name, (np.exp(value) - 1) * 100, new_price - price, new_price))
        price = new_price
    return pd.DataFrame(rows, columns=["step", "percent", "dollars", "running price"])


def show(table, distance):
    base = table["dollars"].iloc[0]
    print(f"\nBase rate: ${base / distance:.2f} per mile x {distance:,.0f} miles{'':<21}  ${base:>9,.2f}")
    for _, r in table.iloc[1:].iterrows():
        print(f"  {r['step']:<52}{round(r['percent'], 1) + 0:>+7.1f}%  {r['dollars']:>+9,.2f}")
    print(f"{'Final price':<61}  ${table['running price'].iloc[-1]:>9,.2f}")
