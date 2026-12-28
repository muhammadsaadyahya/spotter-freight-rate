"""Improvement ideas, tested with one rule to avoid hindsight:

1. Choose on folds 1 and 2 only: the average MAE must fall by at least $0.25.
2. Confirm on fold 3: the MAE must fall there too. Otherwise the idea is dropped.

Run from the repo root, after compare.py:  python src/experiments.py
"""
import pandas as pd
from joblib import Parallel, delayed

from common import load
from compare import score
from models import EQUIPMENT, RateModel, boosting, final_model, ridge
from outlier_classifier import run as run_outlier_classifier

MIN_GAIN = 0.25


class WithExtras(RateModel):
    """The final model plus some extra input columns."""

    def __init__(self, daily=None, by_equipment=(), **options):
        super().__init__(ridge, lane_history=True, **options)
        self.daily = daily                   # one value per date
        self.by_equipment = by_equipment     # columns whose effect may differ by equipment

    def features(self, df):
        X = super().features(df)
        if self.daily is not None:
            X["extra_daily"] = df["date"].map(self.daily)
        for column in self.by_equipment:
            for name in EQUIPMENT[1:]:       # Dry Van is the reference
                X[f"{column}_{name}"] = X[column] * (df["equipment"] == name)
        return X


class Blend:
    """Weighted average of the final Ridge model and HGB."""

    def __init__(self, ridge_share, **options):
        self.share = ridge_share
        self.options = options

    def __call__(self, train, test):
        a = final_model(**self.options)(train, test)
        b = RateModel(boosting, lane_history=True, climb_by_equipment=False, **self.options)(train, test)
        return self.share * a + (1 - self.share) * b


def ideas(index, **options):
    """All ideas, added to the final model with the given options."""
    return {
        "daily change in market_index": WithExtras(index.diff().fillna(0), **options),
        "3-day average of market_index": WithExtras(index.rolling(3, min_periods=1).mean(), **options),
        "5-day average of market_index": WithExtras(index.rolling(5, min_periods=1).mean(), **options),
        "7-day average of market_index": WithExtras(index.rolling(7, min_periods=1).mean(), **options),
        "equipment x distance": WithExtras(by_equipment=["log_distance"], **options),
        "equipment x market_index": WithExtras(by_equipment=["market_index"], **options),
        "blend 90% Ridge, 10% HGB": Blend(0.9, **options),
        "blend 80% Ridge, 20% HGB": Blend(0.8, **options),
        "blend 70% Ridge, 30% HGB": Blend(0.7, **options)}


def judge(rows, start):
    """Apply the two-step rule against the starting model."""
    for row in rows:
        chosen = (start["May-Jun"] + start["Jul-Aug"] - row["May-Jun"] - row["Jul-Aug"]) / 2
        confirmed = start["Sep-Oct"] - row["Sep-Oct"]
        row["gain, folds 1-2"], row["gain, fold 3"] = chosen, confirmed
        row["note"] = ("kept" if chosen >= MIN_GAIN and confirmed > 0 else
                       "dropped: failed on fold 3" if chosen >= MIN_GAIN else
                       "dropped: no real gain on folds 1-2")
    return rows


if __name__ == "__main__":
    data = load("data/train_test.csv")
    index = data.groupby("date")["market_index"].median()

    rounds = {"Round 1": ({"jump level": final_model(), **ideas(index, jumps=False)}, final_model(jumps=False)),
              "Round 2": (ideas(index), final_model())}
    log = []
    for name, (models, start) in rounds.items():
        jobs = {f"{name} start": start, **{f"{name}: {idea}": model for idea, model in models.items()}}
        first, *rows = Parallel(n_jobs=2)(delayed(score)(n, m, data, hidden=False) for n, m in jobs.items())
        log += [{**first, "note": "starting model"}] + judge(rows, first)

    table = pd.DataFrame(log)
    print("Round 1 starts from the model without the jump level, Round 2 from the final model.")
    print(table[["model", "MAE", "May-Jun", "Jul-Aug", "Sep-Oct", "gain, folds 1-2", "gain, fold 3", "note"]]
          .round(2).to_string(index=False))

    outliers = run_outlier_classifier().groupby("classifier").mean(numeric_only=True)
    checks = [{"model": f"Outlier classifier: {name}",
               "note": f"dropped: AUC {r['AUC']:.2f}, precision {r['precision %']:.1f}%, recall {r['recall %']:.1f}%"}
              for name, r in outliers.iterrows()]
    print(pd.DataFrame(checks).to_string(index=False))

    # Add the log below the model comparison in results.csv.
    results = pd.read_csv("report/results.csv")
    results = results[~results["model"].str.startswith(("Round", "Outlier"))]
    pd.concat([results, table, pd.DataFrame(checks)]).round(2).to_csv("report/results.csv", index=False)
