"""Two checks on the split: does a random split flatter the model, and does the model overfit?

Run from the repo root:  python src/split_checks.py
"""
import pandas as pd
from sklearn.model_selection import KFold

from common import is_outlier, load, metrics
from models import RateModel, boosting, final_model
from validate import evaluate, time_folds

data = load("data/train_test.csv")
models = {"Final model": final_model(), "HGB": RateModel(boosting, climb_by_equipment=False)}


def random_folds(df):
    """The wrong way for this task: every test load has training loads from the same days."""
    for i, (train, test) in enumerate(KFold(5, shuffle=True, random_state=0).split(df)):
        yield f"random fold {i + 1}", df.iloc[train], df.iloc[test]


scores = {}
for split, folds in [("random 5-fold", random_folds(data)), ("time folds", time_folds(data))]:
    results = evaluate(models, folds)
    normal = results[results["scope"] == "no outliers"]
    scores[split] = normal.groupby("model")[["MAE", "MAPE"]].mean()
table = pd.concat(scores, axis=1)
table["random looks better by %"] = (1 - table["random 5-fold"]["MAE"] / table["time folds"]["MAE"]) * 100
print(f"Random split against time folds, no outliers\n{table.round(2).to_string()}")

rows = []
for fold, train, test in time_folds(data):
    train = train[~is_outlier(train, train)]
    test = test[~is_outlier(test, train)]
    model = final_model().fit(train)
    seen, unseen = (metrics(part["posted_rate"], model.predict(part)) for part in (train, test))
    rows.append({"fold": fold, "train MAE": seen["MAE"], "test MAE": unseen["MAE"],
                 "train MAPE": seen["MAPE"], "test MAPE": unseen["MAPE"]})
gap = pd.DataFrame(rows).set_index("fold")
gap.loc["average"] = gap.mean()
print(f"\nFinal model on its training months and on the test months, no outliers\n{gap.round(2).to_string()}")
