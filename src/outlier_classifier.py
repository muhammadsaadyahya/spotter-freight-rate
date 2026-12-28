"""Experiment: can we tell in advance which loads will have an extreme price?

Run from the repo root:  python src/outlier_classifier.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import is_outlier, load
from models import make_features
from validate import time_folds

CLASSIFIERS = {
    "gradient boosting": HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05,
                                                        class_weight="balanced", random_state=0),
    "logistic regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(class_weight="balanced", max_iter=1000))}


def features(df, weight_median):
    """Everything known before the price, including whether the raw row had a data problem."""
    raw = pd.read_csv("data/train_test.csv").loc[df.index]
    return make_features(df, weight_median).assign(
        month=df["date"].dt.month, day=df["date"].dt.day,
        negative_weight=raw["weight"] < 0, missing_weight=raw["weight"].isna(),
        missing_index=raw["market_index"].isna())


def run():
    """Average AUC, precision and recall over the three time folds."""
    data = load("data/train_test.csv")
    rows = []
    for fold, train, test in time_folds(data):
        extreme = is_outlier(train, train)
        truth = is_outlier(test, train[~extreme])
        median = train["weight"].median()
        for name, classifier in CLASSIFIERS.items():
            chance = classifier.fit(features(train, median), extreme).predict_proba(features(test, median))[:, 1]
            # Flag as many loads as there really are extreme ones: the riskiest 1.3-1.5%.
            flagged = chance >= np.sort(chance)[-truth.sum()]
            rows.append({"classifier": name, "fold": fold, "AUC": roc_auc_score(truth, chance),
                         "precision %": precision_score(truth, flagged) * 100,
                         "recall %": recall_score(truth, flagged) * 100,
                         "extreme loads %": truth.mean() * 100})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    result = run()
    print(result.round(2).to_string(index=False))
    print("\nAverage (AUC 0.5 = guessing; guessing also gives precision equal to the share of extreme loads)")
    print(result.groupby("classifier").mean(numeric_only=True).round(2).to_string())
