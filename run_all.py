"""Run the whole project:  python run_all.py   (from the repo root)"""
import subprocess
import sys

STEPS = [
    ["src/data_checks.py"],         # what is wrong with the data
    ["src/quote_signal_check.py"],  # quote_signal is a copy, a mirror or noise
    ["src/validate.py"],            # folds and baselines
    ["src/compare.py"],             # every model in one table
    ["src/outlier_classifier.py"],  # are extreme prices predictable?
    ["src/experiments.py"],         # improvement ideas, kept or dropped
    ["src/robustness.py"],          # calendar features rediscovered on Jan-Jun
    ["src/make_predictions.py"],    # train on Jan-Oct, write both prediction files
    ["src/sanity_checks.py"],       # do the predictions look like real prices?
    ["src/error_analysis.py"],      # where the model fails
    ["src/intervals.py"],           # a likely price range for every load
    ["src/retraining.py"],          # does monthly retraining help?
    ["src/noise_floor.py"],         # how low could the error go?
    ["src/business_checks.py"],     # money backtest and recommendation numbers
    ["src/extreme_prices.py"],      # what do the extreme prices look like?
    ["src/metric_sensitivity.py"],  # would scaling the predictions score better?
    ["src/split_checks.py"],        # random split against time folds, and overfitting
    ["src/adversarial_validation.py"],  # do Nov-Dec loads look different?
    ["src/drift_check.py"],         # monitoring check that catches quote_signal
    ["src/plot_quote_signal.py"],   # report figures
    ["src/plot_importance.py"],
    ["src/plot_december.py"],
    ["score.py", "--predictions", "validation_predictions.csv",
     "--december-predictions", "data/december_chart_inputs.csv"],
]

for step in STEPS:
    print(f"\n######## {step[0]}", flush=True)
    subprocess.run([sys.executable, *step], check=True)   # stop at the first error
