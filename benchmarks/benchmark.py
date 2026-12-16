"""Cross-validated comparison of GBRF against scikit-learn baselines.

Usage:
    python benchmarks/benchmark.py                 # all datasets, 5-fold CV
    python benchmarks/benchmark.py --folds 3 --only diabetes breast_cancer

California housing is downloaded by scikit-learn on first use. If that download
is blocked, pass --california-csv pointing at the 1990 census housing.csv
(the version distributed with "Hands-On Machine Learning"), which is converted
to the same eight features.

Every model sees exactly the same folds. Numbers are mean (std) over folds.
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
from sklearn.datasets import (
    fetch_california_housing,
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_wine,
    make_classification,
    make_friedman1,
)
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold

from hybridgbrf import GRFClassifier, GRFRegressor

SEED = 0


def california(csv_path=None):
    if csv_path is None:
        return fetch_california_housing(return_X_y=True)
    import pandas as pd

    df = pd.read_csv(csv_path).dropna(subset=["total_bedrooms"])
    X = np.column_stack([
        df.median_income,
        df.housing_median_age,
        df.total_rooms / df.households,
        df.total_bedrooms / df.households,
        df.population,
        df.population / df.households,
        df.latitude,
        df.longitude,
    ])
    return X, df.median_house_value.to_numpy() / 1e5


def regression_datasets(args):
    data = {
        "diabetes": lambda: load_diabetes(return_X_y=True),
        "friedman1": lambda: make_friedman1(n_samples=2000, noise=1.0, random_state=SEED),
        "california": lambda: california(args.california_csv),
    }
    return data


def classification_datasets(args):
    return {
        "breast_cancer": lambda: load_breast_cancer(return_X_y=True),
        "wine": lambda: load_wine(return_X_y=True),
        "digits": lambda: load_digits(return_X_y=True),
        "synthetic_clf": lambda: make_classification(
            n_samples=3000, n_features=20, n_informative=8, n_classes=3,
            flip_y=0.05, random_state=SEED,
        ),
    }


def regressors():
    return {
        "RandomForest (100 full trees)": RandomForestRegressor(random_state=SEED, n_jobs=-1),
        "GradientBoosting (100 rounds)": GradientBoostingRegressor(random_state=SEED),
        "GradientBoosting (early stop, <=1000)": GradientBoostingRegressor(
            n_estimators=1000, n_iter_no_change=10, validation_fraction=0.1, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=SEED),
        "GBRF default (100 x 10 trees)": GRFRegressor(random_state=SEED),
        "GBRF (early stop, <=1000 rounds)": GRFRegressor(n_iterations=1000, random_state=SEED),
        "GBRF ablation (1 tree/round)": GRFRegressor(
            n_estimators_per_iteration=1, bootstrap=False, max_features=None, random_state=SEED),
    }


def classifiers():
    return {
        "RandomForest (100 full trees)": RandomForestClassifier(random_state=SEED, n_jobs=-1),
        "GradientBoosting (100 rounds)": GradientBoostingClassifier(random_state=SEED),
        "GradientBoosting (early stop, <=1000)": GradientBoostingClassifier(
            n_estimators=1000, n_iter_no_change=10, validation_fraction=0.1, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=SEED),
        "GBRF default (100 x 10 trees)": GRFClassifier(random_state=SEED),
        "GBRF (early stop, <=1000 rounds)": GRFClassifier(n_iterations=1000, random_state=SEED),
        "GBRF ablation (1 tree/round)": GRFClassifier(
            n_estimators_per_iteration=1, bootstrap=False, max_features=None, random_state=SEED),
    }


def run(name, X, y, models, task, folds):
    splitter = (StratifiedKFold if task == "clf" else KFold)(folds, shuffle=True, random_state=SEED)
    splits = list(splitter.split(X, y))
    header = "| Model | RMSE | R^2 | fit time (s) |" if task == "reg" else \
        "| Model | Accuracy | Log loss | fit time (s) |"
    print(f"\n### {name}  (n={len(X)}, features={X.shape[1]})\n")
    print(header)
    print("|---|---|---|---|")
    for label, model in models.items():
        m1, m2, secs = [], [], []
        for tr, te in splits:
            est = model.__class__(**model.get_params())
            t0 = time.perf_counter()
            est.fit(X[tr], y[tr])
            secs.append(time.perf_counter() - t0)
            if task == "reg":
                pred = est.predict(X[te])
                m1.append(np.sqrt(mean_squared_error(y[te], pred)))
                m2.append(r2_score(y[te], pred))
            else:
                proba = est.predict_proba(X[te])
                m1.append(accuracy_score(y[te], est.classes_[proba.argmax(1)]))
                m2.append(log_loss(y[te], proba, labels=est.classes_))
        print(f"| {label} | {np.mean(m1):.4f} ({np.std(m1):.4f}) | "
              f"{np.mean(m2):.4f} ({np.std(m2):.4f}) | {np.mean(secs):.2f} |", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only", nargs="*", help="dataset names to run")
    ap.add_argument("--california-csv", default=None)
    args = ap.parse_args()
    warnings.simplefilter("ignore")

    for task, datasets, models in [("reg", regression_datasets(args), regressors),
                                   ("clf", classification_datasets(args), classifiers)]:
        for name, load in datasets.items():
            if args.only and name not in args.only:
                continue
            try:
                X, y = load()
            except Exception as exc:  # e.g. no network for California housing
                print(f"\n### {name}: skipped ({exc.__class__.__name__}: {exc})")
                continue
            run(name, np.asarray(X, float), np.asarray(y), models(), task, args.folds)


if __name__ == "__main__":
    main()
