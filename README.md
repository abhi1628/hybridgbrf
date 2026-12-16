# hybridgbrf: Gradient Boosted Random Forest

[![tests](https://github.com/abhi1628/hybridgbrf/actions/workflows/tests.yml/badge.svg)](https://github.com/abhi1628/hybridgbrf/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/hybridgbrf.svg)](https://pypi.org/project/hybridgbrf/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Gradient boosting in which every boosting round fits a small random forest to the residuals,
instead of the single regression tree used by ordinary gradient boosting. The estimators follow the
scikit-learn API and pass scikit-learn's own estimator test-suite, so they work in pipelines,
`cross_val_score` and `GridSearchCV`.

```bash
pip install hybridgbrf            # core
pip install "hybridgbrf[plot]"    # adds matplotlib for the plotting helpers
```

Python 3.9 or newer; depends on numpy, scipy, scikit-learn and joblib.

## How it works

For rounds `m = 1 .. n_iterations`:

1. compute the negative gradient of the loss at the current prediction
   (`y - F` for squared error, `y - p` for log loss);
2. draw a `subsample` fraction of the training rows;
3. fit a `RandomForestRegressor` with `n_estimators_per_iteration` trees of depth `max_depth` to those residuals;
4. for classification, replace each leaf value with a one-step Newton estimate
   (sum of gradients / sum of hessians), the line search Friedman's gradient boosting uses;
5. update `F += learning_rate * forest.predict(X)`.

Averaging several randomised trees per round gives a smoother step than one tree. Multiclass problems fit
one score per class with a softmax link, using one multi-output forest per round.

With `early_stopping_rounds` set (default 10), `validation_fraction` of the training data (default 10%,
stratified for classifiers) is held out and the model keeps the round with the lowest validation loss.
Set `early_stopping_rounds=None` to train on all rows for exactly `n_iterations` rounds.

## Quick start

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from hybridgbrf import GRFRegressor

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

model = GRFRegressor(n_iterations=1000, random_state=0).fit(X_train, y_train)
print(f"R^2 {model.score(X_test, y_test):.3f}, rounds kept {model.n_iter_}")
# R^2 0.302, rounds kept 48
```

```python
from sklearn.datasets import load_wine
from hybridgbrf import GRFClassifier

X, y = load_wine(return_X_y=True)
clf = GRFClassifier(random_state=0).fit(X, y)       # binary or multiclass, any label type
clf.predict_proba(X[:3])
```

## Benchmark

5-fold cross-validation against scikit-learn's ensembles, same folds for every model, all defaults.
Full tables with standard deviations, fit times and an ablation are in
[benchmarks/RESULTS.md](benchmarks/RESULTS.md); rerun with `python benchmarks/benchmark.py`.

Regression, R^2 (higher is better):

| Dataset (rows) | RandomForest | GradientBoosting | GB, early stop | HistGB | GBRF default | GBRF, <=1000 rounds |
|---|---|---|---|---|---|---|
| diabetes (442) | 0.419 | 0.421 | 0.426 | 0.398 | **0.451** | **0.451** |
| friedman1 (2,000) | 0.870 | 0.920 | 0.929 | 0.929 | 0.912 | **0.933** |
| california (20,433) | 0.809 | 0.787 | 0.818 | **0.836** | 0.770 | 0.823 |

Classification, log loss (lower is better):

| Dataset (rows, classes) | RandomForest | GradientBoosting | GB, early stop | HistGB | GBRF default | GBRF, <=1000 rounds |
|---|---|---|---|---|---|---|
| breast_cancer (569, 2) | 0.116 | 0.110 | 0.105 | 0.105 | 0.090 | **0.089** |
| wine (178, 3) | 0.140 | 0.247 | 0.207 | 0.065 | **0.064** | 0.082 |
| digits (1,797, 10) | 0.307 | 0.115 | 0.126 | 0.096 | 0.156 | **0.074** |
| synthetic (3,000, 3) | 0.530 | 0.497 | 0.474 | 0.471 | 0.556 | **0.468** |

What the numbers say:

- Counting either GBRF row, GBRF had the best score in these tables on 6 of 7 datasets, including
  the best probability estimates (log loss) on all four classification sets. On California housing
  HistGradientBoosting was clearly better (R^2 0.836 against 0.823), and it also had higher accuracy on
  the synthetic set (0.853 against 0.826). Most margins are smaller than the fold-to-fold spread, so
  read them as "competitive", not "better".
- The default of 100 rounds is too few once data gets past a few thousand rows: each round's forest
  averages its trees, so it takes smaller steps than a single tree. On friedman1, California and the
  synthetic set the default underfits. If you have more than ~1,000 rows, raise `n_iterations` and let
  early stopping choose.
- GBRF is slower. Each round grows `n_estimators_per_iteration` trees, so a fit costs roughly that many
  times a GradientBoosting fit with the same number of rounds, and 10 to 100 times HistGradientBoosting.
- These are small public datasets with default settings for every model; tuned models can rank
  differently.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `n_iterations` | 100 | Maximum boosting rounds |
| `n_estimators_per_iteration` | 10 | Trees in each round's forest |
| `learning_rate` | 0.1 | Shrinkage applied to each round |
| `max_depth` | 3 | Depth of every tree |
| `min_samples_split`, `min_samples_leaf` | 2, 1 | Passed to the trees |
| `max_features` | `"sqrt"` | Features tried per split, as in RandomForest |
| `subsample` | 0.8 | Fraction of rows drawn (without replacement) each round |
| `bootstrap` | True | Whether each tree in a round's forest uses a bootstrap sample |
| `early_stopping_rounds` | 10 | Stop after this many rounds without improvement; `None` turns it off |
| `validation_fraction` | 0.1 | Share of training rows held out for early stopping |
| `tol` | 1e-4 | Minimum validation improvement that counts |
| `random_state` | None | Seed for row sampling, splits and forests |
| `n_jobs` | None | Threads per forest. Forests here are small, so leave this at None unless `n_estimators_per_iteration` is large |
| `verbose` | 0 | 1 logs early stopping, 2 logs every 10 rounds (via the `logging` module) |

Fitted attributes: `estimators_` (one forest per kept round), `n_iter_`, `best_iteration_`, `init_`,
`train_scores_`, `val_scores_` (loss per round), `feature_importances_` (mean over kept forests),
`n_features_in_`, `feature_names_in_` (when fitted on a DataFrame), and `classes_` for the classifier.

Methods: `fit`, `predict`, `score`, `staged_predict`; classifier also `predict_proba`,
`decision_function`, `staged_predict_proba`. Convenience helpers: `mse`, `mae` (regressor),
`classification_report`, `confusion_matrix` (classifier), `cross_validate`, `grid_search`
(refits the model with the best parameters and returns `(best_params, best_score)`),
`plot_feature_importances`, `plot_training_history` (return a matplotlib Axes), `save_model`,
`load_model`. `GBRF` is kept as an alias of `GRFRegressor`.

`load_model` uses joblib (pickle): only load files you trust.

## Tutorial

[HybridGBRF_Tutorial.ipynb](HybridGBRF_Tutorial.ipynb) walks through regression, classification,
plots, cross-validation, grid search, pipelines and saving.
[Open it in Colab](https://colab.research.google.com/github/abhi1628/hybridgbrf/blob/main/HybridGBRF_Tutorial.ipynb).

## Development

```bash
pip install -e ".[dev]"
pytest          # unit tests plus scikit-learn's estimator checks
ruff check .
python benchmarks/benchmark.py --folds 3 --only diabetes breast_cancer
```

## Related work

Using a forest as the boosting base learner has been studied before, for example "boosted random
forests" and gradient boosting with bagged or averaged base learners. This package is a compact,
scikit-learn compatible implementation for experimenting with the idea.

## License

MIT, see [LICENSE](LICENSE).
