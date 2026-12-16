# Changelog

## 1.1.0 (2026-12-16)

Bug-fix release. The public names (`GRFRegressor`, `GRFClassifier`, `GBRF`) and their parameters are
unchanged; one parameter (`bootstrap`) was added.

Fixed

- The GitHub repository could not be installed: `setup.py` used `find_packages()` but the code sat at
  the repository root, so `pip install .` installed no module. Code now lives in `src/hybridgbrf/`
  and is built from `pyproject.toml`.
- `__all__` listed `GBRFClassifier` and `GBRFRegressor`, which did not exist, so
  `from hybridgbrf import *` failed.
- Fitting with the default `random_state=None` crashed (`None + int`).
- `get_params()` returned `{}` because the subclasses took `**kwargs`; `clone`, `cross_val_score`
  and `GridSearchCV` silently rebuilt the model with default settings (and then crashed, see above).
- `is_classifier` / `is_regressor` returned False (mixins were listed after `BaseEstimator`), so
  scikit-learn used plain instead of stratified folds and the wrong default scorers.
- Calling `fit` twice kept appending to the training history.
- `predict` before `fit` returned an array of `None` instead of raising `NotFittedError`.
- Binary classification used raw labels in the gradient: labels other than 0/1 (for example 1/2)
  gave about 63% accuracy on breast cancer instead of 96%, and string labels crashed.
- Multiclass classification crashed on every dataset.
- DataFrame column names were lost (validation converted X to an array before reading them).
- Every round's forest used the same seed, so forests in different rounds shared bootstrap samples.
- `oob_score=True` was computed every round but never used (wasted time, warnings on small forests);
  the README described "out-of-bag" early stopping that did not exist.
- `n_jobs=-1` by default made fits about 6x slower here, because joblib start-up dominates for
  10-tree forests. Default is now `None`.
- Importing the package called `logging.basicConfig` and switched matplotlib to the Agg backend,
  which changed the user's logging and stopped plots from showing in notebooks.
- `grid_search` set the best parameters but left the old fitted model in place; it now refits.
- README and notebook fixes: wrong PyPI badge (pointed at another package), `from gbrf import`
  example, notebook sections 4 to 7 ran the regressor on the breast-cancer labels.

Changed

- Classification now applies a one-step Newton update to every leaf (as Friedman's gradient boosting
  does). On breast cancer this halved the test log loss (0.192 to 0.090).
- Early-stopping split is stratified for classifiers; `n_iter_` records the rounds kept.
- matplotlib and pandas are no longer required; install `hybridgbrf[plot]` for the plotting helpers.
  The plot methods return the Axes instead of calling `plt.show()`.

Added

- `staged_predict`, `staged_predict_proba`, `decision_function`, `feature_names_in_`, `n_iter_`.
- Test-suite (including scikit-learn's `parametrize_with_checks`), GitHub Actions CI, ruff config,
  and a reproducible benchmark (`benchmarks/`).

## 1.0.0 (2026-07-10)

- First release.
