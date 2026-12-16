"""Run scikit-learn's own estimator test-suite against both models."""

from sklearn.utils.estimator_checks import parametrize_with_checks

from hybridgbrf import GRFClassifier, GRFRegressor


@parametrize_with_checks([GRFRegressor(n_iterations=10, random_state=0),
                          GRFClassifier(n_iterations=10, random_state=0)])
def test_sklearn_estimator_checks(estimator, check):
    check(estimator)
