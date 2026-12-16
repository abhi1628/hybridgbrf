import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_friedman1
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hybridgbrf import GBRF, GRFRegressor


@pytest.fixture(scope="module")
def data():
    X, y = make_friedman1(n_samples=600, noise=1.0, random_state=0)
    return train_test_split(X, y, test_size=0.25, random_state=0)


def test_default_constructor_fits(data):
    # 1.0.0 crashed here: random_state=None + subsample<1 raised TypeError
    X_tr, X_te, y_tr, y_te = data
    model = GRFRegressor(n_iterations=20).fit(X_tr, y_tr)
    assert model.predict(X_te).shape == y_te.shape


def test_learns_better_than_mean_and_close_to_gb(data):
    X_tr, X_te, y_tr, y_te = data
    model = GRFRegressor(random_state=0).fit(X_tr, y_tr)
    gb = GradientBoostingRegressor(random_state=0).fit(X_tr, y_tr)
    assert model.score(X_te, y_te) > 0.8
    assert model.score(X_te, y_te) > gb.score(X_te, y_te) - 0.05


def test_get_params_and_clone_keep_settings():
    model = GRFRegressor(n_iterations=7, learning_rate=0.3, max_depth=5)
    params = clone(model).get_params()
    assert (params["n_iterations"], params["learning_rate"], params["max_depth"]) == (7, 0.3, 5)


def test_same_seed_same_predictions(data):
    X_tr, X_te, y_tr, _ = data
    a = GRFRegressor(n_iterations=15, random_state=1).fit(X_tr, y_tr).predict(X_te)
    b = GRFRegressor(n_iterations=15, random_state=1).fit(X_tr, y_tr).predict(X_te)
    np.testing.assert_allclose(a, b)


def test_refit_resets_state(data):
    X_tr, _, y_tr, _ = data
    model = GRFRegressor(n_iterations=12, early_stopping_rounds=None, random_state=0)
    model.fit(X_tr, y_tr)
    model.fit(X_tr, y_tr)
    assert len(model.estimators_) == len(model.train_scores_) == 12


def test_early_stopping_trims_to_best_round(data):
    X_tr, _, y_tr, _ = data
    model = GRFRegressor(n_iterations=500, learning_rate=0.5, early_stopping_rounds=5,
                         random_state=0).fit(X_tr, y_tr)
    assert model.n_iter_ == model.best_iteration_ + 1 == len(model.estimators_)
    assert model.n_iter_ < 500
    assert int(np.argmin(model.val_scores_)) == model.best_iteration_


def test_staged_predict_matches_predict(data):
    X_tr, X_te, y_tr, _ = data
    model = GRFRegressor(n_iterations=10, random_state=0).fit(X_tr, y_tr)
    stages = list(model.staged_predict(X_te))
    assert len(stages) == model.n_iter_
    np.testing.assert_allclose(stages[-1], model.predict(X_te))


def test_dataframe_feature_names(data):
    pd = pytest.importorskip("pandas")
    X_tr, _, y_tr, _ = data
    df = pd.DataFrame(X_tr, columns=[f"col{i}" for i in range(X_tr.shape[1])])
    model = GRFRegressor(n_iterations=5, random_state=0).fit(df, y_tr)
    assert list(model.feature_names_in_) == list(df.columns)
    assert model.feature_names_[0] == "col0"
    assert model.feature_importances_.shape == (X_tr.shape[1],)
    assert np.isclose(model.feature_importances_.sum(), 1.0)


def test_wrong_feature_count_raises(data):
    X_tr, X_te, y_tr, _ = data
    model = GRFRegressor(n_iterations=3, random_state=0).fit(X_tr, y_tr)
    with pytest.raises(ValueError, match="features"):
        model.predict(X_te[:, :3])


@pytest.mark.parametrize("bad", [{"n_iterations": 0}, {"subsample": 0}, {"learning_rate": -1},
                                 {"validation_fraction": 1.5}])
def test_bad_params_raise(data, bad):
    X_tr, _, y_tr, _ = data
    with pytest.raises(ValueError):
        GRFRegressor(**bad).fit(X_tr, y_tr)


def test_sklearn_tools(data):
    X_tr, _, y_tr, _ = data
    est = GRFRegressor(n_iterations=10, random_state=0)
    assert cross_val_score(est, X_tr, y_tr, cv=3).shape == (3,)
    grid = GridSearchCV(est, {"max_depth": [2, 3]}, cv=2).fit(X_tr, y_tr)
    assert grid.best_params_["max_depth"] in (2, 3)
    pipe = make_pipeline(StandardScaler(), est).fit(X_tr, y_tr)
    assert pipe.score(X_tr, y_tr) > 0.5


def test_helpers_and_alias(data, tmp_path):
    X_tr, X_te, y_tr, y_te = data
    assert GBRF is GRFRegressor
    model = GRFRegressor(n_iterations=10, random_state=0).fit(X_tr, y_tr)
    assert model.mse(X_te, y_te) > 0 and model.mae(X_te, y_te) > 0
    best, score = model.grid_search(X_tr, y_tr, {"learning_rate": [0.1, 0.3]}, cv=2)
    assert model.learning_rate == best["learning_rate"] and np.isfinite(score)
    path = tmp_path / "m.joblib"
    model.save_model(path)
    np.testing.assert_allclose(GRFRegressor.load_model(path).predict(X_te), model.predict(X_te))
    model.plot_feature_importances(top_n=3, save_path=tmp_path / "fi.png")
    model.plot_training_history(save_path=tmp_path / "h.png")
    assert (tmp_path / "fi.png").exists() and (tmp_path / "h.png").exists()
