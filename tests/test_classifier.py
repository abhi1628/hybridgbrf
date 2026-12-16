import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from hybridgbrf import GRFClassifier


@pytest.fixture(scope="module")
def binary():
    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)


@pytest.fixture(scope="module")
def multiclass():
    X, y = make_classification(n_samples=600, n_features=10, n_informative=6, n_classes=3,
                               random_state=0)
    return train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)


def test_binary_accuracy_and_calibration(binary):
    X_tr, X_te, y_tr, y_te = binary
    clf = GRFClassifier(random_state=0).fit(X_tr, y_tr)
    assert clf.score(X_te, y_te) > 0.93
    assert log_loss(y_te, clf.predict_proba(X_te)) < 0.2


@pytest.mark.parametrize("mapping", [lambda y: y + 1, lambda y: np.where(y == 1, "benign", "malignant"),
                                     lambda y: np.where(y == 1, -1, 7)])
def test_label_values_do_not_matter(binary, mapping):
    # 1.0.0 used raw labels in the gradient: labels 1/2 gave ~63% accuracy, strings crashed
    X_tr, X_te, y_tr, _ = binary
    kw = dict(n_iterations=20, early_stopping_rounds=None, random_state=0)
    base = GRFClassifier(**kw).fit(X_tr, y_tr).predict_proba(X_te)
    clf = GRFClassifier(**kw).fit(X_tr, mapping(y_tr))
    proba = clf.predict_proba(X_te)
    # classes_ are sorted, so column order may flip for the -1/7 mapping
    if clf.classes_[1] != mapping(np.array([1]))[0]:
        proba = proba[:, ::-1]
    # forests break exact ties differently when the target is mirrored, so allow a small gap
    np.testing.assert_allclose(proba, base, atol=0.05)
    assert set(clf.predict(X_te)) <= set(clf.classes_)


def test_multiclass(multiclass):
    # 1.0.0 crashed on any problem with more than two classes
    X_tr, X_te, y_tr, y_te = multiclass
    clf = GRFClassifier(random_state=0).fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)
    assert proba.shape == (len(X_te), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    gb = GradientBoostingClassifier(random_state=0).fit(X_tr, y_tr)
    assert clf.score(X_te, y_te) > gb.score(X_te, y_te) - 0.05
    assert clf.decision_function(X_te).shape == (len(X_te), 3)


def test_iris_fits_well():
    X, y = load_iris(return_X_y=True)
    assert GRFClassifier(random_state=0).fit(X, y).score(X, y) > 0.95


def test_predict_is_argmax_of_proba(multiclass):
    X_tr, X_te, y_tr, _ = multiclass
    clf = GRFClassifier(n_iterations=10, random_state=0).fit(X_tr, y_tr)
    np.testing.assert_array_equal(clf.predict(X_te), clf.classes_[clf.predict_proba(X_te).argmax(1)])
    stages = list(clf.staged_predict_proba(X_te))
    np.testing.assert_allclose(stages[-1], clf.predict_proba(X_te))


def test_newton_step_lowers_training_loss(binary):
    X_tr, _, y_tr, _ = binary

    class NoNewton(GRFClassifier):
        def _newton_leaves(self, *args):
            pass

    kw = dict(n_iterations=30, early_stopping_rounds=None, random_state=0)
    with_newton = GRFClassifier(**kw).fit(X_tr, y_tr).train_scores_[-1]
    without = NoNewton(**kw).fit(X_tr, y_tr).train_scores_[-1]
    assert with_newton < without


def test_single_class_raises():
    with pytest.raises(ValueError, match="2 classes"):
        GRFClassifier().fit(np.ones((10, 2)), np.zeros(10))


def test_reports(binary):
    X_tr, X_te, y_tr, y_te = binary
    clf = GRFClassifier(n_iterations=10, random_state=0).fit(X_tr, y_tr)
    assert "precision" in clf.classification_report(X_te, y_te)
    cm = clf.confusion_matrix(X_te, y_te)
    assert cm.shape == (2, 2) and cm.sum() == len(y_te)
