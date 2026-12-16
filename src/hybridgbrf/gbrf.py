"""Gradient Boosted Random Forest (GBRF).

Gradient boosting in which the base learner at every boosting round is a small
random forest instead of a single regression tree. Each round:

1. computes the negative gradient of the loss (the pseudo-residuals),
2. fits a ``RandomForestRegressor`` to those residuals on a row subsample,
3. for classification, replaces every leaf value with a one-step Newton
   estimate (the same line search Friedman's gradient boosting uses),
4. adds ``learning_rate`` times the forest's prediction to the running score.

Optional early stopping holds out ``validation_fraction`` of the training data
and keeps the round with the lowest validation loss.
"""

from __future__ import annotations

import logging
import numbers

import joblib
import numpy as np
from scipy.special import expit, logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

logger = logging.getLogger(__name__)

_MAX_SEED = np.iinfo(np.int32).max
_EPS = 1e-12


def _feature_names(X):
    """Return column names of a DataFrame-like X as an object array, else None."""
    columns = getattr(X, "columns", None)
    if columns is None:
        return None
    names = np.asarray(list(columns), dtype=object)
    if not all(isinstance(n, str) for n in names):
        return None
    return names


class _BaseGBRF(BaseEstimator):
    """Shared boosting loop. Subclasses define the loss."""

    def __init__(
        self,
        n_estimators_per_iteration=10,
        n_iterations=100,
        learning_rate=0.1,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        subsample=0.8,
        bootstrap=True,
        random_state=None,
        early_stopping_rounds=10,
        validation_fraction=0.1,
        tol=1e-4,
        verbose=0,
        n_jobs=None,
    ):
        self.n_estimators_per_iteration = n_estimators_per_iteration
        self.n_iterations = n_iterations
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.subsample = subsample
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.tol = tol
        self.verbose = verbose
        self.n_jobs = n_jobs

    # ------------------------------------------------------------------ hooks
    def _encode_target(self, y):
        """Turn y into the numeric target the loss works on."""
        raise NotImplementedError

    def _init_raw(self, Y):
        """Constant starting score (scalar or one value per class)."""
        raise NotImplementedError

    def _negative_gradient(self, Y, raw):
        raise NotImplementedError

    def _loss(self, Y, raw):
        raise NotImplementedError

    def _newton_leaves(self, rf, X, Y, raw):
        """Optional leaf-value correction after a forest is fitted."""

    def _stratify(self, Y):
        return None

    # ---------------------------------------------------------- validation
    def _check_params(self):
        def positive_int(name):
            v = getattr(self, name)
            if not isinstance(v, numbers.Integral) or isinstance(v, bool) or v < 1:
                raise ValueError(f"{name} must be a positive integer, got {v!r}")

        positive_int("n_iterations")
        positive_int("n_estimators_per_iteration")
        if not 0 < self.learning_rate:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate!r}")
        if not 0 < self.subsample <= 1:
            raise ValueError(f"subsample must be in (0, 1], got {self.subsample!r}")
        if self.early_stopping_rounds is not None:
            positive_int("early_stopping_rounds")
            if not 0 < self.validation_fraction < 1:
                raise ValueError(
                    f"validation_fraction must be in (0, 1), got {self.validation_fraction!r}"
                )

    def _make_forest(self, seed):
        return RandomForestRegressor(
            n_estimators=self.n_estimators_per_iteration,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            random_state=seed,
            n_jobs=self.n_jobs,
        )

    def _validate_X(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but {type(self).__name__} "
                f"is expecting {self.n_features_in_} features as input."
            )
        return X

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        self
        """
        self._check_params()
        names = _feature_names(X)
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=isinstance(self, RegressorMixin))
        self.n_features_in_ = X.shape[1]
        if names is not None:
            self.feature_names_in_ = names
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        Y = self._encode_target(y)
        rng = check_random_state(self.random_state)

        X_tr, Y_tr, X_val, Y_val = X, Y, None, None
        if self.early_stopping_rounds is not None:
            n_val = int(np.ceil(self.validation_fraction * len(X)))
            if 1 <= n_val <= len(X) - 2:
                seed = rng.randint(_MAX_SEED)
                strat = self._stratify(Y)
                try:
                    X_tr, X_val, Y_tr, Y_val = train_test_split(
                        X, Y, test_size=n_val, random_state=seed, stratify=strat
                    )
                except ValueError:  # a class too small to stratify
                    X_tr, X_val, Y_tr, Y_val = train_test_split(
                        X, Y, test_size=n_val, random_state=seed
                    )

        self.init_ = self._init_raw(Y_tr)
        raw_tr = np.tile(self.init_, (len(X_tr),) + (1,) * np.ndim(self.init_)).astype(float)
        raw_val = None
        if X_val is not None:
            raw_val = np.tile(self.init_, (len(X_val),) + (1,) * np.ndim(self.init_)).astype(float)

        self.estimators_ = []
        self.train_scores_ = []
        self.val_scores_ = []
        best_loss, best_iter, stale = np.inf, 0, 0
        n_sub = max(2, int(round(self.subsample * len(X_tr))))

        for it in range(self.n_iterations):
            resid = self._negative_gradient(Y_tr, raw_tr)
            if n_sub < len(X_tr):
                idx = rng.choice(len(X_tr), n_sub, replace=False)
            else:
                idx = np.arange(len(X_tr))
            rf = self._make_forest(rng.randint(_MAX_SEED))
            rf.fit(X_tr[idx], resid[idx])
            self._newton_leaves(rf, X_tr[idx], Y_tr[idx], raw_tr[idx])
            self.estimators_.append(rf)

            raw_tr += self.learning_rate * rf.predict(X_tr).reshape(raw_tr.shape)
            self.train_scores_.append(self._loss(Y_tr, raw_tr))

            if raw_val is not None:
                raw_val += self.learning_rate * rf.predict(X_val).reshape(raw_val.shape)
                val_loss = self._loss(Y_val, raw_val)
                self.val_scores_.append(val_loss)
                if val_loss < best_loss - self.tol:
                    best_loss, best_iter, stale = val_loss, it, 0
                else:
                    stale += 1
                if stale >= self.early_stopping_rounds:
                    if self.verbose:
                        logger.info("Early stopping at round %d (best %d)", it + 1, best_iter + 1)
                    break
            else:
                best_iter = it

            if self.verbose >= 2 and (it + 1) % 10 == 0:
                msg = f"round {it + 1}/{self.n_iterations} train loss {self.train_scores_[-1]:.6f}"
                if raw_val is not None:
                    msg += f" val loss {self.val_scores_[-1]:.6f}"
                logger.info(msg)

        self.best_iteration_ = best_iter
        self.estimators_ = self.estimators_[: best_iter + 1]
        self.n_iter_ = len(self.estimators_)
        self.feature_importances_ = np.mean([rf.feature_importances_ for rf in self.estimators_], axis=0)
        return self

    # ------------------------------------------------------------- predict
    def _raw_predict(self, X):
        X = self._validate_X(X)
        raw = np.tile(self.init_, (len(X),) + (1,) * np.ndim(self.init_)).astype(float)
        for rf in self.estimators_:
            raw += self.learning_rate * rf.predict(X).reshape(raw.shape)
        return raw

    def _staged_raw_predict(self, X):
        X = self._validate_X(X)
        raw = np.tile(self.init_, (len(X),) + (1,) * np.ndim(self.init_)).astype(float)
        for rf in self.estimators_:
            raw += self.learning_rate * rf.predict(X).reshape(raw.shape)
            yield raw.copy()

    # ------------------------------------------------------------- helpers
    def cross_validate(self, X, y, cv=5, scoring=None):
        """Shortcut for ``sklearn.model_selection.cross_val_score`` on this estimator."""
        return cross_val_score(self, X, y, cv=cv, scoring=scoring)

    def grid_search(self, X, y, param_grid, cv=5, scoring=None, n_jobs=None):
        """Run ``GridSearchCV``, refit this estimator with the best parameters.

        Returns
        -------
        best_params : dict
        best_score : float
        """
        grid = GridSearchCV(self, param_grid, cv=cv, scoring=scoring, n_jobs=n_jobs)
        grid.fit(X, y)
        self.set_params(**grid.best_params_)
        self.fit(X, y)
        return grid.best_params_, grid.best_score_

    def _names(self):
        if hasattr(self, "feature_names_in_"):
            return list(self.feature_names_in_)
        return [f"feature_{i}" for i in range(self.n_features_in_)]

    @property
    def feature_names_(self):
        """Feature names (DataFrame columns, or feature_0, feature_1, ...)."""
        check_is_fitted(self, "estimators_")
        return self._names()

    def plot_feature_importances(self, top_n=None, save_path=None, figsize=(10, 6), ax=None):
        """Horizontal bar chart of the averaged feature importances. Returns the Axes."""
        check_is_fitted(self, "estimators_")
        plt = _pyplot()
        order = np.argsort(self.feature_importances_)
        if top_n is not None:
            order = order[-top_n:]
        names = np.asarray(self._names(), dtype=object)
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        ax.barh(names[order], self.feature_importances_[order], color="steelblue")
        ax.set_title("GBRF feature importances (mean over boosting rounds)")
        ax.set_xlabel("Importance")
        ax.figure.tight_layout()
        if save_path:
            ax.figure.savefig(save_path, dpi=150, bbox_inches="tight")
        return ax

    def plot_training_history(self, save_path=None, figsize=(10, 6), ax=None):
        """Plot training (and validation) loss per boosting round. Returns the Axes."""
        check_is_fitted(self, "estimators_")
        plt = _pyplot()
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        ax.plot(self.train_scores_, label="Train loss")
        if self.val_scores_:
            ax.plot(self.val_scores_, label="Validation loss")
            ax.axvline(self.best_iteration_, color="green", linestyle="--",
                       label=f"Best round ({self.best_iteration_ + 1})")
        ax.set_title("GBRF training history")
        ax.set_xlabel("Boosting round")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.figure.tight_layout()
        if save_path:
            ax.figure.savefig(save_path, dpi=150, bbox_inches="tight")
        return ax

    def save_model(self, filepath):
        """Save the fitted model with joblib."""
        check_is_fitted(self, "estimators_")
        joblib.dump(self, filepath)

    @classmethod
    def load_model(cls, filepath):
        """Load a model saved with :meth:`save_model`. Only load files you trust."""
        model = joblib.load(filepath)
        if not isinstance(model, cls):
            raise TypeError(f"Loaded object is a {type(model).__name__}, not a {cls.__name__}")
        return model


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Plotting needs matplotlib: pip install 'hybridgbrf[plot]'"
        ) from exc
    return plt


class GRFRegressor(RegressorMixin, _BaseGBRF):
    """Gradient Boosted Random Forest for regression (squared-error loss).

    Each boosting round fits a random forest of ``n_estimators_per_iteration``
    shallow trees to the current residuals ``y - prediction``.

    Attributes
    ----------
    estimators_ : list of RandomForestRegressor
        One forest per kept boosting round.
    init_ : float
        Mean of the training target, the starting prediction.
    n_iter_ : int
        Number of boosting rounds kept (after early stopping).
    best_iteration_ : int
        Zero-based index of the best round.
    train_scores_, val_scores_ : list of float
        Mean squared error per round on the training and validation parts.
    feature_importances_ : ndarray of shape (n_features,)
        Impurity importances averaged over all kept forests.
    """

    def _encode_target(self, y):
        return np.asarray(y, dtype=float)

    def _init_raw(self, Y):
        return float(np.mean(Y))

    def _negative_gradient(self, Y, raw):
        return Y - raw

    def _loss(self, Y, raw):
        return float(np.mean((Y - raw) ** 2))

    def predict(self, X):
        """Predict regression targets."""
        return self._raw_predict(X)

    def staged_predict(self, X):
        """Yield predictions after each boosting round."""
        yield from self._staged_raw_predict(X)

    def mse(self, X, y):
        """Mean squared error on (X, y)."""
        return mean_squared_error(y, self.predict(X))

    def mae(self, X, y):
        """Mean absolute error on (X, y)."""
        return mean_absolute_error(y, self.predict(X))

    def score(self, X, y, sample_weight=None):
        """R^2 on (X, y)."""
        return r2_score(y, self.predict(X), sample_weight=sample_weight)


class GRFClassifier(ClassifierMixin, _BaseGBRF):
    """Gradient Boosted Random Forest for classification (log loss).

    Binary problems fit one score; multiclass problems fit one score per class
    with a softmax link, using a multi-output forest per round. After each
    forest is grown, its leaf values are replaced by a one-step Newton
    estimate, as in Friedman's gradient boosting.

    Attributes
    ----------
    classes_ : ndarray
        Class labels (any type ``LabelEncoder`` accepts, strings included).
    estimators_ : list of RandomForestRegressor
        One forest per kept boosting round.
    init_ : float or ndarray of shape (n_classes,)
        Starting log-odds (binary) or log-priors (multiclass).
    n_iter_, best_iteration_, train_scores_, val_scores_, feature_importances_
        As for :class:`GRFRegressor`; scores are mean log loss.
    """

    def _encode_target(self, y):
        check_classification_targets(y)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        self.n_classes_ = len(self.classes_)
        if self.n_classes_ < 2:
            raise ValueError(
                f"GRFClassifier needs samples of at least 2 classes; got one class: {self.classes_[0]!r}"
            )
        codes = self._le.transform(y)
        if self.n_classes_ == 2:
            return codes.astype(float)
        return np.eye(self.n_classes_)[codes]

    def _stratify(self, Y):
        return Y if Y.ndim == 1 else Y.argmax(axis=1)

    def _init_raw(self, Y):
        if Y.ndim == 1:
            p = np.clip(Y.mean(), 1e-7, 1 - 1e-7)
            return float(np.log(p / (1 - p)))
        p = np.clip(Y.mean(axis=0), 1e-7, None)
        return np.log(p / p.sum())

    @staticmethod
    def _proba(raw):
        if raw.ndim == 1:
            return expit(raw)
        return np.exp(raw - logsumexp(raw, axis=1, keepdims=True))

    def _negative_gradient(self, Y, raw):
        return Y - self._proba(raw)

    def _loss(self, Y, raw):
        if raw.ndim == 1:
            # log(1 + e^-z) for y=1, log(1 + e^z) for y=0, computed stably
            return float(np.mean(np.logaddexp(0, raw) - Y * raw))
        return float(np.mean(logsumexp(raw, axis=1) - np.sum(Y * raw, axis=1)))

    def _newton_leaves(self, rf, X, Y, raw):
        """Set each leaf to sum(gradient) / sum(hessian) over the rows it holds."""
        p = self._proba(raw)
        g = Y - p
        if raw.ndim == 1:
            g, h, scale = g[:, None], (p * (1 - p))[:, None], 1.0
        else:
            h = p * (1 - p)
            k = self.n_classes_
            scale = (k - 1) / k
        for tree in rf.estimators_:
            leaves = tree.apply(X)
            n_nodes = tree.tree_.node_count
            num = np.zeros((n_nodes, g.shape[1]))
            den = np.zeros((n_nodes, g.shape[1]))
            np.add.at(num, leaves, g)
            np.add.at(den, leaves, h)
            value = np.where(den > _EPS, scale * num / np.maximum(den, _EPS), 0.0)
            used = np.unique(leaves)
            tree.tree_.value[used, :, 0] = value[used]

    def decision_function(self, X):
        """Raw scores: log-odds (binary, shape (n,)) or per-class scores (n, n_classes)."""
        return self._raw_predict(X)

    def predict_proba(self, X):
        """Class probabilities, shape (n_samples, n_classes)."""
        p = self._proba(self._raw_predict(X))
        if p.ndim == 1:
            return np.column_stack([1 - p, p])
        return p

    def predict(self, X):
        """Predict class labels."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def staged_predict_proba(self, X):
        """Yield class probabilities after each boosting round."""
        for raw in self._staged_raw_predict(X):
            p = self._proba(raw)
            yield np.column_stack([1 - p, p]) if p.ndim == 1 else p

    def staged_predict(self, X):
        """Yield class predictions after each boosting round."""
        for p in self.staged_predict_proba(X):
            yield self.classes_[np.argmax(p, axis=1)]

    def score(self, X, y, sample_weight=None):
        """Accuracy on (X, y)."""
        return accuracy_score(y, self.predict(X), sample_weight=sample_weight)

    def classification_report(self, X, y, **kwargs):
        """``sklearn.metrics.classification_report`` text for (X, y)."""
        return classification_report(y, self.predict(X), labels=self.classes_,
                                     target_names=[str(c) for c in self.classes_], **kwargs)

    def confusion_matrix(self, X, y):
        """Confusion matrix with rows and columns in ``classes_`` order."""
        return confusion_matrix(y, self.predict(X), labels=self.classes_)


#: Old name kept for code written against 1.0.0.
GBRF = GRFRegressor
