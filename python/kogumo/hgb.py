# SPDX-License-Identifier: Apache-2.0
"""Histogram gradient boosting, vendored C++ core (hgb.cpp).

This is the tree residual learner behind
``ResidualBoostingRegressor(residual_estimator="hgb")``. It is a
clean-room, squared-error histogram booster (255 value bins plus a
missing bin, leaf-wise growth, L2 leaf regularization, shrinkage),
implemented once in ``hgb.hpp`` and vendored into both the Python and
R packages so results are identical across languages. No XGBoost,
LightGBM, or CatBoost dependency.

Why it exists: on the census income many-table testbed, a gated tree
residual corrector captured about six times the pinball gain of
kogumo boosting itself (held-state pinball 0.17350 to 0.1707 with
trees vs 0.17306 self-boost). Trees find axis-aligned interaction
structure in residuals that the in-context model smooths over. It is
opt-in: the default residual estimator stays kogumo itself, and the
out-of-fold gate decides whether any correction is applied at all.

``HGBClassifier`` is the binary logistic sibling (gradient p - y,
hessian p(1-p), same histogram core); multiclass classification
boosting fits one logistic booster per class, one-vs-rest log-odds
corrections, in ``kogumo.classification``. Numeric features only, no
categorical
splits or monotonic constraints. This is a residual corrector, not a
general gradient boosting replacement. NaN and infinite feature
values go to a learned missing direction at each split; targets must
be finite.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

# The compiled extension is optional at import time: a source
# install without a C++17 toolchain must not make the whole package
# unusable. The clear error surfaces only when an HGB estimator (or
# hgb residual boosting, which fits one) is actually used.
try:
    from kogumo import _hgb
except ImportError as exc:  # pragma: no cover - missing extension
    _hgb = None
    _HGB_IMPORT_ERROR = exc
else:
    _HGB_IMPORT_ERROR = None


def _require_hgb():
    if _hgb is None:
        raise ImportError(
            "kogumo._hgb compiled extension is missing, so HGB "
            "estimators and hgb residual boosting are unavailable. "
            "Reinstall kogumo from a wheel, or build from source "
            "with a C++17 compiler available. The rest of kogumo "
            "works without it."
        ) from _HGB_IMPORT_ERROR
    return _hgb


def _as_float_matrix(X, name="X"):
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}")
    return np.ascontiguousarray(arr)


class HGBRegressor(RegressorMixin, BaseEstimator):
    """Squared-error histogram gradient boosting (vendored hgb.cpp).

    Parameters mirror the R ``kogumo_hgb()`` defaults exactly:
    ``max_iter=200``, ``learning_rate=0.06``, ``max_leaf_nodes=31``,
    ``min_samples_leaf=20``, ``l2_regularization=0.0``,
    ``max_bins=255``, ``early_stopping=False``, ``random_state=7``.

    Attributes
    ----------
    n_trees_ : int
        Trees actually grown (early stopping can cut this short).
    n_features_in_ : int
    feature_names_in_ : ndarray of str, when X was a DataFrame.
    """

    def __init__(
        self,
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.0,
        max_bins=255,
        early_stopping=False,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=7,
    ):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.max_bins = max_bins
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

    def _params_tuple(self):
        seed = 7 if self.random_state is None else int(self.random_state)
        return (
            int(self.max_iter),
            float(self.learning_rate),
            int(self.max_leaf_nodes),
            int(self.min_samples_leaf),
            float(self.l2_regularization),
            int(self.max_bins),
            int(bool(self.early_stopping)),
            float(self.validation_fraction),
            int(self.n_iter_no_change),
            seed % (2**64),
            int(getattr(self, "_loss_code", 0)),
        )

    def fit(self, X, y, sample_weight=None, init_offset=None):
        names = None
        if hasattr(X, "columns"):
            names = np.asarray([str(c) for c in X.columns], dtype=object)
        X_arr = _as_float_matrix(X)
        y_arr = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"X has {X_arr.shape[0]} rows, y has {y_arr.shape[0]}"
            )
        if X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError("X must have at least one row and one column")
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("y must be finite for hgb residual boosting")
        weight_arr = None
        if sample_weight is not None:
            weight_arr = np.ascontiguousarray(
                np.asarray(sample_weight, dtype=np.float64).ravel())
            if weight_arr.shape[0] != X_arr.shape[0] or np.any(
                    weight_arr < 0) or not np.all(np.isfinite(weight_arr)):
                raise ValueError(
                    "sample_weight must be finite, nonnegative, len(X)")
        offset_arr = None
        if init_offset is not None:
            offset_arr = np.ascontiguousarray(
                np.asarray(init_offset, dtype=np.float64).ravel())
            if offset_arr.shape[0] != X_arr.shape[0] or not np.all(
                    np.isfinite(offset_arr)):
                raise ValueError("init_offset must be finite, len(X)")
        state = _require_hgb().fit(X_arr, y_arr,
                                   self._params_tuple(),
                                   weight_arr, offset_arr)
        # Store as numpy arrays so the fitted model pickles cleanly.
        self.model_state_ = {
            "init": float(state["init"]),
            "n_features": int(state["n_features"]),
            "thresholds": [
                np.asarray(t, dtype=np.float64) for t in state["thresholds"]
            ],
            "trees": [
                {
                    key: np.asarray(
                        values,
                        dtype=np.float64
                        if key in ("value", "threshold")
                        else np.int64,
                    )
                    for key, values in tree.items()
                }
                for tree in state["trees"]
            ],
        }
        # Serialized predict state, built once here instead of on
        # every predict call.
        self._predict_state_ = {
            "init": self.model_state_["init"],
            "n_features": self.model_state_["n_features"],
            "thresholds": [
                t.tolist()
                for t in self.model_state_["thresholds"]
            ],
            "trees": [
                {key: values.tolist()
                 for key, values in tree.items()}
                for tree in self.model_state_["trees"]
            ],
        }
        self.n_trees_ = len(self.model_state_["trees"])
        self.n_features_in_ = int(X_arr.shape[1])
        if names is not None:
            self.feature_names_in_ = names
        return self

    def predict(self, X):
        if not hasattr(self, "model_state_"):
            raise ValueError("HGBRegressor is not fitted")
        X_arr = _as_float_matrix(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X_arr.shape[1]} features, fit saw "
                f"{self.n_features_in_}"
            )
        state = getattr(self, "_predict_state_", None)
        if state is None:
            # Model pickled before the cache existed: build it once.
            state = {
                "init": self.model_state_["init"],
                "n_features": self.model_state_["n_features"],
                "thresholds": [
                    t.tolist()
                    for t in self.model_state_["thresholds"]
                ],
                "trees": [
                    {key: values.tolist()
                     for key, values in tree.items()}
                    for tree in self.model_state_["trees"]
                ],
            }
            self._predict_state_ = state
        return np.asarray(
            _require_hgb().predict(state, X_arr,
                                   self._params_tuple()),
            dtype=np.float64,
        )


class HGBClassifier(ClassifierMixin, HGBRegressor):
    """Binary logistic histogram gradient boosting (vendored hgb.cpp).

    Same defaults and core as ``HGBRegressor``; the loss is logistic
    (gradient p - y, hessian p(1-p) floored at 1e-6), the intercept
    is the smoothed weighted log-odds of y, and ``predict`` returns
    log-odds scores. ``fit(..., init_offset=base_log_odds)`` fits a
    correction on top of a base model: the intercept is then 0 and
    ``predict`` returns the correction alone, which is how gated
    log-odds residual boosting uses it. Multiclass is one-vs-rest:
    one ``HGBClassifier`` per class, see
    ``kogumo.classification.LogOddsBoostingClassifier``. Mirrors R
    ``kogumo_hgb_classifier()``.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
    n_trees_, n_features_in_ : as ``HGBRegressor``.
    """

    _loss_code = 1

    def fit(self, X, y, sample_weight=None, init_offset=None):
        y_arr = np.asarray(y).ravel()
        classes = np.unique(y_arr)
        if classes.shape[0] != 2:
            raise ValueError(
                "HGBClassifier is binary; got "
                f"{classes.shape[0]} classes. Multiclass uses one "
                "booster per class (one-vs-rest).")
        self.classes_ = classes
        binary = (y_arr == classes[1]).astype(np.float64)
        return super().fit(X, binary, sample_weight=sample_weight,
                           init_offset=init_offset)

    def decision_function(self, X):
        """Log-odds score (correction only when fit with init_offset)."""
        return super().predict(X)

    def predict_proba(self, X):
        """Class probabilities, columns ordered as ``classes_``.

        When fit with ``init_offset`` these are probabilities of
        offset + correction only if the caller passed the full base
        log-odds as the offset at fit time; for query rows the base
        log-odds must be added by the caller (see
        ``LogOddsBoostingClassifier``), so prefer that wrapper for
        residual boosting.
        """
        score = self.decision_function(X)
        p1 = 1.0 / (1.0 + np.exp(-np.clip(score, -35, 35)))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
