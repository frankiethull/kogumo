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

Limits: squared loss only, numeric features only, no categorical
splits or monotonic constraints. This is a residual corrector, not a
general gradient boosting replacement. NaN and infinite feature
values go to a learned missing direction at each split; targets must
be finite.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

try:
    from kogumo import _hgb
except ImportError as exc:  # pragma: no cover - broken install
    raise ImportError(
        "kogumo._hgb compiled extension is missing. Reinstall kogumo "
        "from a wheel, or build from source with a C++17 compiler "
        "available."
    ) from exc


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
        )

    def fit(self, X, y):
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
        state = _hgb.fit(X_arr, y_arr, self._params_tuple())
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
        state = {
            "init": self.model_state_["init"],
            "n_features": self.model_state_["n_features"],
            "thresholds": [
                t.tolist() for t in self.model_state_["thresholds"]
            ],
            "trees": [
                {key: values.tolist() for key, values in tree.items()}
                for tree in self.model_state_["trees"]
            ],
        }
        return np.asarray(
            _hgb.predict(state, X_arr, self._params_tuple()),
            dtype=np.float64,
        )
