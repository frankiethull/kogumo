# SPDX-License-Identifier: Apache-2.0
"""Readable scikit-learn wrappers for the kogumo extensions.

The functional core in :mod:`kogumo.extensions` works on out-of-fold
(OOF) predictions and quantile matrices that you compute yourself.
The three estimators here do that bookkeeping for you and compose
with clone, cross_val_score, and pipelines:

    from kogumo import CaruanaEnsemble, ConformalRegressor
    from kogumo import KogumoRegressor, ResidualBoostingRegressor

    conformal = ConformalRegressor(alpha=0.2, random_state=0)
    conformal.use(X_train, y_train)        # use() is an alias of fit()
    pred = conformal.predict(X_test)       # median
    lower, upper = conformal.predict_interval(X_test)   # 80% interval

    ensemble = CaruanaEnsemble([
        ("kogumo", KogumoRegressor(tier="zepto")),
        ("ridge", Ridge()),
    ])
    ensemble.use(X_train, y_train)
    print(ensemble.weights_)               # greedy pick shares, sum to 1

    boosted = ResidualBoostingRegressor()
    boosted.use(X_train, y_train)
    print(boosted.gate_)                   # did the gate allow boosting?

Honesty warnings, inherited from the functional core:

- Every diagnostic here rests on honest held-out predictions: a
  calibration split for conformal, OOF predictions for Caruana
  selection and for the boosting gate. In-context or in-sample
  predictions leak and make selection, gating, and calibration
  optimistic.
- For temporal data pass a blocked cv splitter (for example
  ``TimeSeriesSplit`` or a custom blocked splitter) to
  ``CaruanaEnsemble`` and ``ResidualBoostingRegressor``. Shuffled or
  stratified folds leak regime neighbors across the fold boundary.
  ``ConformalRegressor`` splits at random, so on temporal data its
  calibration rows are exchangeable with the context rows only if
  the series is stationary; when it is not, calibrate with the
  functional core on blocked OOF quantiles instead.
- Conformal calibration fixes aggregate coverage at the nominal
  level. It does not guarantee coverage in the tails or in any
  particular regime; ``method="mondrian"`` gives each
  predicted-median group its own correction when regime-conditional
  coverage matters.
- Residual boosting is gated on the OOF residual correlation. When
  residuals anti-correlate with their predictions, which temporal
  regime data tends to do, the wrapper refuses and predicts with the
  base estimator alone.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_is_fitted

from kogumo.extensions import (boost_gate, boost_shrinkage, caruana,
                               conformal_cqr, conformal_mondrian)
from kogumo.sklearn_api import KogumoRegressor, _as_numeric_target

__all__ = [
    "CaruanaEnsemble",
    "ConformalRegressor",
    "ResidualBoostingRegressor",
]


# -- shared input handling ------------------------------------------------
#
# Wrappers store n_features_in_ and feature_names_in_ the way
# KogumoRegressor does, validate query feature names against them,
# and otherwise pass X through untouched so sub-estimators see the
# same DataFrame or array the user gave the wrapper.


def _x_info(X):
    """Return (n_samples, n_features, feature names or None)."""
    if isinstance(X, pd.DataFrame):
        if X.shape[1] < 1:
            raise ValueError("X must have at least 1 feature column.")
        return X.shape[0], X.shape[1], [str(c) for c in X.columns]
    if isinstance(X, pd.Series):
        raise ValueError(
            "X is a Series; pass a DataFrame or a 2d array instead."
        )
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(
            f"X must be 2d with shape (n_samples, n_features), "
            f"got shape {arr.shape}."
        )
    if arr.shape[1] < 1:
        raise ValueError("X must have at least 1 feature column.")
    return arr.shape[0], arr.shape[1], None


def _validate_fit_inputs(X, y, min_samples):
    """Validate fit inputs; return (X, y_array, names, n_features)."""
    n_samples, n_features, names = _x_info(X)
    if n_samples < min_samples:
        raise ValueError(
            f"fit needs at least {min_samples} rows, got {n_samples}."
        )
    if not isinstance(X, pd.DataFrame):
        X = np.asarray(X)
    return X, _as_numeric_target(y, n_samples), names, n_features


def _set_feature_attrs(estimator, names, n_features):
    estimator.n_features_in_ = int(n_features)
    if names is not None:
        estimator.feature_names_in_ = np.asarray(names, dtype=object)
    elif hasattr(estimator, "feature_names_in_"):
        del estimator.feature_names_in_


def _prepare_query(estimator, X):
    """Check fitted state and feature names; return X for sub-estimators.

    Mirrors KogumoRegressor: mismatched feature names are an error,
    a names-versus-no-names mismatch is a warning. The returned X is
    adjusted so the fitted sub-estimators do not warn a second time.
    """
    check_is_fitted(estimator)
    _, n_features, names = _x_info(X)
    if n_features != estimator.n_features_in_:
        raise ValueError(
            f"X has {n_features} features, but "
            f"{type(estimator).__name__} was fitted with "
            f"{estimator.n_features_in_} features."
        )
    fitted_names = getattr(estimator, "feature_names_in_", None)
    if fitted_names is not None:
        if names is None:
            warnings.warn(
                "X does not have valid feature names, but "
                f"{type(estimator).__name__} was fitted with feature "
                "names.",
                UserWarning,
                stacklevel=3,
            )
            return pd.DataFrame(np.asarray(X), columns=list(fitted_names))
        if names != list(fitted_names):
            raise ValueError(
                "Feature names must match those seen during fit, in "
                f"the same order. Fitted: {list(fitted_names)}. "
                f"Got: {names}."
            )
        return X
    if names is not None:
        warnings.warn(
            "X has feature names, but "
            f"{type(estimator).__name__} was fitted without feature "
            "names.",
            UserWarning,
            stacklevel=3,
        )
        return np.asarray(X)
    return np.asarray(X)


def _slice_rows(X, index):
    if isinstance(X, pd.DataFrame):
        return X.iloc[index]
    return np.asarray(X)[index]


def _materialize_cv(cv):
    """Validate cv and make it reusable across OOF passes."""
    if isinstance(cv, bool):
        raise ValueError(f"cv must be an int >= 2 or a splitter, got {cv!r}.")
    if isinstance(cv, (int, np.integer)):
        if cv < 2:
            raise ValueError(f"cv must be at least 2, got {cv}.")
        return int(cv)
    if hasattr(cv, "split"):
        return cv
    # An iterable of (train, test) splits is consumed by the first
    # first OOF pass, so materialize it once for reuse.
    try:
        splits = [(np.asarray(tr), np.asarray(te)) for tr, te in cv]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"cv must be an int >= 2, a splitter, or an iterable of "
            f"(train, test) splits, got {cv!r}."
        ) from exc
    if len(splits) < 2:
        raise ValueError(f"cv must define at least 2 splits, got {len(splits)}.")
    return splits


def _oof_predict(estimator, X, y, cv):
    """Out-of-fold predictions for any splitter, partitions or not.

    cross_val_predict refuses non-partition splitters, but blocked
    temporal splitters such as TimeSeriesSplit are exactly what the
    OOF diagnostics here need, so the loop is spelled out. Rows a
    splitter never puts in a test fold (the first block of
    TimeSeriesSplit) stay NaN; callers run the functional core on
    the covered rows only. A row in several test folds gets the
    average of its predictions. Training rows with non-finite y are
    dropped per fold, which is how the residual pass handles rows
    the base pass never covered.
    """
    n_samples = y.shape[0]
    if isinstance(cv, (int, np.integer)):
        splits = KFold(n_splits=int(cv)).split(X, y)
    elif hasattr(cv, "split"):
        splits = cv.split(X, y)
    else:
        splits = iter(cv)
    total = np.zeros(n_samples, dtype=np.float64)
    counts = np.zeros(n_samples, dtype=np.int64)
    for train_index, test_index in splits:
        train_index = np.asarray(train_index)
        test_index = np.asarray(test_index)
        train_index = train_index[np.isfinite(y[train_index])]
        if train_index.size == 0 or test_index.size == 0:
            continue
        fitted = clone(estimator).fit(
            _slice_rows(X, train_index), y[train_index]
        )
        pred = np.asarray(
            fitted.predict(_slice_rows(X, test_index)), dtype=np.float64
        ).ravel()
        if pred.shape[0] != test_index.shape[0]:
            raise ValueError(
                f"{type(estimator).__name__} predict returned "
                f"{pred.shape[0]} values for {test_index.shape[0]} rows."
            )
        total[test_index] += pred
        counts[test_index] += 1
    oof = np.full(n_samples, np.nan, dtype=np.float64)
    covered = counts > 0
    oof[covered] = total[covered] / counts[covered]
    return oof


def _check_quantile_matrix(q, n_samples, owner):
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != n_samples:
        raise ValueError(
            f"{owner} predict_quantiles must return shape "
            f"({n_samples}, n_quantiles), got shape {q.shape}."
        )
    if q.shape[1] < 3:
        raise ValueError(
            f"{owner} predict_quantiles returned {q.shape[1]} quantile "
            "columns; at least 3 are needed for a lower, median, and "
            "upper column."
        )
    if not np.all(np.isfinite(q)):
        raise ValueError(f"{owner} predict_quantiles returned NaN or inf.")
    return q


def _quantile_columns(n_quantiles, alpha):
    """Lower, median, upper column indices for a quantile matrix.

    Columns are assumed to sit at evenly spaced levels
    1/(n+1), ..., n/(n+1), which for the 99 kogumo quantiles is
    0.01..0.99. The lower and upper columns are the ones nearest
    alpha/2 and 1 - alpha/2, so alpha=0.2 on 99 quantiles gives
    columns 9 and 89 (p10 and p90), matching the functional core
    defaults, and the median is column 49.
    """
    levels = (np.arange(n_quantiles) + 1.0) / (n_quantiles + 1.0)
    lower = int(np.argmin(np.abs(levels - alpha / 2.0)))
    median = int(np.argmin(np.abs(levels - 0.5)))
    upper = int(np.argmin(np.abs(levels - (1.0 - alpha / 2.0))))
    if not lower < median < upper:
        raise ValueError(
            f"alpha={alpha} does not resolve to distinct lower, median, "
            f"and upper columns in a {n_quantiles}-column quantile "
            "matrix; use a smaller alpha or more quantile columns."
        )
    return lower, median, upper


def _resolve_estimator(estimator):
    """Unfitted template for a base estimator param; None is kogumo."""
    if estimator is None:
        return KogumoRegressor()
    return clone(estimator)


def _finite_float(value):
    """float(value) when value is a finite non-bool scalar, else None."""
    if isinstance(value, (bool, str)) or not np.isscalar(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


# -- conformal ------------------------------------------------------------


class ConformalRegressor(RegressorMixin, BaseEstimator):
    """Conformalized quantile intervals around a quantile regressor.

    Splits the fit rows into a context set and a calibration set,
    fits a clone of the base estimator on the context rows, and
    calibrates its quantile interval on the held-out calibration
    rows with :func:`kogumo.conformal_cqr` (or
    :func:`kogumo.conformal_mondrian` per predicted-median group).
    The calibration rows are never in the base estimator's context,
    which is what makes the correction honest.

    Parameters
    ----------
    estimator : estimator or None, default=None
        Base quantile regressor. It must expose
        ``predict_quantiles(X)`` returning an (n_samples, n_quantiles)
        matrix with columns at evenly spaced levels (99 columns at
        0.01..0.99 for kogumo). None uses ``KogumoRegressor()``.
        The param itself is never mutated; a clone is fitted.
    alpha : float, default=0.2
        Miscoverage level; 0.2 gives an 80% interval. The interval
        columns are the quantile columns nearest alpha/2 and
        1 - alpha/2 (columns 9 and 89 for alpha=0.2 on 99 quantiles).
    method : {"cqr", "mondrian"}, default="cqr"
        "cqr" estimates one correction for all rows. "mondrian"
        estimates one correction per predicted-median group, for
        regime-conditional coverage when aggregate coverage hides a
        badly covered regime.
    calibration_size : float or int, default=0.2
        Calibration set size: a float in (0, 1) is a fraction of the
        fit rows (rounded up), an int is a row count. The remaining
        rows form the base estimator's context.
    n_groups : int, default=5
        Number of predicted-median groups for method="mondrian",
        split at calibration-set quantiles of the predicted median.
    random_state : int or None, default=None
        Seed for the context/calibration shuffle split.

    Attributes
    ----------
    estimator_ : estimator
        Fitted clone of the base estimator, fitted on context rows.
    correction_ : float
        Conformal correction (method="cqr" only), added to the upper
        quantile and subtracted from the lower quantile.
    corrections_ : ndarray of shape (n_groups,)
        Per-group corrections (method="mondrian" only).
    edges_ : ndarray of shape (n_groups + 1,)
        Predicted-median group edges (method="mondrian" only); the
        outer edges are -inf and inf.
    raw_cal_coverage_ : float
        Calibration coverage of the raw, uncalibrated interval.
    n_calibration_, n_context_ : int
        Calibration and context row counts.
    lower_col_, median_col_, upper_col_ : int
        Quantile column indices used for the interval and median.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of str
        Feature names seen during fit, when X was a DataFrame.

    Notes
    -----
    The split is a seeded shuffle, so calibration and context rows
    are exchangeable draws from the fit data. That is the right
    assumption for iid tables. On temporal data a shuffled split
    mixes regimes across the split; when the series is not
    stationary, prefer the functional core on blocked out-of-fold
    quantiles. Calibration fixes aggregate coverage at the nominal
    level; it does not guarantee tail or per-regime coverage, which
    is what method="mondrian" is for.

    Examples
    --------
    >>> from kogumo import ConformalRegressor, KogumoRegressor
    >>> model = ConformalRegressor(
    ...     estimator=KogumoRegressor(tier="zepto"), alpha=0.2,
    ...     random_state=0)
    >>> model.use(X_train, y_train)          # doctest: +SKIP
    >>> lower, upper = model.predict_interval(X_test)  # doctest: +SKIP
    """

    def __init__(
        self,
        estimator=None,
        alpha=0.2,
        method="cqr",
        calibration_size=0.2,
        n_groups=5,
        random_state=None,
    ):
        self.estimator = estimator
        self.alpha = alpha
        self.method = method
        self.calibration_size = calibration_size
        self.n_groups = n_groups
        self.random_state = random_state

    def fit(self, X, y):
        """Split, fit the base estimator, and calibrate. Returns self."""
        if self.method not in ("cqr", "mondrian"):
            raise ValueError(
                f"method must be 'cqr' or 'mondrian', got {self.method!r}."
            )
        alpha = _finite_float(self.alpha)
        if alpha is None or not 0.0 < alpha < 1.0:
            raise ValueError(
                f"alpha must be a scalar in (0, 1), got {self.alpha!r}."
            )
        if self.random_state is not None and (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, (int, np.integer))
        ):
            raise ValueError(
                f"random_state must be an int or None, "
                f"got {self.random_state!r}."
            )
        X, y, names, n_features = _validate_fit_inputs(X, y, min_samples=4)
        n_samples = y.shape[0]
        if isinstance(self.calibration_size, bool):
            raise ValueError(
                "calibration_size must be a float in (0, 1) or an int "
                f"row count, got {self.calibration_size!r}."
            )
        calibration_fraction = _finite_float(self.calibration_size)
        if isinstance(self.calibration_size, (int, np.integer)):
            n_calibration = int(self.calibration_size)
        elif calibration_fraction is not None \
                and 0.0 < calibration_fraction < 1.0:
            n_calibration = int(
                math.ceil(calibration_fraction * n_samples)
            )
        else:
            raise ValueError(
                "calibration_size must be a float in (0, 1) or an int "
                f"row count, got {self.calibration_size!r}."
            )
        if not 1 <= n_calibration <= n_samples - 2:
            raise ValueError(
                f"calibration_size={self.calibration_size!r} gives "
                f"{n_calibration} calibration rows out of {n_samples}; "
                "at least 1 calibration row and 2 context rows are "
                "needed."
            )
        base = _resolve_estimator(self.estimator)
        if not callable(getattr(base, "predict_quantiles", None)):
            raise ValueError(
                "ConformalRegressor estimator must expose "
                "predict_quantiles(X) returning a quantile matrix; "
                f"{type(base).__name__} does not. Pass a "
                "KogumoRegressor or another quantile regressor."
            )

        rng = np.random.default_rng(self.random_state)
        permutation = rng.permutation(n_samples)
        # Sorted within each side so context order (which kogumo caps
        # from the end) and calibration order stay as given.
        cal_index = np.sort(permutation[:n_calibration])
        context_index = np.sort(permutation[n_calibration:])

        base.fit(_slice_rows(X, context_index), y[context_index])
        q_cal = _check_quantile_matrix(
            base.predict_quantiles(_slice_rows(X, cal_index)),
            n_calibration,
            type(base).__name__,
        )
        lower_col, median_col, upper_col = _quantile_columns(
            q_cal.shape[1], alpha
        )
        y_cal = y[cal_index]
        raw_coverage = float(np.mean(
            (y_cal >= q_cal[:, lower_col]) & (y_cal <= q_cal[:, upper_col])
        ))
        if self.method == "cqr":
            result = conformal_cqr(
                q_cal, y_cal, q_cal, alpha=alpha,
                lower=lower_col, upper=upper_col,
            )
            self.correction_ = float(result.correction)
            for attr in ("corrections_", "edges_"):
                if hasattr(self, attr):
                    delattr(self, attr)
        else:
            median_cal = q_cal[:, median_col]
            result = conformal_mondrian(
                q_cal, y_cal, q_cal, median_cal, median_cal,
                alpha=alpha, lower=lower_col, upper=upper_col,
                n_groups=self.n_groups,
            )
            self.corrections_ = np.asarray(result.corrections, dtype=np.float64)
            self.edges_ = np.asarray(result.edges, dtype=np.float64)
            if hasattr(self, "correction_"):
                del self.correction_

        self.estimator_ = base
        self.raw_cal_coverage_ = raw_coverage
        self.n_calibration_ = int(n_calibration)
        self.n_context_ = int(n_samples - n_calibration)
        self.lower_col_ = lower_col
        self.median_col_ = median_col
        self.upper_col_ = upper_col
        self.n_quantiles_ = int(q_cal.shape[1])
        _set_feature_attrs(self, names, n_features)
        return self

    def use(self, X, y):
        """Use the model on labeled rows. Exact alias of fit()."""
        return self.fit(X, y)

    def _corrections_for(self, median):
        if self.method == "cqr":
            return np.full(median.shape, self.correction_, dtype=np.float64)
        # Right-closed bins, matching conformal_mondrian: a median
        # exactly on an interior edge belongs to the lower group.
        groups = np.searchsorted(self.edges_[1:-1], median, side="left")
        return self.corrections_[groups]

    def _raw_quantiles(self, X):
        X_query = _prepare_query(self, X)
        q = _check_quantile_matrix(
            self.estimator_.predict_quantiles(X_query),
            _x_info(X)[0],
            type(self.estimator_).__name__,
        )
        if q.shape[1] != self.n_quantiles_:
            raise ValueError(
                f"estimator_ returned {q.shape[1]} quantile columns, "
                f"but calibration used {self.n_quantiles_}."
            )
        return q

    def predict(self, X):
        """Predict point values: the base estimator's median quantile."""
        q = self._raw_quantiles(X)
        return q[:, self.median_col_]

    def predict_interval(self, X):
        """Calibrated (lower, upper) interval bounds, 1d arrays.

        The nominal coverage is 1 - alpha. Bounds are clipped so the
        interval always contains the predicted median, even when the
        correction is negative enough to pull a bound past it.
        """
        q = self._raw_quantiles(X)
        median = q[:, self.median_col_]
        correction = self._corrections_for(median)
        lower = np.minimum(q[:, self.lower_col_] - correction, median)
        upper = np.maximum(q[:, self.upper_col_] + correction, median)
        return lower, upper

    def predict_quantiles(self, X):
        """Quantile matrix with the interval columns calibrated.

        Only the lower and upper interval columns (lower_col_ and
        upper_col_, columns 9 and 89 for alpha=0.2 on 99 quantiles)
        are adjusted, by the conformal correction; every other
        column is the base estimator's raw quantile. The adjusted
        columns are clipped to stay on their side of the median, so
        lower <= median <= upper always holds, but monotonicity
        against neighboring unadjusted columns is not guaranteed
        when the correction is large.
        """
        q = self._raw_quantiles(X).copy()
        median = q[:, self.median_col_]
        correction = self._corrections_for(median)
        q[:, self.lower_col_] = np.minimum(
            q[:, self.lower_col_] - correction, median
        )
        q[:, self.upper_col_] = np.maximum(
            q[:, self.upper_col_] + correction, median
        )
        return q


# -- Caruana ensemble -----------------------------------------------------


class CaruanaEnsemble(RegressorMixin, BaseEstimator):
    """Caruana greedy ensemble selection over candidate regressors.

    Computes honest out-of-fold predictions for every candidate,
    runs greedy selection with replacement
    (:func:`kogumo.caruana`) on those predictions, then refits a
    clone of every candidate on the full data. Prediction is the
    pick-share weighted sum of the refitted candidates.

    Parameters
    ----------
    estimators : list of estimators or (name, estimator) tuples
        Candidate regressors, in VotingRegressor style. Bare
        estimators are named after their class (lowercased, with a
        numeric suffix when a class repeats); explicit names must be
        unique. Any scikit-learn regressor works, including
        KogumoRegressor tiers and context variants.
    cv : int or cross-validation splitter, default=5
        Folds for the out-of-fold predictions. An int uses
        contiguous KFold splits without shuffling. For temporal data
        pass a blocked splitter (for example ``TimeSeriesSplit``);
        shuffled or stratified folds leak regime neighbors and
        selection will chase the leak. Non-partition splitters are
        fine: selection runs on the rows the splitter puts in a
        test fold.
    max_picks : int, default=30
        Maximum greedy picks, with replacement.
    tol : float, default=1e-4
        Stop picking when another pick improves out-of-fold RMSE by
        no more than tol. The first pick is always made.

    Attributes
    ----------
    weights_ : dict of str to float
        Ensemble weight per candidate name, sums to 1.
    counts_ : dict of str to int
        Greedy pick count per candidate name.
    picks_ : list of str
        Candidate names in pick order.
    oof_rmse_ : float
        Out-of-fold RMSE of the selected ensemble.
    single_rmse_ : dict of str to float
        Out-of-fold RMSE of each candidate alone.
    estimators_ : list of estimators
        Candidates refitted on the full data, in input order.
    estimator_names_ : list of str
        Candidate names, in input order.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of str
        Feature names seen during fit, when X was a DataFrame.

    Notes
    -----
    Selection is only as honest as the folds: every out-of-fold row
    is predicted by a clone that never saw it, in context or in
    training. Zero-weight candidates are still refitted (so
    estimators_ is complete) but skipped at predict time.

    Examples
    --------
    >>> from sklearn.linear_model import Ridge
    >>> from kogumo import CaruanaEnsemble, KogumoRegressor
    >>> ensemble = CaruanaEnsemble([
    ...     ("kogumo", KogumoRegressor(tier="zepto")),
    ...     ("ridge", Ridge()),
    ... ])
    >>> ensemble.use(X_train, y_train)       # doctest: +SKIP
    >>> ensemble.weights_                    # doctest: +SKIP
    """

    def __init__(self, estimators, cv=5, max_picks=30, tol=1e-4):
        self.estimators = estimators
        self.cv = cv
        self.max_picks = max_picks
        self.tol = tol

    def _named_estimators(self):
        if not isinstance(self.estimators, (list, tuple)) \
                or len(self.estimators) == 0:
            raise ValueError(
                "estimators must be a non-empty list of estimators or "
                f"(name, estimator) tuples, got {self.estimators!r}."
            )
        named = []
        used = set()
        for entry in self.estimators:
            if isinstance(entry, (list, tuple)):
                if len(entry) != 2 or not isinstance(entry[0], str):
                    raise ValueError(
                        "estimators entries must be estimators or "
                        f"(name, estimator) tuples, got {entry!r}."
                    )
                name, estimator = entry
                if name in used:
                    raise ValueError(
                        f"estimators has duplicate name {name!r}; "
                        "names must be unique."
                    )
            else:
                estimator = entry
                base_name = type(estimator).__name__.lower()
                name = base_name
                suffix = 1
                while name in used:
                    name = f"{base_name}{suffix}"
                    suffix += 1
            if not callable(getattr(estimator, "fit", None)) \
                    or not callable(getattr(estimator, "predict", None)):
                raise ValueError(
                    f"estimator {name!r} ({type(estimator).__name__}) "
                    "must expose fit and predict."
                )
            used.add(name)
            named.append((name, estimator))
        return named

    def fit(self, X, y):
        """Select weights on OOF predictions, refit all. Returns self."""
        named = self._named_estimators()
        cv = _materialize_cv(self.cv)
        X, y, names, n_features = _validate_fit_inputs(X, y, min_samples=4)

        oof = pd.DataFrame(index=range(y.shape[0]), dtype=np.float64)
        for name, estimator in named:
            oof[name] = _oof_predict(estimator, X, y, cv)
        # Non-partition splitters (TimeSeriesSplit) never test some
        # rows; selection runs on the covered rows only.
        covered = np.isfinite(oof.to_numpy()).all(axis=1)
        if covered.sum() < 5:
            raise ValueError(
                f"cv covered only {int(covered.sum())} rows with "
                "out-of-fold predictions; at least 5 are needed for "
                "ensemble selection. Use more folds or a partition "
                "splitter."
            )
        result = caruana(oof.loc[covered], y[covered],
                         max_picks=self.max_picks, tol=self.tol)

        fitted = []
        for _, estimator in named:
            fitted.append(clone(estimator).fit(X, y))

        self.weights_ = dict(result.weights)
        self.counts_ = dict(result.counts)
        self.picks_ = list(result.picks)
        self.oof_rmse_ = float(result.oof_rmse)
        self.single_rmse_ = dict(result.single_rmse)
        self.estimators_ = fitted
        self.estimator_names_ = [name for name, _ in named]
        _set_feature_attrs(self, names, n_features)
        return self

    def use(self, X, y):
        """Use the ensemble on labeled rows. Exact alias of fit()."""
        return self.fit(X, y)

    def predict(self, X):
        """Weighted sum of candidate predictions (zero weights skipped)."""
        X_query = _prepare_query(self, X)
        total = np.zeros(_x_info(X)[0], dtype=np.float64)
        for name, estimator in zip(self.estimator_names_, self.estimators_):
            weight = self.weights_[name]
            if weight == 0.0:
                continue
            total += weight * np.asarray(
                estimator.predict(X_query), dtype=np.float64
            ).ravel()
        return total

    def predict_quantiles(self, X):
        """Weighted quantile matrix, when every candidate supports it.

        Raises a clear error naming the candidates that do not expose
        predict_quantiles; there is no honest way to blend a point
        prediction into a quantile matrix. Zero-weight candidates
        are checked too, then skipped in the weighted sum.
        """
        X_query = _prepare_query(self, X)
        missing = [
            name
            for name, estimator in zip(
                self.estimator_names_, self.estimators_
            )
            if not callable(getattr(estimator, "predict_quantiles", None))
        ]
        if missing:
            raise ValueError(
                "CaruanaEnsemble predict_quantiles needs every "
                "candidate to expose predict_quantiles; missing for "
                f"{missing}. Use predict() for the point ensemble."
            )
        total = None
        for name, estimator in zip(self.estimator_names_, self.estimators_):
            weight = self.weights_[name]
            if weight == 0.0:
                continue
            q = _check_quantile_matrix(
                estimator.predict_quantiles(X_query),
                _x_info(X)[0],
                name,
            )
            if total is None:
                total = weight * q
            else:
                if q.shape != total.shape:
                    raise ValueError(
                        f"candidate {name!r} returned quantile shape "
                        f"{q.shape}, expected {total.shape}; candidates "
                        "must agree on the number of quantile columns."
                    )
                total = total + weight * q
        return total


# -- gated residual boosting ----------------------------------------------


class ResidualBoostingRegressor(RegressorMixin, BaseEstimator):
    """Residual boosting behind an out-of-fold correlation gate.

    Computes out-of-fold predictions for the base estimator, then
    out-of-fold predictions of its residuals from a second estimator,
    and lets :func:`kogumo.boost_gate` decide: boosting happens only
    when the residual predictions correlate positively with the true
    residuals. When the gate refuses, or the chosen shrinkage is 0,
    the wrapper is just the base estimator refitted on the full
    data, and ``gate_`` explains why.

    Parameters
    ----------
    estimator : estimator or None, default=None
        Base regressor. None uses ``KogumoRegressor()``. The param
        itself is never mutated; clones are fitted.
    residual_estimator : estimator, "hgb", or None, default=None
        Second-pass regressor for the residuals. None uses a clone
        of the base estimator (so the default boosts kogumo with
        kogumo). "hgb" uses the vendored histogram gradient
        boosting tree learner (:class:`kogumo.HGBRegressor`,
        defaults max_iter=200, learning_rate=0.06,
        max_leaf_nodes=31) as an external residual corrector; on
        the census income many-table testbed it captured about six
        times the pinball gain of self-boosting (held-state
        pinball 0.17350 to 0.1707 vs 0.17306). Pass an
        HGBRegressor instance to tune its hyperparameters. Either
        way the out-of-fold gate decides whether boosting happens.
    cv : int or cross-validation splitter, default=5
        Folds for both out-of-fold passes. An int uses contiguous
        KFold splits without shuffling. For temporal data pass a
        blocked splitter (for example ``TimeSeriesSplit``);
        shuffled or stratified folds leak regime neighbors and
        inflate the residual correlation.
    shrinkage : "auto" or float, default="auto"
        "auto" picks the shrinkage on out-of-fold RMSE with
        :func:`kogumo.boost_shrinkage`. A float in [0, 1] fixes the
        shrinkage. Either way the gate still applies: a fixed
        shrinkage does not override a refusing gate.
    min_corr : float, default=0.0
        Minimum out-of-fold residual correlation required to boost.
        Boosting is allowed only when the correlation is strictly
        greater.
    oof_num_estimators : int or None, default=None
        Estimators for the base out-of-fold pass only. None inherits
        the base estimator's ``num_estimators``, so OOF and predict
        use the same-size ensemble. A smaller value is an explicit
        speed approximation: residuals, gate, and shrinkage are then
        estimated on the reduced predictor while prediction keeps
        the full count. Evidence is narrow: an hgb residual delta fit
        against 2-estimator OOF transferred to an 8-estimator
        ensemble on 28 atto TabArena splits (geo RMSE ratio 0.9794,
        15 wins, 0 losses, 13 ties). No evidence covers self-boost
        residual passes, Caruana, conformal, calibration, or
        classification, so this argument exists on the boosting
        wrapper only and the residual pass always runs at the full
        count. Requires a base estimator with a ``num_estimators``
        parameter.

    Attributes
    ----------
    estimator_ : estimator
        Base estimator refitted on the full data.
    residual_estimator_ : estimator or None
        Residual estimator refitted against the out-of-fold
        residual targets (every row for a partition splitter), or
        None when boosting was refused or the shrinkage is 0.
    gate_ : BoostGateResult
        The gate decision, with ``boost``, ``resid_corr``, and
        ``reason``.
    shrinkage_ : float
        Effective shrinkage applied at predict time; 0.0 when
        boosting is inactive.
    resid_corr_ : float
        Out-of-fold residual correlation (same as gate_.resid_corr).
    base_oof_rmse_ : float
        Out-of-fold RMSE of the unboosted base estimator.
    num_estimators_ : int or None
        Base estimator count used at predict time, when the base
        estimator exposes one.
    oof_num_estimators_ : int or None
        Estimator count used for the base OOF pass. Equals
        ``num_estimators_`` unless the opt-in reduction was used.
    oof_rmse_ : float
        Out-of-fold RMSE at the effective shrinkage.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of str
        Feature names seen during fit, when X was a DataFrame.

    Notes
    -----
    The residual estimator is refitted on every row that has an
    out-of-fold residual as its target. Each target is honest (the
    base clone that produced it never saw that row), which is the
    stacking-style target that keeps the second pass from learning
    in-context leakage. Never substitute in-context residuals: they
    leak and the gate will wave through boosting that hurts.

    Measured behavior behind the gate: boosting a tiny TFM with
    itself works on iid tables (residual correlation +0.10 to +0.34)
    and fails on temporal regime data (correlation -0.34 measured).
    The gate is the difference between the two. One gated round is
    the whole effect: a second round's out-of-fold residual
    predictions anti-correlate on the testbeds measured, for both
    self-boosting and the tree corrector.

    Examples
    --------
    >>> from kogumo import ResidualBoostingRegressor
    >>> boosted = ResidualBoostingRegressor(cv=5)
    >>> boosted.use(X_train, y_train)        # doctest: +SKIP
    >>> boosted.gate_.boost, boosted.shrinkage_  # doctest: +SKIP
    """

    def __init__(
        self,
        estimator=None,
        residual_estimator=None,
        cv=5,
        shrinkage="auto",
        min_corr=0.0,
        oof_num_estimators=None,
    ):
        self.estimator = estimator
        self.residual_estimator = residual_estimator
        self.cv = cv
        self.shrinkage = shrinkage
        self.min_corr = min_corr
        self.oof_num_estimators = oof_num_estimators

    def fit(self, X, y):
        """Run the gate on OOF predictions, refit, return self."""
        if not (isinstance(self.shrinkage, str)
                and self.shrinkage == "auto"):
            shrinkage_value = _finite_float(self.shrinkage)
            if shrinkage_value is None \
                    or not 0.0 <= shrinkage_value <= 1.0:
                raise ValueError(
                    "shrinkage must be 'auto' or a float in [0, 1], "
                    f"got {self.shrinkage!r}."
                )
        min_corr = _finite_float(self.min_corr)
        if min_corr is None:
            raise ValueError(
                f"min_corr must be a finite scalar, got {self.min_corr!r}."
            )
        cv = _materialize_cv(self.cv)
        X, y, names, n_features = _validate_fit_inputs(X, y, min_samples=4)

        base_template = _resolve_estimator(self.estimator)
        if self.residual_estimator is None:
            residual_template = clone(base_template)
        elif isinstance(self.residual_estimator, str):
            if self.residual_estimator != "hgb":
                raise ValueError(
                    "residual_estimator string must be 'hgb', got "
                    f"{self.residual_estimator!r}"
                )
            from kogumo.hgb import HGBRegressor

            residual_template = HGBRegressor()
        else:
            residual_template = clone(self.residual_estimator)

        if self.oof_num_estimators is not None and (
            isinstance(self.oof_num_estimators, bool)
            or not isinstance(self.oof_num_estimators,
                              (int, np.integer))
            or self.oof_num_estimators < 1
        ):
            raise ValueError(
                "oof_num_estimators must be a positive int or None, "
                f"got {self.oof_num_estimators!r}."
            )
        base_count = getattr(base_template, "num_estimators", None)
        if self.oof_num_estimators is None:
            oof_template = base_template
            oof_count = base_count
        else:
            if base_count is None or not hasattr(
                    base_template, "set_params"):
                raise ValueError(
                    "oof_num_estimators requires a base estimator "
                    "with a num_estimators parameter; "
                    f"{type(base_template).__name__} does not expose "
                    "one."
                )
            oof_template = clone(base_template).set_params(
                num_estimators=int(self.oof_num_estimators))
            oof_count = int(self.oof_num_estimators)
        base_oof = _oof_predict(oof_template, X, y, cv)
        residuals = y - base_oof  # NaN where the splitter never tested
        resid_oof = _oof_predict(residual_template, X, residuals, cv)
        # Gate and shrinkage run on rows both passes covered. With a
        # partition splitter that is every row; with TimeSeriesSplit
        # the earliest blocks drop out, which is the honest price of
        # blocked folds.
        covered = np.isfinite(base_oof) & np.isfinite(resid_oof)
        if covered.sum() < 5:
            raise ValueError(
                f"cv covered only {int(covered.sum())} rows with "
                "out-of-fold predictions from both passes; at least 5 "
                "are needed for the boosting gate. Use more folds or "
                "a partition splitter."
            )
        base_covered = base_oof[covered]
        resid_covered = resid_oof[covered]
        y_covered = y[covered]

        gate = boost_gate(base_covered, resid_covered, y_covered,
                          min_corr=min_corr)
        if self.shrinkage == "auto":
            shrink = boost_shrinkage(base_covered, resid_covered, y_covered)
            chosen = float(shrink.lr)
            base_oof_rmse = float(shrink.base_rmse)
            oof_rmse = float(shrink.oof_rmse)
        else:
            chosen = float(self.shrinkage)
            base_oof_rmse = float(np.sqrt(
                np.mean((base_covered - y_covered) ** 2)
            ))
            oof_rmse = float(np.sqrt(np.mean(
                (base_covered + chosen * resid_covered - y_covered) ** 2
            )))

        self.estimator_ = clone(base_template).fit(X, y)
        if gate.boost and chosen > 0.0:
            # Refit on every row that has an honest OOF residual
            # target (all rows for a partition splitter).
            has_target = np.isfinite(residuals)
            self.residual_estimator_ = clone(residual_template).fit(
                _slice_rows(X, np.flatnonzero(has_target)),
                residuals[has_target],
            )
            self.shrinkage_ = chosen
            self.oof_rmse_ = oof_rmse
        else:
            self.residual_estimator_ = None
            self.shrinkage_ = 0.0
            self.oof_rmse_ = base_oof_rmse
        self.gate_ = gate
        self.num_estimators_ = (
            int(base_count) if base_count is not None else None)
        self.oof_num_estimators_ = (
            int(oof_count) if oof_count is not None else None)
        self.resid_corr_ = float(gate.resid_corr)
        self.base_oof_rmse_ = base_oof_rmse
        _set_feature_attrs(self, names, n_features)
        return self

    def use(self, X, y):
        """Use the model on labeled rows. Exact alias of fit()."""
        return self.fit(X, y)

    def predict(self, X):
        """Base prediction plus shrinkage times residual prediction."""
        X_query = _prepare_query(self, X)
        pred = np.asarray(
            self.estimator_.predict(X_query), dtype=np.float64
        ).ravel()
        if self.residual_estimator_ is not None and self.shrinkage_ > 0.0:
            pred = pred + self.shrinkage_ * np.asarray(
                self.residual_estimator_.predict(X_query), dtype=np.float64
            ).ravel()
        return pred
