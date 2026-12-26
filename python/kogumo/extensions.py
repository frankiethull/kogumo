# SPDX-License-Identifier: Apache-2.0
"""Native extensions: conformal calibration, Caruana ensembling, gated
residual boosting.

These are Python ports of the R implementations in ``r/R/conformal.R``,
``r/R/ensemble.R``, and ``r/R/boost.R``, with identical semantics.
Native numpy only; there is no pyconformal dependency. CQR is one
empirical quantile of conformity scores, Mondrian is CQR per group,
Caruana selection is greedy with replacement, and residual boosting is
gated on the out-of-fold residual correlation.

Honesty warnings, which apply to every function here:

- Out-of-fold (OOF) predictions must be honest: every OOF row must be
  predicted by a model that never saw that row, in context or in
  training. In-context residuals leak and make every diagnostic here
  optimistic.
- Use blocked folds for temporal data. Stratified or shuffled folds on
  a time series leak regime neighbors across the fold boundary, and
  selection, gating, and calibration will chase the leak.
- Conformal calibration fixes aggregate coverage. It does not
  guarantee coverage in the tails or in any particular regime; use
  Mondrian calibration when regime-conditional coverage matters.
- Check the residual correlation gate before boosting. Boosting works
  when residuals carry predictable structure and hurts when they
  anti-correlate, which is what temporal regime data tends to do.

All five functions return frozen dataclasses. Array fields are float64
numpy arrays; named candidates (Caruana) use dicts keyed by candidate
name, matching the named vectors in R.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "BoostGateResult",
    "BoostShrinkageResult",
    "CaruanaResult",
    "ConformalCQRResult",
    "ConformalMondrianResult",
    "boost_gate",
    "boost_shrinkage",
    "caruana",
    "conformal_cqr",
    "conformal_mondrian",
]


@dataclass(frozen=True, eq=False)
class ConformalCQRResult:
    """Result of :func:`conformal_cqr`.

    ``lower`` and ``upper`` are the calibrated interval bounds for the
    test rows. ``correction`` is the conformal correction added to the
    upper quantile and subtracted from the lower quantile (it can be
    negative when the raw interval is conservative).
    ``raw_cal_coverage`` is the fraction of calibration outcomes inside
    the raw, uncalibrated interval.
    """

    lower: np.ndarray
    upper: np.ndarray
    correction: float
    raw_cal_coverage: float


@dataclass(frozen=True, eq=False)
class ConformalMondrianResult:
    """Result of :func:`conformal_mondrian`.

    ``lower`` and ``upper`` are the calibrated interval bounds for the
    test rows. ``corrections`` holds one conformal correction per
    group, in group order. ``edges`` holds the ``n_groups + 1`` group
    boundaries; the first is ``-inf`` and the last is ``inf``, so test
    rows outside the calibration range fall into the first or last
    group.
    """

    lower: np.ndarray
    upper: np.ndarray
    corrections: np.ndarray
    edges: np.ndarray


@dataclass(frozen=True, eq=False)
class CaruanaResult:
    """Result of :func:`caruana`.

    ``weights`` maps candidate name to ensemble weight (sums to 1),
    ``counts`` maps candidate name to its number of greedy picks, and
    ``picks`` lists candidate names in pick order. ``oof_rmse`` is the
    OOF RMSE of the ensemble and ``single_rmse`` maps candidate name to
    its individual OOF RMSE. ``names`` is the candidate order as given.
    """

    weights: dict
    counts: dict
    picks: list
    oof_rmse: float
    single_rmse: dict
    names: tuple


@dataclass(frozen=True, eq=False)
class BoostGateResult:
    """Result of :func:`boost_gate`.

    ``boost`` is True when boosting is allowed, ``resid_corr`` is the
    Pearson correlation between the residual predictions and the true
    residuals (``nan`` when undefined, e.g. zero variance), and
    ``reason`` explains the decision.
    """

    boost: bool
    resid_corr: float
    reason: str


@dataclass(frozen=True, eq=False)
class BoostShrinkageResult:
    """Result of :func:`boost_shrinkage`.

    ``lr`` is the chosen shrinkage (0 when no shrinkage beats the
    base), ``oof_rmse`` is the OOF RMSE at that shrinkage,
    ``base_rmse`` is the OOF RMSE of the unboosted base, and
    ``scores`` holds the OOF RMSE at each value of ``grid``.
    """

    lr: float
    oof_rmse: float
    base_rmse: float
    scores: np.ndarray
    grid: np.ndarray


# -- input validation ---------------------------------------------------


def _as_float_array(values, name):
    try:
        return np.asarray(values, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be numeric. Original error: {exc}") from exc


def _as_vector(values, name, n_expected=None):
    arr = _as_float_array(values, name)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1d, got shape {arr.shape}.")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} is empty.")
    if n_expected is not None and arr.shape[0] != n_expected:
        raise ValueError(
            f"{name} has length {arr.shape[0]}, expected {n_expected}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or inf; values must be finite.")
    return arr


def _as_matrix(values, name):
    arr = _as_float_array(values, name)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2d, got shape {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} is empty, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or inf; values must be finite.")
    return arr


def _check_alpha(alpha):
    if isinstance(alpha, bool) or not np.isscalar(alpha):
        raise ValueError(f"alpha must be a scalar in (0, 1), got {alpha!r}.")
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    return alpha


def _check_column(index, name, n_columns):
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise ValueError(f"{name} must be an integer column index, got {index!r}.")
    index = int(index)
    if not 0 <= index < n_columns:
        raise ValueError(
            f"{name}={index} is out of range for {n_columns} columns "
            f"(valid: 0..{n_columns - 1})."
        )
    return index


def _check_quantile_inputs(q_cal, y_cal, q_test, alpha, lower, upper):
    q_cal = _as_matrix(q_cal, "q_cal")
    q_test = _as_matrix(q_test, "q_test")
    if q_cal.shape[1] != q_test.shape[1]:
        raise ValueError(
            f"q_cal has {q_cal.shape[1]} columns but q_test has "
            f"{q_test.shape[1]}; they must match."
        )
    y_cal = _as_vector(y_cal, "y_cal", q_cal.shape[0])
    alpha = _check_alpha(alpha)
    lower = _check_column(lower, "lower", q_cal.shape[1])
    upper = _check_column(upper, "upper", q_cal.shape[1])
    if lower >= upper:
        raise ValueError(
            f"lower ({lower}) must be below upper ({upper})."
        )
    return q_cal, y_cal, q_test, alpha, lower, upper


def _conformal_quantile(scores, alpha):
    """Finite-sample conformal quantile, matching R exactly.

    R computes ``level = min(1, ceiling((n + 1) * (1 - alpha)) / n)``
    and takes the type-1 (inverse empirical CDF) quantile at that
    level, which is the ``ceil(n * level)``-th order statistic. That
    index is ``ceil((n + 1) * (1 - alpha))`` clipped to ``n``, so the
    correction is read directly off the sorted scores. This avoids any
    floating point ambiguity in ``ceil(n * level)`` at exact integer
    boundaries.
    """
    n = scores.shape[0]
    k = math.ceil((n + 1) * (1.0 - alpha))
    k = min(max(k, 1), n)
    return float(np.sort(scores)[k - 1])


def _rmse(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2)))


# -- conformal ----------------------------------------------------------


def conformal_cqr(q_cal, y_cal, q_test, alpha=0.2, lower=9, upper=89):
    """Conformalized quantile regression (CQR) calibration.

    Computes conformity scores ``max(q_low - y, y - q_high)`` on the
    calibration set, takes their finite-sample conformal quantile at
    miscoverage ``alpha`` as the correction, and widens (or narrows)
    the test interval by that correction on both sides.

    Parameters
    ----------
    q_cal : array-like, shape (n_cal, n_quantiles)
        Calibration quantile matrix. Only the ``lower`` and ``upper``
        columns are used. Calibration rows must be honest: predicted
        by a model that never saw them (out-of-fold or held out), with
        blocked folds for temporal data.
    y_cal : array-like, shape (n_cal,)
        Calibration outcomes.
    q_test : array-like, shape (n_test, n_quantiles)
        Test quantile matrix, same columns as ``q_cal``.
    alpha : float, default=0.2
        Miscoverage level; 0.2 gives an 80% interval.
    lower, upper : int, default=9, 89
        Zero-based column indices of the lower and upper quantiles.
        The defaults assume 99 quantiles at levels 0.01..0.99 and
        alpha 0.2, i.e. the p10 and p90 columns (columns 10 and 90 in
        the 1-based indexing used by the R implementation).

    Returns
    -------
    ConformalCQRResult
        Calibrated ``lower``/``upper`` bounds for the test rows, the
        ``correction``, and ``raw_cal_coverage``, the calibration
        coverage of the raw interval.

    Notes
    -----
    The correction fixes aggregate coverage at the nominal level under
    exchangeability. It does not fix coverage in the tails or in any
    particular regime; see :func:`conformal_mondrian` for
    regime-conditional coverage. Stratified calibration folds on
    temporal data leak regime neighbors and overstate coverage; use
    blocked folds.
    """
    q_cal, y_cal, q_test, alpha, lower, upper = _check_quantile_inputs(
        q_cal, y_cal, q_test, alpha, lower, upper
    )
    lo_cal = q_cal[:, lower]
    hi_cal = q_cal[:, upper]
    scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
    correction = _conformal_quantile(scores, alpha)
    return ConformalCQRResult(
        lower=q_test[:, lower] - correction,
        upper=q_test[:, upper] + correction,
        correction=correction,
        raw_cal_coverage=float(np.mean((y_cal >= lo_cal) & (y_cal <= hi_cal))),
    )


def conformal_mondrian(q_cal, y_cal, q_test, group_cal, group_test,
                       alpha=0.2, lower=9, upper=89, n_groups=5):
    """Mondrian CQR: separate conformal correction per group.

    Groups are defined by calibration-set quantiles of a grouping
    variable, typically the predicted median, so spike regimes get
    their own correction. This is the fix for coverage collapsing in
    the top price quintile while aggregate coverage looks fine.

    Argument order matches the R implementation
    (``kogumo_conformal_mondrian``), with zero-based ``lower``/``upper``
    column indices.

    Parameters
    ----------
    q_cal, y_cal, q_test, alpha, lower, upper
        As in :func:`conformal_cqr`. Calibration rows must be honest
        (out-of-fold or held out, blocked folds for temporal data).
    group_cal : array-like, shape (n_cal,)
        Grouping variable for calibration rows.
    group_test : array-like, shape (n_test,)
        Grouping variable for test rows. Values outside the
        calibration range fall into the first or last group, because
        the outer edges are ``-inf`` and ``inf``.
    n_groups : int, default=5
        Number of groups, split at calibration quantiles of
        ``group_cal`` (type-7 quantiles, the R and numpy default).
        Bins are right-closed: a value exactly on an interior edge
        belongs to the lower group, matching R ``cut``.

    Returns
    -------
    ConformalMondrianResult
        Calibrated ``lower``/``upper`` bounds for the test rows,
        per-group ``corrections``, and the group ``edges``.

    Notes
    -----
    Per-group calibration sets are smaller, so per-group corrections
    are noisier; that is the price of regime-conditional coverage. If
    a calibration group is empty (possible when ``n_groups`` is large
    relative to ``n_cal``), that group falls back to the overall CQR
    correction instead of leaving its test rows uncalibrated.
    """
    q_cal, y_cal, q_test, alpha, lower, upper = _check_quantile_inputs(
        q_cal, y_cal, q_test, alpha, lower, upper
    )
    group_cal = _as_vector(group_cal, "group_cal", q_cal.shape[0])
    group_test = _as_vector(group_test, "group_test", q_test.shape[0])
    if isinstance(n_groups, bool) or not isinstance(n_groups, (int, np.integer)):
        raise ValueError(f"n_groups must be an integer >= 2, got {n_groups!r}.")
    n_groups = int(n_groups)
    if n_groups < 2:
        raise ValueError(f"n_groups must be >= 2, got {n_groups}.")

    edges = np.quantile(group_cal, np.linspace(0.0, 1.0, n_groups + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    if np.any(np.diff(edges) <= 0):
        raise ValueError(
            "group edges are not unique; group_cal has too many tied "
            "values for n_groups groups. Reduce n_groups."
        )

    def _bin(values):
        # Right-closed bins (edges[i], edges[i+1]], first bin also
        # includes -inf. A value on an interior edge counts only the
        # edges strictly below it, so it lands in the lower group,
        # matching R cut(..., include.lowest = TRUE).
        return np.searchsorted(edges[1:-1], values, side="left")

    bin_cal = _bin(group_cal)
    bin_test = _bin(group_test)
    lo = np.empty(q_test.shape[0], dtype=np.float64)
    hi = np.empty(q_test.shape[0], dtype=np.float64)
    corrections = np.empty(n_groups, dtype=np.float64)
    global_correction = None
    for g in range(n_groups):
        m = bin_cal == g
        mt = bin_test == g
        if np.any(m):
            fit = conformal_cqr(
                q_cal[m], y_cal[m], q_test[mt] if np.any(mt) else q_test[:1],
                alpha=alpha, lower=lower, upper=upper,
            )
            corrections[g] = fit.correction
            if np.any(mt):
                lo[mt] = fit.lower
                hi[mt] = fit.upper
        else:
            if global_correction is None:
                global_correction = conformal_cqr(
                    q_cal, y_cal, q_test[:1],
                    alpha=alpha, lower=lower, upper=upper,
                ).correction
            corrections[g] = global_correction
            if np.any(mt):
                lo[mt] = q_test[mt, lower] - global_correction
                hi[mt] = q_test[mt, upper] + global_correction
    return ConformalMondrianResult(
        lower=lo, upper=hi, corrections=corrections, edges=edges
    )


# -- Caruana ensemble selection -----------------------------------------


def caruana(oof, y, max_picks=30, tol=1e-4):
    """Caruana greedy ensemble selection on out-of-fold predictions.

    Greedy selection with replacement: start from the best single
    candidate, then repeatedly add the candidate whose addition to the
    running average most reduces OOF RMSE. Candidates are typically
    tier by context-length combinations, or any set of candidate
    models. Weights are pick counts over total picks.

    Parameters
    ----------
    oof : array-like or pandas DataFrame, shape (n, n_candidates)
        Out-of-fold predictions, one column per candidate. DataFrame
        column names become candidate names; a plain array gets names
        ``cand_1``, ``cand_2``, ... as in R. Every entry must be
        honest: predicted by a model that never saw that row. Use
        stratified folds for iid tables and blocked folds for temporal
        data; stratified folds leak regime neighbors on time series
        and selection will chase the leak.
    y : array-like, shape (n,)
        Observed outcomes.
    max_picks : int, default=30
        Maximum greedy picks, with replacement.
    tol : float, default=1e-4
        Stop when the OOF RMSE improvement from another pick is not
        strictly greater than ``tol``. The first pick is always made.

    Returns
    -------
    CaruanaResult
        ``weights`` (dict, sums to 1), ``counts`` (dict), ``picks``
        (names in pick order), ensemble ``oof_rmse``, per-candidate
        ``single_rmse`` (dict), and candidate ``names`` in input order.
        Ties go to the earliest candidate, matching R ``which.min``.
    """
    if hasattr(oof, "columns") and hasattr(oof, "to_numpy"):
        names = [str(c) for c in oof.columns]
        if len(set(names)) != len(names):
            raise ValueError(f"oof has duplicate candidate names: {names}.")
        oof = _as_matrix(oof.to_numpy(dtype=np.float64), "oof")
    else:
        oof = _as_matrix(oof, "oof")
        names = [f"cand_{i + 1}" for i in range(oof.shape[1])]
    y = _as_vector(y, "y", oof.shape[0])
    if isinstance(max_picks, bool) or not isinstance(max_picks, (int, np.integer)):
        raise ValueError(f"max_picks must be an integer >= 1, got {max_picks!r}.")
    max_picks = int(max_picks)
    if max_picks < 1:
        raise ValueError(f"max_picks must be >= 1, got {max_picks}.")
    if isinstance(tol, bool) or not np.isscalar(tol) or not math.isfinite(float(tol)):
        raise ValueError(f"tol must be a finite scalar >= 0, got {tol!r}.")
    tol = float(tol)
    if tol < 0:
        raise ValueError(f"tol must be >= 0, got {tol}.")

    single_rmse = np.array([_rmse(oof[:, i], y) for i in range(oof.shape[1])])
    counts = np.zeros(oof.shape[1], dtype=np.int64)
    picks = []
    current = np.zeros(oof.shape[0], dtype=np.float64)
    current_rmse = math.inf
    for step in range(1, max_picks + 1):
        scores = np.array([
            _rmse((current * (step - 1) + oof[:, i]) / step, y)
            for i in range(oof.shape[1])
        ])
        best = int(np.argmin(scores))
        if step > 1 and scores[best] >= current_rmse - tol:
            break
        counts[best] += 1
        picks.append(names[best])
        current = (current * (step - 1) + oof[:, best]) / step
        current_rmse = float(scores[best])
    weights = counts / counts.sum()
    return CaruanaResult(
        weights={name: float(w) for name, w in zip(names, weights)},
        counts={name: int(c) for name, c in zip(names, counts)},
        picks=picks,
        oof_rmse=current_rmse,
        single_rmse={name: float(s) for name, s in zip(names, single_rmse)},
        names=tuple(names),
    )


# -- gated residual boosting --------------------------------------------


def _check_boost_inputs(base_oof, resid_oof, y):
    base_oof = _as_vector(base_oof, "base_oof")
    resid_oof = _as_vector(resid_oof, "resid_oof", base_oof.shape[0])
    y = _as_vector(y, "y", base_oof.shape[0])
    return base_oof, resid_oof, y


def boost_gate(base_oof, resid_oof, y, min_corr=0.0):
    """Residual boosting gate from out-of-fold predictions.

    Measured behavior (Dec 2026): boosting a tiny TFM with itself
    works on iid tables (residual correlation +0.10 to +0.34) and
    fails on temporal regime data (correlation -0.34 measured). The OOF
    residual correlation is the gate: positive means boost, negative
    means refuse. Always run this gate before boosting.

    Parameters
    ----------
    base_oof : array-like, shape (n,)
        Base model out-of-fold predictions. Honest OOF only, with
        blocked folds for temporal data; stratified folds leak regime
        neighbors and inflate the correlation.
    resid_oof : array-like, shape (n,)
        Second-pass predictions of the base residuals, also
        out-of-fold. Never in-context residuals; those leak.
    y : array-like, shape (n,)
        Observed outcomes.
    min_corr : float, default=0.0
        Minimum residual correlation required to boost. Boosting is
        allowed only when the correlation is strictly greater.

    Returns
    -------
    BoostGateResult
        ``boost`` (bool), ``resid_corr`` (Pearson correlation between
        ``resid_oof`` and ``y - base_oof``; ``nan`` when undefined,
        e.g. zero variance, in which case boosting is refused), and
        ``reason``.
    """
    base_oof, resid_oof, y = _check_boost_inputs(base_oof, resid_oof, y)
    if isinstance(min_corr, bool) or not np.isscalar(min_corr) \
            or not math.isfinite(float(min_corr)):
        raise ValueError(f"min_corr must be a finite scalar, got {min_corr!r}.")
    min_corr = float(min_corr)
    resid = y - base_oof
    if np.std(resid_oof) == 0.0 or np.std(resid) == 0.0:
        corr = math.nan
    else:
        corr = float(np.corrcoef(resid_oof, resid)[0, 1])
    if not math.isfinite(corr):
        return BoostGateResult(
            boost=False, resid_corr=corr,
            reason="residual correlation undefined",
        )
    if corr > min_corr:
        return BoostGateResult(
            boost=True, resid_corr=corr,
            reason="residuals carry predictable structure",
        )
    return BoostGateResult(
        boost=False, resid_corr=corr,
        reason="residuals anti-correlate or carry no structure; refusing",
    )


def boost_shrinkage(base_oof, resid_oof, y, grid=None):
    """Choose boosting shrinkage on out-of-fold RMSE.

    Evaluates ``base_oof + lr * resid_oof`` over a grid of shrinkage
    values and picks the ``lr`` with the lowest OOF RMSE. If no
    shrinkage strictly beats the base, ``lr`` is 0. Run
    :func:`boost_gate` first; shrinkage selection on anti-correlated
    residuals just finds the least harmful way to boost.

    Parameters
    ----------
    base_oof, resid_oof, y
        As in :func:`boost_gate`: honest out-of-fold predictions,
        blocked folds for temporal data.
    grid : array-like or None, default=None
        Candidate shrinkage values. None uses 0.05, 0.10, ..., 1.00,
        matching the R default ``seq(0.05, 1, by = 0.05)``. Ties go to
        the smallest grid value, matching R ``which.min``.

    Returns
    -------
    BoostShrinkageResult
        Best ``lr``, ``oof_rmse`` at that shrinkage, ``base_rmse``, and
        the full ``scores`` over ``grid``.
    """
    base_oof, resid_oof, y = _check_boost_inputs(base_oof, resid_oof, y)
    if grid is None:
        grid = np.round(np.arange(1, 21) * 0.05, 10)
    else:
        grid = _as_vector(grid, "grid")
    base_rmse = _rmse(base_oof, y)
    scores = np.array([_rmse(base_oof + lr * resid_oof, y) for lr in grid])
    best = int(np.argmin(scores))
    if scores[best] >= base_rmse:
        return BoostShrinkageResult(
            lr=0.0, oof_rmse=base_rmse, base_rmse=base_rmse,
            scores=scores, grid=grid,
        )
    return BoostShrinkageResult(
        lr=float(grid[best]), oof_rmse=float(scores[best]),
        base_rmse=base_rmse, scores=scores, grid=grid,
    )
