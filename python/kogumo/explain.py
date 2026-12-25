# SPDX-License-Identifier: Apache-2.0
"""Explainability tools for Kogumo and other quantile regressors.

Context models need their own interpretability. A Kogumo prediction
depends on two inputs, the query row and the labeled context rows the
model was fitted (used) on, so these tools separate the two questions:

- Query-side tools (permutation importance with scope="query",
  partial dependence, ALE, explain_prediction) ask how predictions
  move when query features change, context held fixed.
- Context-side tools (permutation importance with scope="context",
  context_influence, nearest_context) ask how predictions move when
  the labeled examples change, query held fixed.

Every function returns a tidy pandas DataFrame (calibration_report
returns a dataclass holding DataFrames) so results print readably and
plot or filter without reshaping.

Caveats that apply throughout:

- Correlated features split importance between them. Permuting one of
  two correlated features leaves the other carrying much of the same
  signal, so each looks less important than the pair. The same
  correlation makes partial dependence sweep through feature
  combinations that never occur in the data; ALE reduces that problem
  but does not remove it.
- Occlusion (explain_prediction) is not Shapley attribution. Each
  feature is replaced by a reference value one at a time, so
  contributions need not sum to the prediction minus any baseline,
  and interacting features can each look small alone.
- Context influence is not causal. A context block that moves
  predictions is influential for this model on these queries; that
  says nothing about whether those rows cause anything in the world.
- The inference recipe internally flips feature and target signs
  across its estimators and undoes the flips before returning
  quantiles. That sign handling lives inside the model, so every
  quantity here is already in the original feature and target units
  and needs no sign correction.

Generic models: every model-taking function needs predict_quantiles
returning an [n, 99] array at levels 0.01..0.99, and raises a clear
error when it is missing. Context-side tools additionally need stored
context (X_context_ and y_context_, as KogumoRegressor keeps) or
explicit X_context and y_context arguments, plus a model that can be
cloned and refitted: sklearn clone is tried first, with a
copy.deepcopy fallback, then fit (or use when there is no fit).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

LEVELS = np.arange(1, 100) / 100.0
_MEDIAN_COL = 49
_Q10_COL = 9
_Q90_COL = 89
_QUERY_CAP = 32


# -- shared helpers -------------------------------------------------------


def _require_quantiles(model) -> None:
    if not callable(getattr(model, "predict_quantiles", None)):
        raise TypeError(
            f"{type(model).__name__} has no predict_quantiles method. "
            "kogumo explain tools need a quantile regressor returning "
            "an [n, 99] array at levels 0.01..0.99, for example "
            "KogumoRegressor."
        )


def _as_matrix(X, *, context: str = "X"):
    """Return (float64 ndarray [n, d], feature names or None)."""
    if isinstance(X, pd.DataFrame):
        names = [str(c) for c in X.columns]
        try:
            matrix = X.to_numpy(dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"{context} could not be converted to a numeric array. "
                f"Original error: {exc}"
            ) from exc
        return matrix, names
    if isinstance(X, pd.Series):
        raise ValueError(
            f"{context} is a Series; pass a DataFrame or a 2d array "
            "instead."
        )
    try:
        matrix = np.asarray(X, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"{context} could not be converted to a numeric array. "
            f"Original error: {exc}"
        ) from exc
    if matrix.ndim != 2:
        raise ValueError(
            f"{context} must be 2d with shape (n_samples, n_features), "
            f"got shape {matrix.shape}."
        )
    return matrix, None


def _as_target(y, n_samples: int, *, context: str = "y") -> np.ndarray:
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(
                f"{context} must have a single column, got shape "
                f"{y.shape}."
            )
        y = y.iloc[:, 0]
    try:
        values = np.asarray(y, dtype=np.float64).ravel()
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"{context} must be numeric. Original error: {exc}"
        ) from exc
    if values.shape[0] != n_samples:
        raise ValueError(
            f"X and {context} have inconsistent lengths: {n_samples} vs "
            f"{values.shape[0]}."
        )
    return values


def _feature_names(model, names, n_features: int) -> list:
    """Names from the input frame, else fitted names, else x0..x(d-1)."""
    if names is not None and len(names) == n_features:
        return list(names)
    fitted = getattr(model, "feature_names_in_", None)
    if fitted is not None and len(fitted) == n_features:
        return [str(c) for c in fitted]
    return [f"x{i}" for i in range(n_features)]


def _wrap(model, matrix: np.ndarray, names: list):
    """DataFrame when the model was fitted with names, else ndarray.

    KogumoRegressor warns or errors when query names do not match the
    fitted names, so permuted and swept inputs are rebuilt as
    DataFrames carrying the fitted names. Models fitted without names
    get plain ndarrays.
    """
    fitted = getattr(model, "feature_names_in_", None)
    if fitted is not None and len(fitted) == matrix.shape[1]:
        return pd.DataFrame(matrix, columns=[str(c) for c in fitted])
    return np.asarray(matrix, dtype=np.float64)


def _predict_quantiles(model, matrix: np.ndarray, names: list) -> np.ndarray:
    _require_quantiles(model)
    quantiles = np.asarray(
        model.predict_quantiles(_wrap(model, matrix, names)), dtype=np.float64
    )
    if quantiles.ndim != 2 or quantiles.shape != (matrix.shape[0], 99):
        raise ValueError(
            "predict_quantiles must return shape (n_samples, 99) at "
            f"levels 0.01..0.99, got shape {quantiles.shape} for "
            f"{matrix.shape[0]} rows."
        )
    return quantiles


def _median(quantiles: np.ndarray) -> np.ndarray:
    return quantiles[:, _MEDIAN_COL]


def _rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def _mean_pinball(quantiles: np.ndarray, y: np.ndarray) -> float:
    diff = y[:, None] - quantiles
    return float(np.mean(np.maximum(LEVELS[None, :] * diff,
                                     (LEVELS[None, :] - 1.0) * diff)))


def _resolve_context(model, X_context, y_context, n_features: int):
    """Return (context matrix, context y) from args or stored context."""
    if (X_context is None) != (y_context is None):
        raise ValueError(
            "Pass both X_context and y_context, or neither to use the "
            "context stored on the fitted model."
        )
    if X_context is not None:
        matrix, _ = _as_matrix(X_context, context="X_context")
        target = _as_target(y_context, matrix.shape[0], context="y_context")
    else:
        stored_X = getattr(model, "X_context_", None)
        stored_y = getattr(model, "y_context_", None)
        if stored_X is None or stored_y is None:
            raise ValueError(
                f"{type(model).__name__} stores no context "
                "(X_context_ and y_context_), so context-side tools "
                "need explicit X_context and y_context arguments."
            )
        matrix, _ = _as_matrix(stored_X, context="X_context_")
        target = _as_target(stored_y, matrix.shape[0], context="y_context_")
    if matrix.shape[1] != n_features:
        raise ValueError(
            f"Context has {matrix.shape[1]} features, but the query "
            f"data has {n_features}."
        )
    if matrix.shape[0] < 2:
        raise ValueError(
            f"Context needs at least 2 rows, got {matrix.shape[0]}."
        )
    return matrix, target


def _clone_and_fit(model, context_matrix, context_y, names: list):
    """Clone the model and refit the clone on the given context.

    sklearn clone is tried first (an unfitted copy with the same
    parameters); when clone fails, copy.deepcopy is the fallback and
    the copy is refitted. fit is called when present, else use.
    """
    try:
        from sklearn.base import clone

        fresh = clone(model)
    except Exception:
        try:
            fresh = copy.deepcopy(model)
        except Exception as exc:
            raise RuntimeError(
                f"Could not clone {type(model).__name__} with sklearn "
                f"clone or copy.deepcopy, so context refits are "
                f"impossible. Original error: {exc}"
            ) from exc
    fit = getattr(fresh, "fit", None)
    if not callable(fit):
        fit = getattr(fresh, "use", None)
    if not callable(fit):
        raise RuntimeError(
            f"{type(model).__name__} has neither fit nor use, so it "
            "cannot be refitted on a modified context."
        )
    try:
        fit(_wrap(model, context_matrix, names), context_y)
    except Exception as exc:
        raise RuntimeError(
            f"Refitting a clone of {type(model).__name__} on modified "
            f"context failed. Original error: {exc}"
        ) from exc
    return fresh


def _resolve_feature(feature, names: list) -> int:
    if isinstance(feature, (bool, np.bool_)):
        raise ValueError(f"feature must be a name or index, got {feature!r}.")
    if isinstance(feature, (int, np.integer)):
        index = int(feature)
        if index < 0:
            index += len(names)
        if not 0 <= index < len(names):
            raise ValueError(
                f"feature index {feature} is out of range for "
                f"{len(names)} features {names}."
            )
        return index
    if str(feature) in names:
        return names.index(str(feature))
    raise ValueError(
        f"feature {feature!r} is not one of the feature names {names}."
    )


def _check_positive_int(value, name: str, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an int, got {value!r}.")
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}.")
    return int(value)


# -- permutation importance -----------------------------------------------


def permutation_importance(model, X, y, scope="query", n_repeats=5,
                           random_state=None, X_context=None,
                           y_context=None) -> pd.DataFrame:
    """Permutation importance on the query side, context side, or both.

    The two scopes answer different questions:

    - scope="query": permute one query column at a time, context
      fixed. How much does the model rely on this feature of the rows
      being predicted?
    - scope="context": permute one column of the labeled context,
      refit a clone on the permuted context (same context y), and
      predict the original query rows. How much does the model rely
      on this feature of its labeled examples to learn the task? A
      feature can matter on one side and not the other.
    - scope="both": run both and stack the results.

    Importance is the increase in median RMSE and in mean pinball loss
    over all 99 quantile levels, averaged over n_repeats permutations,
    against the unpermuted baseline. The context baseline is a clone
    refitted on the unpermuted context, so refit randomness is held
    as fixed as the model allows; set the model random_state for
    repeatable context scores. Correlated features split importance:
    permuting one leaves its correlate carrying the signal, so both
    can look unimportant while the pair matters.

    Context comes from X_context and y_context when given, else from
    the stored X_context_ and y_context_ on the fitted model.

    Returns a DataFrame with columns feature, scope, rmse_increase,
    rmse_increase_std, pinball_increase, pinball_increase_std, sorted
    by descending rmse_increase within each scope (query block first
    when scope="both"). Standard deviations are across repeats.
    """
    _require_quantiles(model)
    if scope not in ("query", "context", "both"):
        raise ValueError(
            f"scope must be 'query', 'context', or 'both', got {scope!r}."
        )
    n_repeats = _check_positive_int(n_repeats, "n_repeats")
    matrix, input_names = _as_matrix(X)
    target = _as_target(y, matrix.shape[0])
    names = _feature_names(model, input_names, matrix.shape[1])
    rng = np.random.default_rng(random_state)

    def summarize(scope_name, feature, rmse_inc, pinball_inc):
        return {
            "feature": feature,
            "scope": scope_name,
            "rmse_increase": float(np.mean(rmse_inc)),
            "rmse_increase_std": float(
                np.std(rmse_inc, ddof=1) if len(rmse_inc) > 1 else 0.0
            ),
            "pinball_increase": float(np.mean(pinball_inc)),
            "pinball_increase_std": float(
                np.std(pinball_inc, ddof=1) if len(pinball_inc) > 1 else 0.0
            ),
        }

    blocks = []
    if scope in ("query", "both"):
        base_q = _predict_quantiles(model, matrix, names)
        base_rmse = _rmse(_median(base_q), target)
        base_pinball = _mean_pinball(base_q, target)
        rows = []
        for j, feature in enumerate(names):
            rmse_inc, pinball_inc = [], []
            for _ in range(n_repeats):
                permuted = matrix.copy()
                permuted[:, j] = matrix[rng.permutation(matrix.shape[0]), j]
                q = _predict_quantiles(model, permuted, names)
                rmse_inc.append(_rmse(_median(q), target) - base_rmse)
                pinball_inc.append(_mean_pinball(q, target) - base_pinball)
            rows.append(summarize("query", feature, rmse_inc, pinball_inc))
        blocks.append(pd.DataFrame(rows))

    if scope in ("context", "both"):
        context_matrix, context_y = _resolve_context(
            model, X_context, y_context, matrix.shape[1]
        )
        baseline_model = _clone_and_fit(
            model, context_matrix, context_y, names
        )
        base_q = _predict_quantiles(baseline_model, matrix, names)
        base_rmse = _rmse(_median(base_q), target)
        base_pinball = _mean_pinball(base_q, target)
        rows = []
        for j, feature in enumerate(names):
            rmse_inc, pinball_inc = [], []
            for _ in range(n_repeats):
                permuted = context_matrix.copy()
                permuted[:, j] = context_matrix[
                    rng.permutation(context_matrix.shape[0]), j
                ]
                refit = _clone_and_fit(model, permuted, context_y, names)
                q = _predict_quantiles(refit, matrix, names)
                rmse_inc.append(_rmse(_median(q), target) - base_rmse)
                pinball_inc.append(_mean_pinball(q, target) - base_pinball)
            rows.append(summarize("context", feature, rmse_inc, pinball_inc))
        blocks.append(pd.DataFrame(rows))

    result = pd.concat(
        [
            block.sort_values("rmse_increase", ascending=False)
            for block in blocks
        ],
        ignore_index=True,
    )
    return result


# -- partial dependence and ALE -------------------------------------------


def partial_dependence(model, X, feature, grid_size=20,
                       grid=None) -> pd.DataFrame:
    """Partial dependence of predictions on one query feature.

    The feature (name or index) is swept over a grid, every row of X
    is set to each grid value in turn, and predictions are averaged.
    The default grid is grid_size quantiles of the feature in X; pass
    grid to use explicit values instead.

    Returns a DataFrame with columns grid, pred_median (mean of the
    median quantile), pred_mean (mean over all 99 quantiles, then
    rows), and interval_width (mean q90 minus q10).

    With correlated features the sweep visits combinations that never
    occur in the data, and the curve can credit or blame this feature
    for its correlates. ALE (see ale) is the usual cross-check.
    """
    _require_quantiles(model)
    matrix, input_names = _as_matrix(X)
    names = _feature_names(model, input_names, matrix.shape[1])
    j = _resolve_feature(feature, names)
    if grid is None:
        grid_size = _check_positive_int(grid_size, "grid_size", minimum=2)
        column = matrix[:, j]
        column = column[np.isfinite(column)]
        if column.size == 0:
            raise ValueError(
                f"Feature {names[j]!r} has no finite values to build "
                "a grid from; pass grid explicitly."
            )
        grid_values = np.unique(
            np.quantile(column, np.linspace(0.0, 1.0, grid_size))
        )
    else:
        grid_values = np.unique(np.asarray(grid, dtype=np.float64).ravel())
        if grid_values.size == 0 or not np.all(np.isfinite(grid_values)):
            raise ValueError("grid must contain at least one finite value.")

    rows = []
    for value in grid_values:
        swept = matrix.copy()
        swept[:, j] = value
        q = _predict_quantiles(model, swept, names)
        rows.append(
            {
                "grid": float(value),
                "pred_median": float(np.mean(_median(q))),
                "pred_mean": float(np.mean(q)),
                "interval_width": float(
                    np.mean(q[:, _Q90_COL] - q[:, _Q10_COL])
                ),
            }
        )
    return pd.DataFrame(rows)


def ale(model, X, feature, n_bins=10) -> pd.DataFrame:
    """Accumulated local effects of one query feature on the median.

    The feature (name or index) is split into n_bins quantile bins
    (duplicate edges from tied values are dropped, so fewer bins can
    result). Inside each bin, rows are predicted with the feature set
    to the bin upper edge and to the bin lower edge; the mean
    difference of median predictions is that bin local effect. Local
    effects are accumulated across bins and centered so the
    count-weighted mean effect is zero.

    Returns a DataFrame with columns bin_center, effect, n (rows per
    bin; rows with a missing feature value are excluded). A constant
    feature returns a single bin with effect zero.

    ALE only moves rows to nearby feature values, so it extrapolates
    far less than partial dependence under correlation, but correlated
    features still share credit between their ALE curves.
    """
    _require_quantiles(model)
    n_bins = _check_positive_int(n_bins, "n_bins")
    matrix, input_names = _as_matrix(X)
    names = _feature_names(model, input_names, matrix.shape[1])
    j = _resolve_feature(feature, names)
    column = matrix[:, j]
    finite = np.isfinite(column)
    if not finite.any():
        raise ValueError(
            f"Feature {names[j]!r} has no finite values; ALE needs "
            "observed values to bin."
        )
    edges = np.unique(
        np.quantile(column[finite], np.linspace(0.0, 1.0, n_bins + 1))
    )
    if edges.size < 2:
        return pd.DataFrame(
            {
                "bin_center": [float(edges[0])],
                "effect": [0.0],
                "n": [int(finite.sum())],
            }
        )

    # Bin index per finite row: interior edges split, outer rows land
    # in the first and last bins.
    bin_index = np.searchsorted(edges[1:-1], column, side="right")
    local_effects = []
    counts = []
    for b in range(edges.size - 1):
        rows_in_bin = finite & (bin_index == b)
        counts.append(int(rows_in_bin.sum()))
        if counts[-1] == 0:
            local_effects.append(0.0)
            continue
        lower = matrix[rows_in_bin].copy()
        upper = matrix[rows_in_bin].copy()
        lower[:, j] = edges[b]
        upper[:, j] = edges[b + 1]
        diff = _median(_predict_quantiles(model, upper, names)) - _median(
            _predict_quantiles(model, lower, names)
        )
        local_effects.append(float(np.mean(diff)))

    effects = np.cumsum(local_effects)
    counts_array = np.asarray(counts, dtype=np.float64)
    if counts_array.sum() > 0:
        effects = effects - float(
            np.sum(effects * counts_array) / counts_array.sum()
        )
    centers = 0.5 * (edges[:-1] + edges[1:])
    return pd.DataFrame(
        {"bin_center": centers, "effect": effects, "n": counts}
    )


# -- context-side tools -----------------------------------------------------


def context_influence(model, X_query, n_blocks=10, random_state=None,
                      X_context=None, y_context=None) -> pd.DataFrame:
    """Leave-one-block-out influence of context rows on predictions.

    Context rows are shuffled with the given seed and split into
    n_blocks blocks. For each block, a clone is refitted on the
    remaining context and median predictions on the query rows are
    compared with a clone refitted on the full context. The query set
    is capped at the first 32 rows of X_query, which keeps refits
    cheap and is usually plenty to rank blocks; pass a representative
    slice first if the head of X_query is not representative.

    Returns a DataFrame with columns block, block_size,
    mean_abs_shift, max_abs_shift (absolute median shifts across the
    capped query rows), sorted by descending mean_abs_shift. Block
    ids follow the seeded shuffle, so the same seed reproduces the
    same blocks.

    Influence is not causation: a high-shift block is one this model
    leans on for these queries, which can reflect duplicated rows, a
    rare regime, or plain noise. It does not show those rows cause
    the outcome. Context comes from X_context and y_context when
    given, else the stored context on the fitted model.
    """
    _require_quantiles(model)
    n_blocks = _check_positive_int(n_blocks, "n_blocks", minimum=2)
    matrix, input_names = _as_matrix(X_query, context="X_query")
    names = _feature_names(model, input_names, matrix.shape[1])
    query = matrix[:_QUERY_CAP]
    context_matrix, context_y = _resolve_context(
        model, X_context, y_context, matrix.shape[1]
    )
    n_context = context_matrix.shape[0]
    if n_blocks > n_context:
        raise ValueError(
            f"n_blocks={n_blocks} exceeds the {n_context} context rows."
        )
    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(n_context)
    blocks = np.array_split(shuffled, n_blocks)
    smallest_keep = n_context - max(len(block) for block in blocks)
    if smallest_keep < 2:
        raise ValueError(
            "Leaving one block out would keep fewer than 2 context "
            "rows; use fewer blocks or more context."
        )

    baseline_model = _clone_and_fit(model, context_matrix, context_y, names)
    baseline = _median(_predict_quantiles(baseline_model, query, names))

    rows = []
    for block_id, block in enumerate(blocks):
        keep = np.ones(n_context, dtype=bool)
        keep[block] = False
        refit = _clone_and_fit(
            model, context_matrix[keep], context_y[keep], names
        )
        shift = np.abs(
            _median(_predict_quantiles(refit, query, names)) - baseline
        )
        rows.append(
            {
                "block": int(block_id),
                "block_size": int(len(block)),
                "mean_abs_shift": float(np.mean(shift)),
                "max_abs_shift": float(np.max(shift)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "mean_abs_shift", ascending=False, ignore_index=True
    )


def nearest_context(model, X_query, k=5, X_context=None,
                    y_context=None) -> pd.DataFrame:
    """Nearest labeled context rows for each query row.

    Distances are Euclidean in standardized feature space: each
    feature is centered and scaled by the context mean and standard
    deviation (a zero standard deviation is treated as 1), and
    missing values are imputed with the context median before
    distances are computed, for context and query rows alike. The
    query set is capped at the first 32 rows of X_query. k is capped
    at the number of context rows.

    Returns a DataFrame with columns query_row (0-based position in
    X_query), rank (1 is nearest), context_row (0-based position in
    the context), distance, y_context, ordered by query_row then
    rank.

    Nearest context rows show which labeled examples a prediction is
    interpolating between. Proximity in standardized space is a
    diagnostic, not evidence those rows caused the prediction, and it
    treats every feature as equally relevant.
    """
    k = _check_positive_int(k, "k")
    matrix, input_names = _as_matrix(X_query, context="X_query")
    names = _feature_names(model, input_names, matrix.shape[1])
    query = matrix[:_QUERY_CAP]
    context_matrix, context_y = _resolve_context(
        model, X_context, y_context, matrix.shape[1]
    )

    with np.errstate(all="ignore"):
        medians = np.nanmedian(context_matrix, axis=0)
        means = np.nanmean(context_matrix, axis=0)
        stds = np.nanstd(context_matrix, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    means = np.where(np.isfinite(means), means, medians)
    stds = np.where(np.isfinite(stds) & (stds > 0), stds, 1.0)

    def standardize(values):
        filled = np.where(np.isfinite(values), values, medians[None, :])
        return (filled - means[None, :]) / stds[None, :]

    context_std = standardize(context_matrix)
    query_std = standardize(query)
    k_eff = min(k, context_matrix.shape[0])

    rows = []
    for i in range(query.shape[0]):
        distances = np.sqrt(
            np.sum((context_std - query_std[i][None, :]) ** 2, axis=1)
        )
        nearest = np.argsort(distances, kind="stable")[:k_eff]
        for rank, context_row in enumerate(nearest, start=1):
            rows.append(
                {
                    "query_row": int(i),
                    "rank": int(rank),
                    "context_row": int(context_row),
                    "distance": float(distances[context_row]),
                    "y_context": float(context_y[context_row]),
                }
            )
    return pd.DataFrame(rows)


# -- single prediction ------------------------------------------------------


def explain_prediction(model, x_row, X_reference=None) -> pd.DataFrame:
    """Occlusion explanation of one prediction.

    x_row is a one-row DataFrame, a Series, or a 1d array. Each
    feature is replaced in turn by its reference median, taken from
    X_reference when given and otherwise from the context stored on
    the fitted model; with neither available this raises an error.

    Returns a DataFrame with columns feature, value, reference,
    contribution, interval_width_change, sorted by descending
    absolute contribution. Contribution is the baseline median minus
    the occluded median, so a positive contribution means the feature
    value pulls the median up relative to its reference.
    interval_width_change is the occluded q90 minus q10 width minus
    the baseline width, so a positive value means occluding the
    feature widens the interval.

    Occlusion is not Shapley attribution. Features are replaced one
    at a time against a single reference, so contributions need not
    sum to the prediction minus any baseline, correlated features
    share credit arbitrarily, and interactions can hide. Read it as
    "what changes if this one value were typical", nothing stronger.
    """
    _require_quantiles(model)
    if isinstance(x_row, pd.DataFrame):
        if x_row.shape[0] != 1:
            raise ValueError(
                f"x_row DataFrame must have exactly one row, got "
                f"{x_row.shape[0]}."
            )
        row_names = [str(c) for c in x_row.columns]
        row = x_row.to_numpy(dtype=np.float64)[0]
    elif isinstance(x_row, pd.Series):
        row_names = [str(c) for c in x_row.index]
        row = x_row.to_numpy(dtype=np.float64)
    else:
        row = np.asarray(x_row, dtype=np.float64)
        if row.ndim == 2 and row.shape[0] == 1:
            row = row[0]
        if row.ndim != 1:
            raise ValueError(
                "x_row must be a one-row DataFrame, a Series, or a 1d "
                f"array, got shape {row.shape}."
            )
        row_names = None
    names = _feature_names(model, row_names, row.shape[0])

    if X_reference is not None:
        reference_matrix, _ = _as_matrix(X_reference, context="X_reference")
    else:
        stored = getattr(model, "X_context_", None)
        if stored is None:
            raise ValueError(
                f"{type(model).__name__} stores no context to take "
                "reference medians from; pass X_reference explicitly."
            )
        reference_matrix, _ = _as_matrix(stored, context="X_context_")
    if reference_matrix.shape[1] != row.shape[0]:
        raise ValueError(
            f"Reference data has {reference_matrix.shape[1]} features, "
            f"but x_row has {row.shape[0]}."
        )
    with np.errstate(all="ignore"):
        reference = np.nanmedian(reference_matrix, axis=0)
    reference = np.where(np.isfinite(reference), reference, 0.0)

    baseline_q = _predict_quantiles(model, row[None, :], names)[0]
    baseline_median = float(baseline_q[_MEDIAN_COL])
    baseline_width = float(baseline_q[_Q90_COL] - baseline_q[_Q10_COL])

    occluded = np.tile(row, (row.shape[0], 1))
    np.fill_diagonal(occluded, reference)
    occluded_q = _predict_quantiles(model, occluded, names)

    result = pd.DataFrame(
        {
            "feature": names,
            "value": row,
            "reference": reference,
            "contribution": baseline_median - occluded_q[:, _MEDIAN_COL],
            "interval_width_change": (
                occluded_q[:, _Q90_COL] - occluded_q[:, _Q10_COL]
            )
            - baseline_width,
        }
    )
    order = np.argsort(-np.abs(result["contribution"].to_numpy()),
                       kind="stable")
    return result.iloc[order].reset_index(drop=True)


# -- calibration ------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CalibrationReport:
    """Calibration summary for a [n, 99] quantile matrix.

    Fields: coverage (share of y inside the P10 to P90 interval,
    nominal 0.80), median_bias (median of y minus the predicted
    median), by_group (DataFrame with group, n, coverage,
    median_bias, mean_width, groups ordered by predicted median),
    pit_mean and pit_deciles (DataFrame with decile, count, expected;
    decile d counts PIT values in [d/10, (d+1)/10), with 1.0 in the
    last decile), and pinball (DataFrame with level, pinball at
    levels 0.1, 0.25, 0.5, 0.75, 0.9).
    """

    coverage: float
    median_bias: float
    by_group: pd.DataFrame
    pit_mean: float
    pit_deciles: pd.DataFrame
    pinball: pd.DataFrame

    def __repr__(self) -> str:
        n = int(self.pit_deciles["count"].sum())
        mean_width = float(
            np.average(
                self.by_group["mean_width"], weights=self.by_group["n"]
            )
        )
        median_pinball = float(
            self.pinball.loc[self.pinball["level"] == 0.5, "pinball"].iloc[0]
        )
        lines = [
            f"CalibrationReport (n={n})",
            f"  P10-P90 coverage: {self.coverage:.3f} (nominal 0.800)",
            f"  median bias (y - median): {self.median_bias:+.4g}",
            f"  mean P10-P90 width: {mean_width:.4g}",
            f"  PIT mean: {self.pit_mean:.3f} (uniform would be 0.500)",
            f"  pinball at median: {median_pinball:.4g}",
            "  by predicted-median group:",
        ]
        def table(frame, fmt):
            text = frame.to_string(
                index=False, float_format=lambda v: format(v, fmt)
            )
            return ["    " + line for line in text.splitlines()]

        lines.extend(table(self.by_group, ".3f"))
        lines.append("  PIT deciles (count vs expected):")
        lines.extend(table(self.pit_deciles, ".1f"))
        lines.append("  pinball by level:")
        lines.extend(table(self.pinball, ".4f"))
        return "\n".join(lines)


def calibration_report(y, quantiles, n_groups=10) -> CalibrationReport:
    """Calibration diagnostics for predicted quantiles against y.

    quantiles is an [n, 99] array at levels 0.01..0.99, as returned
    by predict_quantiles. Groups split rows into n_groups near-equal
    groups ordered by predicted median (group 0 is the lowest
    medians), so coverage and width can be checked across the
    prediction range rather than only on average. n_groups is capped
    at n.

    PIT (probability integral transform) values interpolate the
    quantile levels at each y, extrapolating linearly past the outer
    quantiles and clipping to [0, 1]. Calibrated quantiles give PIT
    values close to uniform on [0, 1]: pit_mean near 0.5 and decile
    counts near the expected n/10. A U shape in the deciles means
    intervals are too narrow, a hump means too wide, and a slope
    means systematic bias.

    Returns a CalibrationReport dataclass; print it for a readable
    multi-line summary, or read its fields and DataFrames directly.
    """
    n_groups = _check_positive_int(n_groups, "n_groups")
    quantiles = np.asarray(quantiles, dtype=np.float64)
    if quantiles.ndim != 2 or quantiles.shape[1] != 99:
        raise ValueError(
            "quantiles must have shape (n_samples, 99) at levels "
            f"0.01..0.99, got shape {quantiles.shape}."
        )
    target = _as_target(y, quantiles.shape[0])
    if quantiles.shape[0] == 0:
        raise ValueError("calibration_report needs at least one row.")
    if not np.all(np.isfinite(quantiles)) or not np.all(np.isfinite(target)):
        raise ValueError("y and quantiles must be finite.")

    lower = quantiles[:, _Q10_COL]
    upper = quantiles[:, _Q90_COL]
    median = quantiles[:, _MEDIAN_COL]
    inside = (target >= lower) & (target <= upper)
    coverage = float(np.mean(inside))
    median_bias = float(np.median(target - median))

    order = np.argsort(median, kind="stable")
    group_rows = []
    for group_id, members in enumerate(
        np.array_split(order, min(n_groups, len(target)))
    ):
        group_rows.append(
            {
                "group": int(group_id),
                "n": int(len(members)),
                "coverage": float(np.mean(inside[members])),
                "median_bias": float(
                    np.median(target[members] - median[members])
                ),
                "mean_width": float(
                    np.mean(upper[members] - lower[members])
                ),
            }
        )
    by_group = pd.DataFrame(group_rows)

    # PIT per row by interpolating levels at y over sorted quantiles,
    # with linear extrapolation past both ends, clipped to [0, 1].
    sorted_q = np.sort(quantiles, axis=1)
    pit = np.empty(len(target), dtype=np.float64)
    for i in range(len(target)):
        row_q = sorted_q[i]
        value = target[i]
        if value <= row_q[0]:
            slope = row_q[1] - row_q[0]
            pit[i] = LEVELS[0] + (
                (value - row_q[0]) * 0.01 / slope if slope > 0 else 0.0
            )
        elif value >= row_q[-1]:
            slope = row_q[-1] - row_q[-2]
            pit[i] = LEVELS[-1] + (
                (value - row_q[-1]) * 0.01 / slope if slope > 0 else 0.0
            )
        else:
            pit[i] = np.interp(value, row_q, LEVELS)
    pit = np.clip(pit, 0.0, 1.0)
    decile_index = np.minimum((pit * 10).astype(int), 9)
    counts = np.bincount(decile_index, minlength=10)
    pit_deciles = pd.DataFrame(
        {
            "decile": np.arange(10),
            "count": counts.astype(int),
            "expected": np.full(10, len(target) / 10.0),
        }
    )

    pinball_rows = []
    for level, col in [(0.1, 9), (0.25, 24), (0.5, 49), (0.75, 74),
                       (0.9, 89)]:
        diff = target - quantiles[:, col]
        pinball_rows.append(
            {
                "level": level,
                "pinball": float(
                    np.mean(np.maximum(level * diff, (level - 1.0) * diff))
                ),
            }
        )

    return CalibrationReport(
        coverage=coverage,
        median_bias=median_bias,
        by_group=by_group,
        pit_mean=float(np.mean(pit)),
        pit_deciles=pit_deciles,
        pinball=pd.DataFrame(pinball_rows),
    )


# -- SHAP adapter -----------------------------------------------------------


def shap_predict_fn(model):
    """Median prediction function for SHAP explainers, no shap import.

    Returns a callable f(X) giving median predictions as a 1d ndarray.
    X may be a DataFrame or an ndarray (a 1d array is treated as one
    row); when the model was fitted with feature names, inputs are
    rebuilt as DataFrames carrying those names, which SHAP background
    arrays otherwise lose.

    Usage with shap installed separately:

        import shap
        from kogumo import shap_predict_fn

        explainer = shap.KernelExplainer(
            shap_predict_fn(model), shap.sample(X_context, 100)
        )
        shap_values = explainer.shap_values(X_query)

    KernelExplainer perturbs query features against the background
    data, so it explains the query side with context fixed, and
    correlated features share credit according to that background.
    It says nothing about context influence; see context_influence.
    """
    _require_quantiles(model)

    def predict_median(X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            matrix, input_names = _as_matrix(X)
        else:
            array = np.asarray(X, dtype=np.float64)
            if array.ndim == 1:
                array = array.reshape(1, -1)
            matrix, input_names = _as_matrix(array)
        fitted = getattr(model, "feature_names_in_", None)
        n_features = (
            len(fitted) if fitted is not None else matrix.shape[1]
        )
        names = _feature_names(model, input_names, n_features)
        if matrix.shape[1] != n_features:
            raise ValueError(
                f"X has {matrix.shape[1]} features, but the model was "
                f"fitted with {n_features}."
            )
        return _median(_predict_quantiles(model, matrix, names))

    return predict_median
