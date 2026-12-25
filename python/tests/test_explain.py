"""Explainability tool tests (no network).

Most tests use a stub quantile regressor with known structure: it
learns linear coefficients from its context by least squares, so
y driven strongly by x0, weakly by x1, and not at all by x2 gives
known importance rankings on both the query and context sides.
Quantiles are the median plus fixed offsets. A final smoke test runs
the real KogumoRegressor when KOGUMO_TEST_CHECKPOINT points at a
local checkpoint file, and skips otherwise.
"""
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.inspection import partial_dependence as sklearn_pdp
from sklearn.inspection import permutation_importance as sklearn_pi
from sklearn.linear_model import Ridge

from kogumo import (KogumoRegressor, ale, calibration_report,
                    context_influence, explain_prediction,
                    nearest_context, partial_dependence,
                    permutation_importance, shap_predict_fn)

LEVELS = np.arange(1, 100) / 100.0
OFFSETS = (LEVELS - 0.5) * 2.0


class StubRegressor(BaseEstimator, RegressorMixin):
    """Linear quantile stub: coefficients learned from context rows."""

    _estimator_type = "regressor"

    def __init__(self, offset_scale=1.0):
        self.offset_scale = offset_scale

    def __sklearn_tags__(self):
        # sklearn >= 1.6 reads estimator type from tags; without this
        # inspection helpers refuse the stub as not a regressor.
        from dataclasses import replace

        from sklearn.utils._tags import RegressorTags

        tags = super().__sklearn_tags__()
        return replace(
            tags,
            estimator_type="regressor",
            regressor_tags=RegressorTags(poor_score=False),
            target_tags=replace(tags.target_tags, required=True),
        )

    def fit(self, X, y):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(
                [str(c) for c in X.columns], dtype=object
            )
            matrix = X.to_numpy(dtype=np.float64)
        else:
            if hasattr(self, "feature_names_in_"):
                del self.feature_names_in_
            matrix = np.asarray(X, dtype=np.float64)
        target = np.asarray(y, dtype=np.float64).ravel()
        design = np.column_stack([np.ones(len(matrix)), matrix])
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        self.intercept_ = float(coef[0])
        self.coef_ = coef[1:]
        self.n_features_in_ = matrix.shape[1]
        self.X_context_ = matrix
        self.y_context_ = target
        return self

    def use(self, X, y):
        return self.fit(X, y)

    def _matrix(self, X):
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=np.float64)
        return np.asarray(X, dtype=np.float64)

    def predict_quantiles(self, X):
        matrix = self._matrix(X)
        median = self.intercept_ + matrix @ self.coef_
        return median[:, None] + (OFFSETS * self.offset_scale)[None, :]

    def predict(self, X):
        return self.predict_quantiles(X)[:, 49]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = 3.0 * X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.3, size=400)
    return X, y


@pytest.fixture(scope="module")
def frame_data(data):
    X, y = data
    return pd.DataFrame(X, columns=["x0", "x1", "x2"]), y


@pytest.fixture(scope="module")
def stub(data):
    X, y = data
    return StubRegressor().fit(X[:300], y[:300])


def test_query_importance_ranks_driver_first(stub, data):
    X, y = data
    result = permutation_importance(
        stub, X[300:], y[300:], scope="query", n_repeats=5, random_state=0
    )
    assert list(result.columns) == [
        "feature", "scope", "rmse_increase", "rmse_increase_std",
        "pinball_increase", "pinball_increase_std",
    ]
    assert result.iloc[0]["feature"] == "x0"
    assert result.iloc[0]["rmse_increase"] > 1.0
    noise = result.set_index("feature").loc["x2"]
    assert abs(noise["rmse_increase"]) < 0.05
    assert np.isfinite(result.select_dtypes("number")).all().all()


def test_context_importance_runs_and_ranks_driver_first(stub, data):
    X, y = data
    result = permutation_importance(
        stub, X[300:], y[300:], scope="context", n_repeats=3,
        random_state=0,
    )
    assert set(result["scope"]) == {"context"}
    assert result.iloc[0]["feature"] == "x0"
    assert result.iloc[0]["rmse_increase"] > 0.5


def test_both_scopes_with_dataframe_names(frame_data):
    frame, y = frame_data
    model = StubRegressor().fit(frame.iloc[:300], y[:300])
    result = permutation_importance(
        model, frame.iloc[300:], y[300:], scope="both", n_repeats=2,
        random_state=0,
    )
    assert list(result["scope"]) == ["query"] * 3 + ["context"] * 3
    assert set(result["feature"]) == {"x0", "x1", "x2"}
    for _, block in result.groupby("scope", sort=False):
        increases = block["rmse_increase"].to_numpy()
        assert np.all(np.diff(increases) <= 0)


def test_context_importance_explicit_context_and_errors(stub, data):
    X, y = data
    result = permutation_importance(
        stub, X[300:], y[300:], scope="context", n_repeats=2,
        random_state=0, X_context=X[:200], y_context=y[:200],
    )
    assert result.iloc[0]["feature"] == "x0"

    bare = StubRegressor().fit(X[:300], y[:300])
    del bare.X_context_, bare.y_context_
    with pytest.raises(ValueError, match="stores no context"):
        permutation_importance(bare, X[300:], y[300:], scope="context")
    with pytest.raises(ValueError, match="both X_context and y_context"):
        permutation_importance(
            stub, X[300:], y[300:], scope="context", X_context=X[:10]
        )
    with pytest.raises(ValueError, match="scope must be"):
        permutation_importance(stub, X[300:], y[300:], scope="sideways")


def test_missing_predict_quantiles_is_a_clear_error(data):
    X, y = data
    ridge = Ridge().fit(X[:300], y[:300])
    with pytest.raises(TypeError, match="predict_quantiles"):
        permutation_importance(ridge, X[300:], y[300:])
    with pytest.raises(TypeError, match="predict_quantiles"):
        shap_predict_fn(ridge)


def test_partial_dependence_monotonic_for_driver(stub, data):
    X, _ = data
    result = partial_dependence(stub, X[300:], "x0", grid_size=10)
    assert list(result.columns) == [
        "grid", "pred_median", "pred_mean", "interval_width",
    ]
    assert np.all(np.diff(result["pred_median"]) > 0)
    # Fixed offsets: q90 - q10 is 0.8 - (-0.8) at every grid value.
    assert np.allclose(result["interval_width"], 1.6)
    by_index = partial_dependence(stub, X[300:], 0, grid=[-1.0, 0.0, 1.0])
    assert list(by_index["grid"]) == [-1.0, 0.0, 1.0]
    assert np.all(np.diff(by_index["pred_median"]) > 0)
    with pytest.raises(ValueError, match="not one of"):
        partial_dependence(stub, X[300:], "nope")


def test_ale_increasing_and_centered(stub, data):
    X, _ = data
    result = ale(stub, X, "x0", n_bins=10)
    assert list(result.columns) == ["bin_center", "effect", "n"]
    assert result["n"].sum() == len(X)
    assert np.all(np.diff(result["effect"]) > 0)
    weighted_mean = np.average(result["effect"], weights=result["n"])
    assert abs(weighted_mean) < 1e-9


def test_ale_duplicate_edges_and_constant_feature(stub, data):
    X, _ = data
    tied = X.copy()
    tied[:, 2] = np.round(tied[:, 2])  # many ties, duplicate edges
    result = ale(stub, tied, "x2", n_bins=10)
    assert np.isfinite(result["effect"]).all()
    assert result["n"].sum() == len(X)

    constant = X.copy()
    constant[:, 2] = 1.5
    result = ale(stub, constant, "x2", n_bins=10)
    assert len(result) == 1
    assert result.iloc[0]["effect"] == 0.0
    assert result.iloc[0]["n"] == len(X)


def test_context_influence_finite_and_sorted(stub, data):
    X, _ = data
    result = context_influence(stub, X[300:], n_blocks=5, random_state=0)
    assert list(result.columns) == [
        "block", "block_size", "mean_abs_shift", "max_abs_shift",
    ]
    assert len(result) == 5
    assert result["block_size"].sum() == 300
    assert np.isfinite(result[["mean_abs_shift", "max_abs_shift"]]).all().all()
    assert np.all(np.diff(result["mean_abs_shift"]) <= 0)
    assert (result["max_abs_shift"] >= result["mean_abs_shift"]).all()
    # Same seed, same blocks, same answer.
    again = context_influence(stub, X[300:], n_blocks=5, random_state=0)
    pd.testing.assert_frame_equal(result, again)
    with pytest.raises(ValueError, match="exceeds"):
        context_influence(stub, X[300:], n_blocks=1000)


def test_nearest_context_shape_and_order(stub, data):
    X, _ = data
    result = nearest_context(stub, X[300:310], k=4)
    assert list(result.columns) == [
        "query_row", "rank", "context_row", "distance", "y_context",
    ]
    assert len(result) == 40
    for _, group in result.groupby("query_row"):
        assert list(group["rank"]) == [1, 2, 3, 4]
        assert np.all(np.diff(group["distance"]) >= 0)
    # A context row queried against itself is its own nearest neighbor.
    own = nearest_context(stub, X[:1], k=1)
    assert own.iloc[0]["context_row"] == 0
    assert own.iloc[0]["distance"] == pytest.approx(0.0)
    # Query cap: 100 query rows give at most 32 blocks of k.
    capped = nearest_context(stub, X[:100], k=2)
    assert capped["query_row"].max() == 31
    assert len(capped) == 64


def test_nearest_context_nan_and_zero_std(stub, data):
    X, _ = data
    query = X[300:305].copy()
    query[0, 0] = np.nan
    result = nearest_context(stub, query, k=3)
    assert np.isfinite(result["distance"]).all()


def test_explain_prediction_ranks_driver_first(stub, data):
    X, _ = data
    row = np.array([2.0, 0.1, 0.0])
    result = explain_prediction(stub, row)
    assert list(result.columns) == [
        "feature", "value", "reference", "contribution",
        "interval_width_change",
    ]
    assert result.iloc[0]["feature"] == "x0"
    assert result.iloc[0]["contribution"] > 3.0
    assert result.iloc[0]["value"] == 2.0
    # Series and one-row DataFrame inputs agree with the array input.
    series = pd.Series(row, index=["x0", "x1", "x2"])
    pd.testing.assert_frame_equal(result, explain_prediction(stub, series))
    frame = pd.DataFrame([row], columns=["x0", "x1", "x2"])
    pd.testing.assert_frame_equal(result, explain_prediction(stub, frame))


def test_explain_prediction_reference_errors(stub, data):
    X, y = data
    bare = StubRegressor().fit(X[:300], y[:300])
    del bare.X_context_
    with pytest.raises(ValueError, match="X_reference"):
        explain_prediction(bare, np.array([1.0, 0.0, 0.0]))
    result = explain_prediction(
        bare, np.array([1.0, 0.0, 0.0]), X_reference=X[:300]
    )
    assert result.iloc[0]["feature"] == "x0"


def test_calibration_report_on_calibrated_quantiles():
    rng = np.random.default_rng(1)
    n = 4000
    median = rng.normal(size=n)
    # True conditional distribution is N(median, 1.5), so exact normal
    # quantiles are calibrated by construction.
    from scipy.stats import norm

    quantiles = median[:, None] + 1.5 * norm.ppf(LEVELS)[None, :]
    y = median + rng.normal(scale=1.5, size=n)

    report = calibration_report(y, quantiles, n_groups=10)
    assert abs(report.coverage - 0.8) < 0.03
    assert abs(report.median_bias) < 0.1
    assert abs(report.pit_mean - 0.5) < 0.03
    assert report.pit_deciles["count"].sum() == n
    assert np.allclose(report.pit_deciles["expected"], n / 10)
    assert list(report.by_group.columns) == [
        "group", "n", "coverage", "median_bias", "mean_width",
    ]
    assert report.by_group["n"].sum() == n
    assert list(report.pinball["level"]) == [0.1, 0.25, 0.5, 0.75, 0.9]
    assert (report.pinball["pinball"] > 0).all()
    text = repr(report)
    assert "coverage" in text and "PIT" in text and "\n" in text


def test_calibration_report_validation():
    with pytest.raises(ValueError, match="shape"):
        calibration_report(np.zeros(5), np.zeros((5, 50)))
    with pytest.raises(ValueError, match="inconsistent lengths"):
        calibration_report(np.zeros(4), np.zeros((5, 99)))
    bad = np.zeros((5, 99))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        calibration_report(np.zeros(5), bad)


def test_shap_predict_fn_shape_and_values(stub, frame_data):
    frame, y = frame_data
    model = StubRegressor().fit(frame.iloc[:300], y[:300])
    fn = shap_predict_fn(model)
    from_frame = fn(frame.iloc[300:320])
    from_array = fn(frame.iloc[300:320].to_numpy())
    assert from_frame.shape == (20,)
    assert np.allclose(from_frame, from_array)
    assert np.allclose(from_frame, model.predict(frame.iloc[300:320]))
    assert fn(frame.iloc[300].to_numpy()).shape == (1,)


def test_sklearn_inspection_works_through_stub(stub, data):
    X, y = data
    result = sklearn_pi(
        stub, X[300:], y[300:], n_repeats=3, random_state=0
    )
    assert np.argmax(result.importances_mean) == 0
    pdp = sklearn_pdp(stub, X[300:], features=[0], grid_resolution=10)
    averages = np.asarray(pdp["average"]).ravel()
    assert np.all(np.diff(averages) > 0)


def test_kogumo_smoke_with_local_checkpoint():
    checkpoint = os.environ.get("KOGUMO_TEST_CHECKPOINT")
    if not checkpoint or not os.path.isfile(checkpoint):
        pytest.skip(
            "set KOGUMO_TEST_CHECKPOINT to a local checkpoint to run "
            "the KogumoRegressor explain smoke test"
        )
    rng = np.random.default_rng(0)
    n = 300
    X = rng.normal(size=(n, 3))
    y = 3.0 * X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.3, size=n)
    frame = pd.DataFrame(X, columns=["driver", "weak", "noise"])
    model = KogumoRegressor(
        tier="zepto", num_estimators=2, random_state=0,
        checkpoint=checkpoint, device="cpu",
    )
    model.use(frame.iloc[:240], y[:240])

    importance = permutation_importance(
        model, frame.iloc[240:], y[240:], scope="both", n_repeats=2,
        random_state=0,
    )
    assert set(importance["scope"]) == {"query", "context"}
    assert np.isfinite(
        importance[["rmse_increase", "pinball_increase"]]
    ).all().all()

    influence = context_influence(
        model, frame.iloc[240:], n_blocks=5, random_state=0
    )
    assert len(influence) == 5
    assert np.isfinite(
        influence[["mean_abs_shift", "max_abs_shift"]]
    ).all().all()

    nearest = nearest_context(model, frame.iloc[240:], k=5)
    assert len(nearest) == 32 * 5
    assert set(nearest["rank"]) == {1, 2, 3, 4, 5}

    # sklearn inspection tools work through the real estimator:
    # regressor tags come from RegressorMixin first in the MRO.
    assert model.__sklearn_tags__().estimator_type == "regressor"
    sk_importance = sklearn_pi(
        model, frame.iloc[240:], y[240:], n_repeats=2, random_state=0
    )
    assert np.isfinite(sk_importance.importances_mean).all()
    sk_pdp = sklearn_pdp(
        model, frame.iloc[240:], features=["driver"], grid_resolution=5
    )
    assert np.isfinite(np.asarray(sk_pdp["average"], dtype=float)).all()
