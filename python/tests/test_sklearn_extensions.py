# SPDX-License-Identifier: Apache-2.0
"""Tests for the readable sklearn extension wrappers.

Fast deterministic stub regressors only, plus one KogumoRegressor
integration smoke on a random-init checkpoint saved to a tmp file
(the pattern from test_sklearn_api.py). No network, no real weights.
"""
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score

from kogumo import (CaruanaEnsemble, ConformalRegressor, KogumoRegressor,
                    ResidualBoostingRegressor)
from kogumo.model import build_regressor


# -- stubs ----------------------------------------------------------------
#
# ColumnRegressor predicts a scaled feature column and ignores y in
# fit, which makes residual structure exactly designable: with base
# column 0 and y = X0 + 2 * X1, a residual stub on column 1 with
# scale 2 predicts the residuals exactly, scale -2 anti-predicts them.


class ColumnRegressor(BaseEstimator, RegressorMixin):
    """Predict scale * X[:, column] + offset, with narrow quantiles."""

    def __init__(self, column=0, scale=1.0, offset=0.0, spread=0.1):
        self.column = column
        self.scale = scale
        self.offset = offset
        self.spread = spread

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return self.scale * X[:, self.column] + self.offset

    def predict_quantiles(self, X):
        median = self.predict(X)
        levels = np.arange(1, 100) / 100.0
        return median[:, None] + self.spread * (levels - 0.5) * 2.0


class MeanRegressor(BaseEstimator, RegressorMixin):
    """Predict the training mean plus offset."""

    def __init__(self, offset=0.0):
        self.offset = offset

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_ + self.offset)

    def predict_quantiles(self, X):
        median = self.predict(X)
        levels = np.arange(1, 100) / 100.0
        return median[:, None] + (levels - 0.5) * 2.0


class NoQuantileRegressor(BaseEstimator, RegressorMixin):
    """Point predictions only; no predict_quantiles."""

    def __init__(self, column=0):
        self.column = column

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return X[:, self.column]


@pytest.fixture(scope="module")
def noisy_data():
    # Median stub predicts X0 with a very narrow raw interval
    # (spread 0.1), while y scatters with sd 2 around X0, so the
    # conformal correction must be large and positive.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = X[:, 0] + rng.normal(scale=2.0, size=200)
    return X, y


# -- conformal ------------------------------------------------------------


def test_conformal_interval_wider_than_raw_and_contains_median(noisy_data):
    X, y = noisy_data
    model = ConformalRegressor(
        estimator=ColumnRegressor(spread=0.1), alpha=0.2,
        calibration_size=0.25, random_state=0,
    ).fit(X, y)
    assert model.n_calibration_ == 50
    assert model.n_context_ == 150
    assert model.correction_ > 0.5
    assert model.raw_cal_coverage_ < 0.2

    pred = model.predict(X[:20])
    lower, upper = model.predict_interval(X[:20])
    raw_q = model.estimator_.predict_quantiles(X[:20])
    assert lower.shape == upper.shape == (20,)
    assert np.all(lower <= pred) and np.all(pred <= upper)
    # Calibrated interval strictly wider than raw q10/q90.
    assert np.all((upper - lower) > (raw_q[:, 89] - raw_q[:, 9]))
    assert np.allclose(pred, raw_q[:, 49])

    q = model.predict_quantiles(X[:20])
    assert q.shape == (20, 99)
    assert np.allclose(q[:, 9], lower)
    assert np.allclose(q[:, 89], upper)
    # Only the interval columns move; the rest stay raw.
    untouched = [c for c in range(99) if c not in (9, 89)]
    assert np.allclose(q[:, untouched], raw_q[:, untouched])
    assert np.all(q[:, 9] <= q[:, 49]) and np.all(q[:, 49] <= q[:, 89])


def test_conformal_mondrian_groups():
    rng = np.random.default_rng(1)
    n = 400
    X = rng.normal(size=(n, 2))
    # Noise scale grows with the predicted median (X0), so the top
    # median group needs a much larger correction than the bottom.
    scale = np.where(X[:, 0] < 0, 0.5, 3.0)
    y = X[:, 0] + rng.normal(scale=scale)
    model = ConformalRegressor(
        estimator=ColumnRegressor(spread=0.1), method="mondrian",
        calibration_size=0.5, n_groups=5, random_state=0,
    ).fit(X, y)
    assert model.corrections_.shape == (5,)
    assert model.edges_.shape == (6,)
    assert model.edges_[0] == -np.inf and model.edges_[-1] == np.inf
    assert not hasattr(model, "correction_")
    assert model.corrections_[-1] > model.corrections_[0] + 1.0

    pred = model.predict(X[:30])
    lower, upper = model.predict_interval(X[:30])
    assert np.all(lower <= pred) and np.all(pred <= upper)
    q = model.predict_quantiles(X[:30])
    assert np.allclose(q[:, 9], lower)
    assert np.allclose(q[:, 89], upper)


def test_conformal_int_calibration_size_and_param_not_mutated(noisy_data):
    X, y = noisy_data
    stub = ColumnRegressor()
    model = ConformalRegressor(
        estimator=stub, calibration_size=40, random_state=3,
    ).fit(X, y)
    assert model.n_calibration_ == 40
    assert model.estimator is stub
    assert not hasattr(stub, "n_features_in_")  # a clone was fitted
    assert hasattr(model.estimator_, "n_features_in_")


def test_conformal_errors(noisy_data):
    X, y = noisy_data
    with pytest.raises(ValueError, match="predict_quantiles"):
        ConformalRegressor(estimator=NoQuantileRegressor()).fit(X, y)
    with pytest.raises(ValueError, match="method"):
        ConformalRegressor(estimator=ColumnRegressor(),
                           method="split").fit(X, y)
    with pytest.raises(ValueError, match="alpha"):
        ConformalRegressor(estimator=ColumnRegressor(), alpha=1.5).fit(X, y)
    with pytest.raises(ValueError, match="calibration_size"):
        ConformalRegressor(estimator=ColumnRegressor(),
                           calibration_size=1.5).fit(X, y)
    with pytest.raises(ValueError, match="calibration rows"):
        ConformalRegressor(estimator=ColumnRegressor(),
                           calibration_size=199).fit(X, y)
    with pytest.raises(NotFittedError):
        ConformalRegressor(estimator=ColumnRegressor()).predict(X)
    with pytest.raises(NotFittedError):
        ConformalRegressor(estimator=ColumnRegressor()).predict_interval(X)


def test_conformal_use_is_exact_alias_of_fit(noisy_data):
    X, y = noisy_data
    used = ConformalRegressor(
        estimator=ColumnRegressor(), random_state=0).use(X, y)
    fitted = ConformalRegressor(
        estimator=ColumnRegressor(), random_state=0).fit(X, y)
    assert np.allclose(used.predict(X[:10]), fitted.predict(X[:10]))
    used_lo, used_hi = used.predict_interval(X[:10])
    fit_lo, fit_hi = fitted.predict_interval(X[:10])
    assert np.allclose(used_lo, fit_lo) and np.allclose(used_hi, fit_hi)
    assert used.correction_ == fitted.correction_


def test_conformal_feature_names(noisy_data):
    X, y = noisy_data
    frame = pd.DataFrame(X, columns=["a", "b"])
    model = ConformalRegressor(
        estimator=ColumnRegressor(), random_state=0).fit(frame, y)
    assert list(model.feature_names_in_) == ["a", "b"]
    assert model.predict(frame.iloc[:5]).shape == (5,)
    with pytest.raises(ValueError, match="Feature names"):
        model.predict(frame.iloc[:5].rename(columns={"a": "z"}))
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:5, :1])


# -- Caruana --------------------------------------------------------------


@pytest.fixture(scope="module")
def exact_data():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(120, 2))
    return X, X[:, 0].copy()


def test_caruana_picks_best_stub(exact_data):
    X, y = exact_data
    ensemble = CaruanaEnsemble([
        ("perfect", ColumnRegressor(column=0)),
        ("shifted", ColumnRegressor(column=0, offset=1.0)),
        ("mean", MeanRegressor()),
    ], cv=3).fit(X, y)
    assert ensemble.picks_ == ["perfect"]
    assert ensemble.weights_ == {"perfect": 1.0, "shifted": 0.0,
                                 "mean": 0.0}
    assert sum(ensemble.weights_.values()) == pytest.approx(1.0)
    assert ensemble.counts_["perfect"] == 1
    assert ensemble.oof_rmse_ == pytest.approx(0.0)
    assert ensemble.single_rmse_["shifted"] == pytest.approx(1.0)
    assert ensemble.estimator_names_ == ["perfect", "shifted", "mean"]
    assert len(ensemble.estimators_) == 3
    assert np.allclose(ensemble.predict(X[:10]), y[:10])


def test_caruana_blends_opposite_offsets(exact_data):
    X, y = exact_data
    ensemble = CaruanaEnsemble([
        ("plus", ColumnRegressor(offset=1.0)),
        ("minus", ColumnRegressor(offset=-1.0)),
        ("far", ColumnRegressor(offset=5.0)),
    ], cv=3).fit(X, y)
    assert ensemble.picks_ == ["plus", "minus"]
    assert ensemble.weights_["plus"] == pytest.approx(0.5)
    assert ensemble.weights_["minus"] == pytest.approx(0.5)
    assert np.allclose(ensemble.predict(X[:10]), y[:10])
    q = ensemble.predict_quantiles(X[:10])
    assert q.shape == (10, 99)
    assert np.allclose(q[:, 49], y[:10])


def test_caruana_bare_estimators_get_unique_names(exact_data):
    X, y = exact_data
    ensemble = CaruanaEnsemble([
        ColumnRegressor(offset=1.0),
        ColumnRegressor(offset=-1.0),
    ], cv=3).fit(X, y)
    assert ensemble.estimator_names_ == ["columnregressor",
                                         "columnregressor1"]
    assert sum(ensemble.weights_.values()) == pytest.approx(1.0)


def test_caruana_errors(exact_data):
    X, y = exact_data
    with pytest.raises(ValueError, match="duplicate"):
        CaruanaEnsemble([("a", ColumnRegressor()),
                         ("a", MeanRegressor())]).fit(X, y)
    with pytest.raises(ValueError, match="non-empty"):
        CaruanaEnsemble([]).fit(X, y)
    with pytest.raises(NotFittedError):
        CaruanaEnsemble([ColumnRegressor()]).predict(X)
    # predict_quantiles refuses when any candidate lacks it, even a
    # zero-weight one, and names the offender.
    ensemble = CaruanaEnsemble([
        ("perfect", ColumnRegressor()),
        ("point_only", NoQuantileRegressor()),
    ], cv=3).fit(X, y)
    assert ensemble.weights_["point_only"] == 0.0
    assert np.allclose(ensemble.predict(X[:5]), y[:5])
    with pytest.raises(ValueError, match="point_only"):
        ensemble.predict_quantiles(X[:5])


def test_caruana_use_alias_and_cross_val_score(exact_data):
    X, y = exact_data
    make = lambda: CaruanaEnsemble([  # noqa: E731
        ("plus", ColumnRegressor(offset=1.0)),
        ("minus", ColumnRegressor(offset=-1.0)),
    ], cv=3)
    used = make().use(X, y)
    fitted = make().fit(X, y)
    assert np.allclose(used.predict(X[:10]), fitted.predict(X[:10]))
    assert used.weights_ == fitted.weights_
    scores = cross_val_score(make(), X, y, cv=3)
    assert scores.shape == (3,)
    assert np.isfinite(scores).all()


# -- residual boosting ----------------------------------------------------


@pytest.fixture(scope="module")
def residual_data():
    # Base stub predicts X0; residuals are exactly 2 * X1.
    rng = np.random.default_rng(3)
    X = rng.normal(size=(150, 2))
    y = X[:, 0] + 2.0 * X[:, 1]
    return X, y


def test_boosting_accepts_correlated_residuals(residual_data):
    X, y = residual_data
    model = ResidualBoostingRegressor(
        estimator=ColumnRegressor(column=0),
        residual_estimator=ColumnRegressor(column=1, scale=2.0),
        cv=3,
    ).fit(X, y)
    assert model.gate_.boost is True
    assert model.resid_corr_ == pytest.approx(1.0)
    assert model.shrinkage_ == pytest.approx(1.0)
    assert model.residual_estimator_ is not None
    assert model.oof_rmse_ == pytest.approx(0.0)
    assert model.base_oof_rmse_ > 1.0
    assert np.allclose(model.predict(X[:20]), y[:20])


def test_boosting_refuses_anti_correlated_residuals(residual_data):
    X, y = residual_data
    model = ResidualBoostingRegressor(
        estimator=ColumnRegressor(column=0),
        residual_estimator=ColumnRegressor(column=1, scale=-2.0),
        cv=3,
    ).fit(X, y)
    assert model.gate_.boost is False
    assert model.resid_corr_ == pytest.approx(-1.0)
    assert "refusing" in model.gate_.reason
    assert model.residual_estimator_ is None
    assert model.shrinkage_ == 0.0
    # Prediction falls back to the base estimator alone.
    assert np.allclose(model.predict(X[:20]), X[:20, 0])


def test_boosting_fixed_shrinkage_and_zero(residual_data):
    X, y = residual_data
    half = ResidualBoostingRegressor(
        estimator=ColumnRegressor(column=0),
        residual_estimator=ColumnRegressor(column=1, scale=2.0),
        cv=3, shrinkage=0.5,
    ).fit(X, y)
    assert half.shrinkage_ == pytest.approx(0.5)
    assert np.allclose(half.predict(X[:20]), X[:20, 0] + X[:20, 1])

    zero = ResidualBoostingRegressor(
        estimator=ColumnRegressor(column=0),
        residual_estimator=ColumnRegressor(column=1, scale=2.0),
        cv=3, shrinkage=0.0,
    ).fit(X, y)
    assert zero.gate_.boost is True
    assert zero.residual_estimator_ is None
    assert zero.shrinkage_ == 0.0
    assert np.allclose(zero.predict(X[:20]), X[:20, 0])

    # A fixed shrinkage does not override a refusing gate.
    refused = ResidualBoostingRegressor(
        estimator=ColumnRegressor(column=0),
        residual_estimator=ColumnRegressor(column=1, scale=-2.0),
        cv=3, shrinkage=0.5,
    ).fit(X, y)
    assert refused.residual_estimator_ is None
    assert refused.shrinkage_ == 0.0


def test_boosting_errors_and_use_alias(residual_data):
    X, y = residual_data
    with pytest.raises(ValueError, match="shrinkage"):
        ResidualBoostingRegressor(
            estimator=ColumnRegressor(), shrinkage=1.5).fit(X, y)
    with pytest.raises(ValueError, match="shrinkage"):
        ResidualBoostingRegressor(
            estimator=ColumnRegressor(), shrinkage="fast").fit(X, y)
    with pytest.raises(NotFittedError):
        ResidualBoostingRegressor(estimator=ColumnRegressor()).predict(X)

    make = lambda: ResidualBoostingRegressor(  # noqa: E731
        estimator=ColumnRegressor(column=0),
        residual_estimator=ColumnRegressor(column=1, scale=2.0),
        cv=3,
    )
    used = make().use(X, y)
    fitted = make().fit(X, y)
    assert np.allclose(used.predict(X[:20]), fitted.predict(X[:20]))
    assert used.shrinkage_ == fitted.shrinkage_


def test_blocked_splitter_cv(exact_data, residual_data):
    # TimeSeriesSplit is not a partition (early rows are never
    # tested), which cross_val_predict refuses; the wrappers must
    # still work, running diagnostics on the covered rows.
    X, y = exact_data
    ensemble = CaruanaEnsemble([
        ("perfect", ColumnRegressor(column=0)),
        ("shifted", ColumnRegressor(column=0, offset=1.0)),
    ], cv=TimeSeriesSplit(n_splits=3)).fit(X, y)
    assert ensemble.weights_["perfect"] == pytest.approx(1.0)
    assert np.allclose(ensemble.predict(X[:10]), y[:10])

    X, y = residual_data
    model = ResidualBoostingRegressor(
        estimator=ColumnRegressor(column=0),
        residual_estimator=ColumnRegressor(column=1, scale=2.0),
        cv=TimeSeriesSplit(n_splits=3),
    ).fit(X, y)
    assert model.gate_.boost is True
    assert model.shrinkage_ == pytest.approx(1.0)
    assert np.allclose(model.predict(X[:20]), y[:20])

    # An iterable of splits is materialized and reused per candidate.
    splits = list(KFold(3, shuffle=True, random_state=0).split(X))
    ensemble = CaruanaEnsemble([
        ColumnRegressor(column=0),
        ColumnRegressor(column=1),
    ], cv=splits).fit(X, y)
    assert sum(ensemble.weights_.values()) == pytest.approx(1.0)


# -- clone / get_params ---------------------------------------------------


def test_clone_and_get_params_all_three():
    conformal = ConformalRegressor(
        estimator=ColumnRegressor(spread=0.5), alpha=0.1,
        method="mondrian", calibration_size=30, n_groups=4,
        random_state=7,
    )
    params = conformal.get_params()
    assert params["alpha"] == 0.1
    assert params["method"] == "mondrian"
    assert params["calibration_size"] == 30
    assert params["estimator__spread"] == 0.5
    cloned = clone(conformal)
    assert cloned.get_params()["estimator__spread"] == 0.5
    assert cloned.estimator is not conformal.estimator
    assert not hasattr(cloned, "corrections_")

    # Default estimator stays None in params; resolution is fit-time.
    assert ConformalRegressor().get_params()["estimator"] is None
    assert ResidualBoostingRegressor().get_params()["estimator"] is None
    assert ResidualBoostingRegressor().get_params()[
        "residual_estimator"] is None

    ensemble = CaruanaEnsemble(
        [("a", ColumnRegressor(offset=1.0)), ("b", MeanRegressor())],
        cv=3, max_picks=10, tol=1e-3,
    )
    cloned = clone(ensemble)
    assert cloned.cv == 3 and cloned.max_picks == 10
    assert cloned.estimators[0][0] == "a"
    assert cloned.estimators[0][1].offset == 1.0
    assert cloned.estimators[0][1] is not ensemble.estimators[0][1]
    assert not hasattr(cloned, "weights_")

    boosted = ResidualBoostingRegressor(
        estimator=ColumnRegressor(),
        residual_estimator=ColumnRegressor(column=1),
        cv=3, shrinkage=0.25, min_corr=0.1,
    )
    cloned = clone(boosted)
    assert cloned.shrinkage == 0.25 and cloned.min_corr == 0.1
    assert cloned.residual_estimator.column == 1
    assert cloned.estimator is not boosted.estimator
    assert not hasattr(cloned, "gate_")


def test_exports():
    import kogumo

    for name in ["ConformalRegressor", "CaruanaEnsemble",
                 "ResidualBoostingRegressor"]:
        assert callable(getattr(kogumo, name))


# -- KogumoRegressor integration smoke ------------------------------------


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("ckpt") / "zepto.pt"
    torch.save(
        {"model": build_regressor("zepto").state_dict(), "config": "zepto"},
        path,
    )
    return str(path)


def test_conformal_with_kogumo_regressor(checkpoint):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(96, 3))
    y = 2 * X[:, 0] - X[:, 1] + rng.normal(scale=0.1, size=96)
    model = ConformalRegressor(
        estimator=KogumoRegressor(
            checkpoint=checkpoint, device="cpu",
            num_estimators=2, random_state=0,
        ),
        calibration_size=0.25, random_state=0,
    ).use(X[:80], y[:80])
    assert model.n_context_ == 60
    assert model.n_calibration_ == 20
    pred = model.predict(X[80:])
    lower, upper = model.predict_interval(X[80:])
    q = model.predict_quantiles(X[80:])
    assert pred.shape == (16,) and q.shape == (16, 99)
    assert np.isfinite(pred).all()
    assert np.all(lower <= pred) and np.all(pred <= upper)


class CountRegressor(BaseEstimator, RegressorMixin):
    """Predicts column 0 plus a num_estimators-dependent offset."""

    def __init__(self, num_estimators=8):
        self.num_estimators = num_estimators

    def fit(self, X, y):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return X[:, 0] + 0.01 * self.num_estimators


def test_boost_oof_num_estimators_default_inherits_and_opt_in():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 2))
    y = X[:, 0] + 2.0 * X[:, 1]
    residual = ColumnRegressor(column=1, scale=2.0)

    default = ResidualBoostingRegressor(
        estimator=CountRegressor(num_estimators=8),
        residual_estimator=residual, cv=3).use(X, y)
    assert default.num_estimators_ == 8
    assert default.oof_num_estimators_ == 8
    assert default.estimator_.num_estimators == 8

    reduced = ResidualBoostingRegressor(
        estimator=CountRegressor(num_estimators=8),
        residual_estimator=residual, cv=3,
        oof_num_estimators=2).use(X, y)
    assert reduced.num_estimators_ == 8
    assert reduced.oof_num_estimators_ == 2
    # Predict path keeps the full count; only base OOF was reduced.
    assert reduced.estimator_.num_estimators == 8
    assert clone(reduced).oof_num_estimators == 2

    for bad in (0, -1, 2.5, True, "2"):
        with pytest.raises(ValueError, match="oof_num_estimators"):
            ResidualBoostingRegressor(
                estimator=CountRegressor(), cv=3,
                oof_num_estimators=bad).use(X, y)
    with pytest.raises(ValueError, match="num_estimators parameter"):
        ResidualBoostingRegressor(
            estimator=ColumnRegressor(), cv=3,
            oof_num_estimators=2).use(X, y)
