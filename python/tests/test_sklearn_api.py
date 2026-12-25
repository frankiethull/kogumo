"""KogumoRegressor sklearn interface tests (no network).

Weights come from a random-init zepto checkpoint saved to a tmp file,
passed through the checkpoint parameter.
"""
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_score

from kogumo import KogumoRegressor
from kogumo.model import build_regressor


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("ckpt") / "zepto.pt"
    torch.save(
        {"model": build_regressor("zepto").state_dict(), "config": "zepto"},
        path,
    )
    return str(path)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(96, 3))
    y = 2 * X[:, 0] - X[:, 1] + rng.normal(scale=0.1, size=96)
    return X, y


def make(checkpoint, **kw):
    kw.setdefault("num_estimators", 2)
    kw.setdefault("random_state", 0)
    return KogumoRegressor(checkpoint=checkpoint, device="cpu", **kw)


def test_clone_and_get_params(checkpoint):
    est = make(checkpoint, tier="zepto", context_size=50)
    params = est.get_params()
    assert params["tier"] == "zepto"
    assert params["context_size"] == 50
    cloned = clone(est)
    assert cloned.get_params() == params
    assert not hasattr(cloned, "n_features_in_")


def test_fit_predict_quantiles(checkpoint, data):
    X, y = data
    est = make(checkpoint).fit(X[:80], y[:80])
    pred = est.predict(X[80:])
    q = est.predict_quantiles(X[80:])
    assert pred.shape == (16,)
    assert q.shape == (16, 99)
    assert np.isfinite(pred).all() and np.isfinite(q).all()
    assert np.allclose(pred, np.median(q, axis=-1))
    assert est.n_features_in_ == 3
    assert est.n_context_ == 80
    assert np.isfinite(est.score(X[80:], y[80:]))


def test_use_is_exact_alias_of_fit(checkpoint, data):
    X, y = data
    used = make(checkpoint).use(X[:80], y[:80])
    fitted = make(checkpoint).fit(X[:80], y[:80])
    assert np.allclose(used.predict(X[80:]), fitted.predict(X[80:]))
    assert np.allclose(
        used.predict_quantiles(X[80:]), fitted.predict_quantiles(X[80:])
    )
    assert used.n_context_ == fitted.n_context_


def test_dataframe_feature_names(checkpoint, data):
    X, y = data
    frame = pd.DataFrame(X, columns=["a", "b", "c"])
    est = make(checkpoint).fit(frame.iloc[:80], pd.Series(y[:80]))
    assert list(est.feature_names_in_) == ["a", "b", "c"]
    assert est.predict(frame.iloc[80:]).shape == (16,)
    with pytest.raises(ValueError, match="Feature names"):
        est.predict(frame.iloc[80:].rename(columns={"a": "z"}))
    with pytest.raises(ValueError, match="features"):
        est.predict(X[80:, :2])


def test_validation_errors(checkpoint, data):
    X, y = data
    frame = pd.DataFrame(X, columns=["a", "b", "c"])
    frame["label"] = ["x"] * len(frame)
    with pytest.raises(ValueError, match="non-numeric columns.*label"):
        make(checkpoint).fit(frame, y)
    bad_y = y.copy()
    bad_y[0] = np.nan
    with pytest.raises(ValueError, match="y contains NaN"):
        make(checkpoint).fit(X, bad_y)
    with pytest.raises(ValueError, match="tier must be one of"):
        make(checkpoint, tier="yocto").fit(X, y)
    with pytest.raises(NotFittedError):
        make(checkpoint).predict(X)


def test_nan_features_allowed(checkpoint, data):
    X, y = data
    X = X.copy()
    X[::7, 1] = np.nan
    est = make(checkpoint).fit(X[:80], y[:80])
    assert np.isfinite(est.predict(X[80:])).all()


def test_context_cap_keeps_most_recent(checkpoint, data):
    X, y = data
    est = make(checkpoint, context_size=32).fit(X, y)
    assert est.n_context_ == 32
    assert np.array_equal(est.X_context_, X[-32:])
    assert np.array_equal(est.y_context_, y[-32:])


def test_cross_val_score_smoke(checkpoint, data):
    X, y = data
    scores = cross_val_score(make(checkpoint), X, y, cv=2)
    assert scores.shape == (2,)
    assert np.isfinite(scores).all()
