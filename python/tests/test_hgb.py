# SPDX-License-Identifier: Apache-2.0
"""Tests for the vendored hgb.cpp core and tree residual option."""
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone

from kogumo import HGBRegressor, ResidualBoostingRegressor

FIXTURES = Path(__file__).parent / "fixtures"


def _signal(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] > 0) * 3 + X[:, 1] * 2 + rng.normal(scale=0.3, size=n)
    return X, y


def test_hgb_learns_signal():
    X, y = _signal()
    model = HGBRegressor().fit(X, y)
    pred = model.predict(X)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    assert model.n_trees_ == 200
    assert rmse < 0.35 * float(y.std())


def test_hgb_defaults_match_r():
    params = HGBRegressor().get_params()
    assert params["max_iter"] == 200
    assert params["learning_rate"] == 0.06
    assert params["max_leaf_nodes"] == 31
    assert params["min_samples_leaf"] == 20
    assert params["max_bins"] == 255
    assert clone(HGBRegressor()).get_params() == params


def test_hgb_constant_nan_tiny():
    X, y = _signal(500)
    X[:, 2] = 1.5           # constant column
    X[:, 3] = np.nan        # all-missing column
    X[::17, 1] = np.inf     # infinite is missing
    model = HGBRegressor(max_iter=50).fit(X, y)
    assert np.all(np.isfinite(model.predict(X)))

    tiny = HGBRegressor().fit(X[:3], y[:3])
    assert np.all(np.isfinite(tiny.predict(X[:3])))
    one = HGBRegressor().fit(X[:1], y[:1])
    assert one.predict(X[:1])[0] == pytest.approx(y[0])


def test_hgb_deterministic_and_pickle():
    X, y = _signal(800)
    first = HGBRegressor(early_stopping=True).fit(X, y).predict(X)
    second = HGBRegressor(early_stopping=True).fit(X, y).predict(X)
    assert np.array_equal(first, second)
    model = HGBRegressor(max_iter=30).fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    assert np.array_equal(restored.predict(X), model.predict(X))


def test_hgb_rejects_bad_inputs():
    X, y = _signal(100)
    with pytest.raises(ValueError, match="finite"):
        HGBRegressor().fit(X, np.where(np.arange(100) == 0, np.nan, y))
    model = HGBRegressor(max_iter=5).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :3])
    with pytest.raises(ValueError, match="not fitted"):
        HGBRegressor().predict(X)


def test_hgb_parity_fixture():
    # Shared fixture with the R package: identical data and defaults
    # must give identical predictions from the one C++ core.
    X = np.loadtxt(FIXTURES / "hgb_fixture_x.csv", delimiter=",")
    y = np.loadtxt(FIXTURES / "hgb_fixture_y.csv", delimiter=",")
    expected = np.loadtxt(FIXTURES / "hgb_fixture_pred.csv",
                          delimiter=",")
    pred = HGBRegressor().fit(X, y).predict(X)
    assert np.max(np.abs(pred - expected)) < 1e-9


class _ColumnZero(BaseEstimator, RegressorMixin):
    """Base stub: predicts column 0, leaving column 1 in residuals."""

    def fit(self, X, y):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        return np.asarray(X, dtype=np.float64)[:, 0]


def test_residual_boosting_hgb_option():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1200, 4))
    # Residual after column 0 is a step in column 1: tree food.
    y = X[:, 0] + 2.0 * (X[:, 1] > 0) + rng.normal(scale=0.2, size=1200)
    boosted = ResidualBoostingRegressor(
        estimator=_ColumnZero(), residual_estimator="hgb", cv=5
    ).fit(X, y)
    assert boosted.gate_.boost
    assert boosted.resid_corr_ > 0.5
    assert isinstance(boosted.residual_estimator_, HGBRegressor)
    pred = boosted.predict(X)
    assert float(np.sqrt(np.mean((pred - y) ** 2))) < 0.5
    # Clone keeps the string option verbatim.
    assert clone(boosted).residual_estimator == "hgb"


def test_residual_boosting_bad_string():
    X, y = _signal(100)
    with pytest.raises(ValueError, match="'hgb'"):
        ResidualBoostingRegressor(
            estimator=_ColumnZero(), residual_estimator="xgb"
        ).fit(X, y)


def test_package_imports_without_hgb_extension():
    # Simulate a source install with no compiled extension: the
    # package must import, and only HGB use raises, clearly.
    code = (
        "import sys; sys.modules['kogumo._hgb'] = None\n"
        "import numpy as np\n"
        "import kogumo\n"
        "assert kogumo.HGBRegressor is not None\n"
        "try:\n"
        "    kogumo.HGBRegressor().fit(np.zeros((10, 2)),"
        " np.zeros(10))\n"
        "except ImportError as exc:\n"
        "    assert 'compiled extension is missing' in str(exc)\n"
        "else:\n"
        "    raise AssertionError('expected ImportError')\n"
        "print('ok')\n"
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
