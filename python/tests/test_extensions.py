# SPDX-License-Identifier: Apache-2.0
"""Tests for kogumo.extensions (conformal, Caruana, gated boosting).

Deterministic synthetic data only: no network, no checkpoints.
"""
import numpy as np
import pandas as pd
import pytest

from kogumo.extensions import (boost_gate, boost_shrinkage, caruana,
                               conformal_cqr, conformal_mondrian)


def test_exports():
    import kogumo

    for name in ["conformal_cqr", "conformal_mondrian", "caruana",
                 "boost_gate", "boost_shrinkage"]:
        assert callable(getattr(kogumo, name))


# -- conformal CQR ------------------------------------------------------


def test_cqr_hand_checked_correction():
    # Raw interval [0, 10] for every calibration row. Scores are
    # max(0 - y, y - 10): 5, 4, 3, 2, 1, -5, 1, 2, 3.
    # Sorted: -5, 1, 1, 2, 2, 3, 3, 4, 5. With n = 9 and alpha = 0.2
    # the finite-sample index is ceil((9 + 1) * 0.8) = 8, so the
    # correction is the 8th smallest score, 4.
    q_cal = np.tile([0.0, 10.0], (9, 1))
    y_cal = np.array([-5.0, -4, -3, -2, -1, 5, 11, 12, 13])
    q_test = np.array([[0.0, 10.0], [20.0, 30.0]])
    fit = conformal_cqr(q_cal, y_cal, q_test, alpha=0.2, lower=0, upper=1)
    assert fit.correction == pytest.approx(4.0)
    assert fit.lower == pytest.approx([-4.0, 16.0])
    assert fit.upper == pytest.approx([14.0, 34.0])
    # Only y = 5 falls inside the raw interval.
    assert fit.raw_cal_coverage == pytest.approx(1 / 9)


def test_cqr_level_clips_to_max_score():
    # alpha = 0.01, n = 9: ceil(10 * 0.99) = 10 > n, level clips to 1
    # and the correction is the largest score.
    q_cal = np.tile([0.0, 10.0], (9, 1))
    y_cal = np.array([-5.0, -4, -3, -2, -1, 5, 11, 12, 13])
    fit = conformal_cqr(q_cal, y_cal, q_cal[:1], alpha=0.01, lower=0, upper=1)
    assert fit.correction == pytest.approx(5.0)


def test_cqr_default_columns_are_p10_p90():
    rng = np.random.default_rng(0)
    q_cal = np.sort(rng.normal(size=(200, 99)), axis=1)
    y_cal = rng.normal(size=200)
    q_test = np.sort(rng.normal(size=(10, 99)), axis=1)
    default = conformal_cqr(q_cal, y_cal, q_test)
    explicit = conformal_cqr(q_cal, y_cal, q_test, lower=9, upper=89)
    assert default.correction == explicit.correction
    assert default.lower == pytest.approx(explicit.lower)
    assert default.upper == pytest.approx(explicit.upper)


def test_cqr_negative_correction_when_conservative():
    q_cal = np.tile([-10.0, 10.0], (50, 1))
    y_cal = np.zeros(50)
    fit = conformal_cqr(q_cal, y_cal, q_cal[:2], lower=0, upper=1)
    assert fit.correction == pytest.approx(-10.0)
    assert fit.raw_cal_coverage == pytest.approx(1.0)


# -- Mondrian -----------------------------------------------------------


def test_mondrian_per_group_corrections_and_edges():
    # 20 calibration rows, group 0..19, median edge at 9.5. Lower
    # group outcomes sit mid-interval (score -5), upper group outcomes
    # miss high by 10 (score 10). Each group has n = 10, so the
    # correction index is ceil(11 * 0.8) = 9 of 10 identical scores.
    q_cal = np.tile([0.0, 10.0], (20, 1))
    y_cal = np.array([5.0] * 10 + [20.0] * 10)
    group_cal = np.arange(20.0)
    q_test = np.tile([0.0, 10.0], (4, 1))
    # Out-of-range test groups land in the first and last group.
    group_test = np.array([-100.0, 5.0, 15.0, 1000.0])
    fit = conformal_mondrian(q_cal, y_cal, q_test, group_cal, group_test,
                             lower=0, upper=1, n_groups=2)
    assert fit.edges[0] == -np.inf
    assert fit.edges[-1] == np.inf
    assert fit.edges[1] == pytest.approx(9.5)
    assert fit.corrections == pytest.approx([-5.0, 10.0])
    assert fit.lower == pytest.approx([5.0, 5.0, -10.0, -10.0])
    assert fit.upper == pytest.approx([5.0, 5.0, 20.0, 20.0])


def test_mondrian_value_on_edge_goes_to_lower_group():
    q_cal = np.tile([0.0, 10.0], (20, 1))
    y_cal = np.array([5.0] * 10 + [20.0] * 10)
    group_cal = np.arange(20.0)
    fit = conformal_mondrian(q_cal, y_cal, np.tile([0.0, 10.0], (1, 1)),
                             group_cal, np.array([9.5]),
                             lower=0, upper=1, n_groups=2)
    assert fit.lower == pytest.approx([5.0])


def test_mondrian_five_groups_edges():
    rng = np.random.default_rng(1)
    n = 500
    group_cal = rng.normal(size=n)
    q_cal = np.column_stack([group_cal - 1.0, group_cal + 1.0])
    y_cal = group_cal + rng.normal(scale=0.5, size=n)
    fit = conformal_mondrian(q_cal, y_cal, q_cal[:5], group_cal,
                             group_cal[:5], lower=0, upper=1)
    assert len(fit.edges) == 6
    assert len(fit.corrections) == 5
    interior = np.quantile(group_cal, [0.2, 0.4, 0.6, 0.8])
    assert fit.edges[1:-1] == pytest.approx(interior)


# -- Caruana ------------------------------------------------------------


def test_caruana_picks_best_and_stops():
    y = np.arange(10.0)
    oof = pd.DataFrame({
        "perfect": y,
        "noisy": y + 1.0,
        "bad": y + 5.0,
    })
    fit = caruana(oof, y)
    assert fit.picks == ["perfect"]
    assert fit.weights == {"perfect": 1.0, "noisy": 0.0, "bad": 0.0}
    assert fit.counts == {"perfect": 1, "noisy": 0, "bad": 0}
    assert fit.oof_rmse == pytest.approx(0.0)
    assert fit.single_rmse["noisy"] == pytest.approx(1.0)
    assert fit.names == ("perfect", "noisy", "bad")


def test_caruana_blends_opposite_errors():
    y = np.zeros(8)
    oof = pd.DataFrame({"plus": np.ones(8), "minus": -np.ones(8),
                        "far": np.full(8, 5.0)})
    fit = caruana(oof, y)
    # Tie between plus and minus goes to the earliest candidate, then
    # adding minus averages to exactly zero error.
    assert fit.picks == ["plus", "minus"]
    assert fit.weights["plus"] == pytest.approx(0.5)
    assert fit.weights["minus"] == pytest.approx(0.5)
    assert sum(fit.weights.values()) == pytest.approx(1.0)
    assert sum(fit.counts.values()) == len(fit.picks)
    assert fit.oof_rmse == pytest.approx(0.0)


def test_caruana_ndarray_default_names():
    rng = np.random.default_rng(2)
    y = rng.normal(size=100)
    oof = np.column_stack([y + rng.normal(scale=0.1, size=100),
                           y + rng.normal(scale=1.0, size=100)])
    fit = caruana(oof, y, max_picks=10)
    assert fit.names == ("cand_1", "cand_2")
    assert set(fit.weights) == {"cand_1", "cand_2"}
    assert sum(fit.weights.values()) == pytest.approx(1.0)
    assert sum(fit.counts.values()) == len(fit.picks) <= 10
    assert fit.oof_rmse <= min(fit.single_rmse.values()) + 1e-12


def test_caruana_tol_stops_early():
    y = np.zeros(4)
    oof = np.column_stack([np.ones(4), -np.ones(4)])
    # Improvement from the second pick is 1.0, below tol = 2.0.
    fit = caruana(oof, y, tol=2.0)
    assert len(fit.picks) == 1


# -- boost gate and shrinkage -------------------------------------------


def test_boost_gate_accepts_correlated_residuals():
    y = np.array([1.0, -2.0, 3.0, -1.0, 2.0])
    base = np.zeros(5)
    fit = boost_gate(base, y.copy(), y)
    assert fit.boost is True
    assert fit.resid_corr == pytest.approx(1.0)
    assert fit.reason == "residuals carry predictable structure"


def test_boost_gate_refuses_anti_correlated_residuals():
    y = np.array([1.0, -2.0, 3.0, -1.0, 2.0])
    fit = boost_gate(np.zeros(5), -y, y)
    assert fit.boost is False
    assert fit.resid_corr == pytest.approx(-1.0)
    assert fit.reason == (
        "residuals anti-correlate or carry no structure; refusing"
    )


def test_boost_gate_undefined_correlation_refuses():
    y = np.array([1.0, -2.0, 3.0])
    fit = boost_gate(np.zeros(3), np.ones(3), y)
    assert fit.boost is False
    assert np.isnan(fit.resid_corr)
    assert fit.reason == "residual correlation undefined"


def test_boost_gate_min_corr_threshold():
    y = np.array([1.0, -2.0, 3.0, -1.0, 2.0])
    assert boost_gate(np.zeros(5), y.copy(), y, min_corr=0.5).boost
    assert not boost_gate(np.zeros(5), y.copy(), y, min_corr=1.0).boost


def test_boost_shrinkage_picks_full_lr_when_residuals_exact():
    y = np.array([1.0, -2.0, 3.0, -1.0, 2.0])
    fit = boost_shrinkage(np.zeros(5), y.copy(), y)
    assert fit.lr == pytest.approx(1.0)
    assert fit.oof_rmse == pytest.approx(0.0)
    assert fit.base_rmse == pytest.approx(np.sqrt(np.mean(y ** 2)))
    assert len(fit.scores) == 20
    assert fit.grid[0] == pytest.approx(0.05)
    assert fit.grid[-1] == pytest.approx(1.0)


def test_boost_shrinkage_zero_lr_when_no_gain():
    y = np.array([1.0, -2.0, 3.0, -1.0, 2.0])
    fit = boost_shrinkage(np.zeros(5), -y, y)
    assert fit.lr == 0.0
    assert fit.oof_rmse == pytest.approx(fit.base_rmse)
    assert np.all(fit.scores > fit.base_rmse)


def test_boost_shrinkage_custom_grid():
    y = np.array([2.0, -2.0, 2.0, -2.0])
    # Residual predictions overshoot by 2x, so lr = 0.5 is exact.
    fit = boost_shrinkage(np.zeros(4), 2 * y, y,
                          grid=np.array([0.25, 0.5, 0.75]))
    assert fit.lr == pytest.approx(0.5)
    assert fit.oof_rmse == pytest.approx(0.0)
    assert len(fit.scores) == 3


# -- validation ---------------------------------------------------------


def test_validation_conformal():
    q = np.tile([0.0, 10.0], (10, 1))
    y = np.zeros(10)
    with pytest.raises(ValueError, match="alpha"):
        conformal_cqr(q, y, q, alpha=0.0, lower=0, upper=1)
    with pytest.raises(ValueError, match="alpha"):
        conformal_cqr(q, y, q, alpha=1.0, lower=0, upper=1)
    with pytest.raises(ValueError, match="lower"):
        conformal_cqr(q, y, q, lower=2, upper=1)
    with pytest.raises(ValueError, match="must be below"):
        conformal_cqr(q, y, q, lower=1, upper=1)
    with pytest.raises(ValueError, match="y_cal"):
        conformal_cqr(q, y[:5], q, lower=0, upper=1)
    with pytest.raises(ValueError, match="columns"):
        conformal_cqr(q, y, np.zeros((3, 3)), lower=0, upper=1)
    bad = q.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        conformal_cqr(bad, y, q, lower=0, upper=1)
    with pytest.raises(ValueError, match="empty"):
        conformal_cqr(np.empty((0, 2)), np.empty(0), q, lower=0, upper=1)


def test_validation_mondrian():
    q = np.tile([0.0, 10.0], (10, 1))
    y = np.zeros(10)
    group = np.arange(10.0)
    with pytest.raises(ValueError, match="n_groups"):
        conformal_mondrian(q, y, q, group, group, lower=0, upper=1,
                           n_groups=1)
    with pytest.raises(ValueError, match="group_cal"):
        conformal_mondrian(q, y, q, group[:5], group, lower=0, upper=1)
    with pytest.raises(ValueError, match="group_test"):
        conformal_mondrian(q, y, q, group, group[:5], lower=0, upper=1)
    with pytest.raises(ValueError, match="not unique"):
        conformal_mondrian(q, y, q, np.ones(10), group, lower=0, upper=1)


def test_validation_caruana():
    y = np.zeros(5)
    oof = np.ones((5, 2))
    with pytest.raises(ValueError, match="y"):
        caruana(oof, y[:3])
    with pytest.raises(ValueError, match="max_picks"):
        caruana(oof, y, max_picks=0)
    with pytest.raises(ValueError, match="tol"):
        caruana(oof, y, tol=-1.0)
    with pytest.raises(ValueError, match="finite"):
        caruana(np.full((5, 2), np.inf), y)
    with pytest.raises(ValueError, match="empty"):
        caruana(np.empty((0, 2)), np.empty(0))
    dup = pd.DataFrame(np.ones((5, 2)), columns=["a", "a"])
    with pytest.raises(ValueError, match="duplicate"):
        caruana(dup, y)


def test_validation_boost():
    y = np.zeros(5)
    with pytest.raises(ValueError, match="resid_oof"):
        boost_gate(y, y[:3], y)
    with pytest.raises(ValueError, match="finite"):
        boost_gate(np.full(5, np.nan), y, y)
    with pytest.raises(ValueError, match="min_corr"):
        boost_gate(y, y, y, min_corr=np.inf)
    with pytest.raises(ValueError, match="empty"):
        boost_shrinkage(np.empty(0), np.empty(0), np.empty(0))
    with pytest.raises(ValueError, match="grid"):
        boost_shrinkage(y, y, y, grid=np.empty(0))
    with pytest.raises(ValueError, match="finite"):
        boost_shrinkage(y, y, y, grid=np.array([0.5, np.nan]))
