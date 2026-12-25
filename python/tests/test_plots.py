# SPDX-License-Identifier: Apache-2.0
"""Plotnine plot tests on fake explainability result frames."""
import sys

import numpy as np
import pandas as pd
import pytest

plotnine = pytest.importorskip("plotnine")

from kogumo import (plot_ale, plot_calibration, plot_context_influence,
                    plot_explanation, plot_importance, plot_pdp)
from kogumo.explain import CalibrationReport


def importance_frame():
    return pd.DataFrame({
        "feature": ["driver", "weak", "noise"] * 2,
        "scope": ["query"] * 3 + ["context"] * 3,
        "rmse_increase": [3.61, 0.20, 0.005, 0.90, 0.08, 0.002],
        "rmse_increase_std": [0.25, 0.05, 0.01, 0.12, 0.03, 0.008],
        "pinball_increase": [0.4, 0.03, 0.001, 0.12, 0.01, 0.0],
        "pinball_increase_std": [0.03, 0.01, 0.002, 0.02, 0.005, 0.001],
    })


def test_plot_importance_both_scopes():
    plot = plot_importance(importance_frame())
    assert isinstance(plot, plotnine.ggplot)
    # bars, error bars, zero line
    assert len(plot.layers) == 3


def test_plot_importance_single_scope():
    frame = importance_frame()
    plot = plot_importance(frame[frame["scope"] == "query"])
    assert isinstance(plot, plotnine.ggplot)


def test_plot_pdp_and_ale():
    grid = np.linspace(-2, 2, 10)
    pdp = pd.DataFrame({
        "grid": grid, "pred_median": 3 * grid,
        "pred_mean": 3 * grid + 0.1,
        "interval_width": 1.2 + 0.3 * np.abs(grid),
    })
    plot = plot_pdp(pdp, feature="driver")
    assert isinstance(plot, plotnine.ggplot)
    assert len(plot.layers) == 2
    ale_frame = pd.DataFrame({
        "bin_center": grid, "effect": 3 * grid,
        "n": [20, 35, 50, 80, 100, 100, 80, 50, 35, 20],
    })
    plot = plot_ale(ale_frame, feature="driver")
    assert isinstance(plot, plotnine.ggplot)
    assert len(plot.layers) == 3


def test_plot_calibration():
    report = CalibrationReport(
        coverage=0.80, median_bias=0.01,
        by_group=pd.DataFrame({
            "group": range(5), "n": [30] * 5,
            "coverage": [0.83, 0.80, 0.77, 0.81, 0.79],
            "median_bias": [0.0] * 5, "mean_width": [1.5] * 5,
        }),
        pit_mean=0.5,
        pit_deciles=pd.DataFrame({
            "decile": range(10),
            "count": [14, 16, 15, 17, 14, 15, 16, 14, 15, 14],
            "expected": [15.0] * 10,
        }),
        pinball=pd.DataFrame({
            "level": [0.1, 0.5, 0.9], "pinball": [0.2, 0.3, 0.2],
        }),
    )
    plot = plot_calibration(report)
    assert isinstance(plot, plotnine.ggplot)
    assert len(plot.layers) == 4


def test_plot_explanation_and_influence():
    explanation = pd.DataFrame({
        "feature": ["driver", "weak", "noise"],
        "value": [2.1, 0.4, -0.3], "reference": [0.0, 0.0, 0.0],
        "contribution": [6.2, 0.2, -0.01],
        "interval_width_change": [0.1, 0.0, 0.0],
    })
    plot = plot_explanation(explanation)
    assert isinstance(plot, plotnine.ggplot)
    influence = pd.DataFrame({
        "block": range(5), "block_size": [60] * 5,
        "mean_abs_shift": [0.42, 0.18, 0.09, 0.05, 0.02],
        "max_abs_shift": [1.1, 0.5, 0.3, 0.15, 0.06],
    })
    plot = plot_context_influence(influence)
    assert isinstance(plot, plotnine.ggplot)
    assert len(plot.layers) == 2


def test_plot_renders_to_png(tmp_path):
    path = tmp_path / "importance.png"
    plot_importance(importance_frame()).save(
        str(path), dpi=100, verbose=False)
    assert path.exists() and path.stat().st_size > 0


def test_plot_validation_errors():
    with pytest.raises(ValueError, match="missing columns"):
        plot_importance(pd.DataFrame({"feature": ["a"]}))
    with pytest.raises(TypeError, match="CalibrationReport"):
        plot_calibration(object())


def test_missing_plotnine_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "plotnine", None)
    with pytest.raises(ImportError, match="pip install plotnine"):
        plot_importance(importance_frame())
