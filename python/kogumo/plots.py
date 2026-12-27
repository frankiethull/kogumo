# SPDX-License-Identifier: Apache-2.0
"""Plotnine plots for kogumo explainability results.

The explainability tools in :mod:`kogumo.explain` return tidy
DataFrames; this module is the visualization layer on top of them.
Every function takes a result frame (or a CalibrationReport) and
returns a plotnine ggplot object the caller can theme, facet, or
save. Nothing here recomputes anything: the data frame stays the
source of truth, the plot is a view of it.

Plotnine is an optional dependency (the ``viz`` extra). It is
imported lazily inside each function, so importing kogumo never
requires it. Without plotnine the functions raise ImportError with
install instructions.

Encodings mirror the R package's ggplot2 methods, so the same
result reads the same way in both languages: horizontal sorted
bars for importance, influence, and occlusion contributions;
lines for partial dependence and ALE; coverage against the nominal
line and PIT deciles for calibration.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _plotnine():
    try:
        import plotnine as p9
    except ImportError as exc:
        raise ImportError(
            "kogumo plots need the optional plotnine dependency. "
            "Install it with `pip install plotnine`, or install "
            "kogumo with its viz extra from source: "
            "`pip install 'kogumo[viz] @ "
            "git+https://github.com/frankiethull/kogumo.git"
            "#subdirectory=python'`."
        ) from exc
    return p9


def _require_columns(result, columns, fn_name):
    if not isinstance(result, pd.DataFrame):
        raise TypeError(
            f"{fn_name} needs a pandas DataFrame result, got "
            f"{type(result).__name__}."
        )
    missing = [c for c in columns if c not in result.columns]
    if missing:
        raise ValueError(
            f"{fn_name} result is missing columns {missing}; "
            f"got columns {list(result.columns)}."
        )
    if len(result) == 0:
        raise ValueError(f"{fn_name} result is empty; nothing to plot.")
    return result


def _theme(p9, width=7.0, height=4.5):
    return p9.theme_minimal() + p9.theme(
        figure_size=(width, height),
        plot_title=p9.element_text(weight="bold"),
    )


def plot_importance(result):
    """Horizontal bars of permutation importance, sorted descending.

    ``result`` is the DataFrame from
    :func:`kogumo.permutation_importance`. Bars show the RMSE
    increase from permuting each feature, error bars the standard
    deviation across repeats. When both scopes are present they
    are colored side by side per feature, since query and context
    importance answer different questions and neither should hide
    the other. Features are ordered by their largest scope value.
    """
    p9 = _plotnine()
    frame = _require_columns(
        result,
        ["feature", "scope", "rmse_increase", "rmse_increase_std"],
        "plot_importance",
    ).copy()
    order = (
        frame.groupby("feature")["rmse_increase"].max()
        .sort_values(ascending=True).index.tolist()
    )
    frame["feature"] = pd.Categorical(
        frame["feature"], categories=order, ordered=True)
    frame["ymin"] = frame["rmse_increase"] - frame["rmse_increase_std"]
    frame["ymax"] = frame["rmse_increase"] + frame["rmse_increase_std"]
    scopes = frame["scope"].nunique()
    plot = (
        p9.ggplot(frame, p9.aes(x="feature", y="rmse_increase",
                                fill="scope" if scopes > 1 else None))
        + p9.geom_col(position="dodge" if scopes > 1 else "identity",
                      width=0.7)
        + p9.geom_errorbar(
            p9.aes(ymin="ymin", ymax="ymax",
                   group="scope" if scopes > 1 else None),
            position=p9.position_dodge(width=0.7) if scopes > 1
            else "identity",
            width=0.25,
        )
        + p9.geom_hline(yintercept=0, color="#666666", size=0.4)
        + p9.coord_flip()
        + p9.labs(
            title="Permutation importance",
            x="Feature",
            y="RMSE increase when permuted",
            fill="Scope",
        )
        + _theme(p9, height=max(3.5, 0.55 * len(order) + 1.5))
    )
    return plot


def plot_pdp(result, feature=None):
    """Partial dependence curve plus interval width, two panels.

    ``result`` is the DataFrame from
    :func:`kogumo.partial_dependence`. The top panel shows the
    mean predicted median and mean over the grid; the bottom
    panel shows the mean q90 minus q10 interval width. Width is
    plotted as its own panel rather than a ribbon, because the
    result carries width, not lower and upper bounds, and a
    ribbon would fabricate bounds around the median.
    """
    p9 = _plotnine()
    frame = _require_columns(
        result, ["grid", "pred_median", "pred_mean", "interval_width"],
        "plot_pdp",
    )
    prediction = frame.melt(
        id_vars="grid", value_vars=["pred_median", "pred_mean"],
        var_name="series", value_name="value")
    prediction["series"] = prediction["series"].map(
        {"pred_median": "predicted median", "pred_mean": "predicted mean"})
    prediction["panel"] = "Prediction"
    width = pd.DataFrame({
        "grid": frame["grid"],
        "series": "interval width (q90 - q10)",
        "value": frame["interval_width"],
        "panel": "Interval width",
    })
    long = pd.concat([prediction, width], ignore_index=True)
    long["panel"] = pd.Categorical(
        long["panel"], categories=["Prediction", "Interval width"],
        ordered=True)
    label = f" of {feature}" if feature else ""
    return (
        p9.ggplot(long, p9.aes(x="grid", y="value", color="series"))
        + p9.geom_line(size=0.9)
        + p9.geom_point(size=1.6)
        + p9.facet_wrap("panel", ncol=1, scales="free_y")
        + p9.labs(
            title=f"Partial dependence{label}",
            x="Feature value (grid)",
            y="Mean prediction / interval width",
            color="",
        )
        + _theme(p9, height=5.5)
    )


def plot_ale(result, feature=None):
    """Accumulated local effects curve with a zero line.

    ``result`` is the DataFrame from :func:`kogumo.ale`. Points
    are sized by rows per bin, so thin bins that deserve less
    trust look like it.
    """
    p9 = _plotnine()
    frame = _require_columns(
        result, ["bin_center", "effect", "n"], "plot_ale")
    label = f" of {feature}" if feature else ""
    return (
        p9.ggplot(frame, p9.aes(x="bin_center", y="effect"))
        + p9.geom_hline(yintercept=0, color="#666666", size=0.4)
        + p9.geom_line(size=0.9, color="#2c7fb8")
        + p9.geom_point(p9.aes(size="n"), color="#2c7fb8")
        + p9.labs(
            title=f"Accumulated local effects{label}",
            x="Feature value (bin center)",
            y="Effect on predicted median",
            size="Rows per bin",
        )
        + _theme(p9)
    )


def plot_calibration(report):
    """Coverage by group against nominal, and PIT deciles.

    ``report`` is a :class:`kogumo.CalibrationReport`. Top panel:
    P10-P90 coverage per predicted-median group against the
    nominal 0.8 line, the check that catches one regime
    undercovering while the aggregate looks fine. Bottom panel:
    PIT decile proportions against the uniform 0.1 line; U shape
    means intervals too narrow, a middle hump too wide, a slope
    means bias.
    """
    p9 = _plotnine()
    by_group = getattr(report, "by_group", None)
    pit = getattr(report, "pit_deciles", None)
    if by_group is None or pit is None:
        raise TypeError(
            "plot_calibration needs a CalibrationReport from "
            "kogumo.calibration_report, with by_group and "
            "pit_deciles frames."
        )
    _require_columns(by_group, ["group", "coverage"],
                     "plot_calibration by_group")
    _require_columns(pit, ["decile", "count", "expected"],
                     "plot_calibration pit_deciles")
    coverage = pd.DataFrame({
        "x": by_group["group"].astype(float),
        "value": by_group["coverage"],
        "panel": "P10-P90 coverage by predicted-median group",
    })
    total = pit["count"].sum()
    pit_frame = pd.DataFrame({
        "x": pit["decile"].astype(float),
        "value": pit["count"] / total if total else pit["count"],
        "panel": "PIT deciles (uniform = calibrated)",
    })
    long = pd.concat([coverage, pit_frame], ignore_index=True)
    long["panel"] = pd.Categorical(
        long["panel"],
        categories=["P10-P90 coverage by predicted-median group",
                    "PIT deciles (uniform = calibrated)"],
        ordered=True)
    nominal = pd.DataFrame({
        "panel": pd.Categorical(
            ["P10-P90 coverage by predicted-median group",
             "PIT deciles (uniform = calibrated)"],
            categories=["P10-P90 coverage by predicted-median group",
                        "PIT deciles (uniform = calibrated)"],
            ordered=True),
        "yintercept": [0.8, 0.1],
    })
    return (
        p9.ggplot(long, p9.aes(x="x", y="value"))
        + p9.geom_col(data=long[long["panel"].astype(str).str.startswith("PIT")],
                      fill="#2c7fb8", width=0.7)
        + p9.geom_line(
            data=long[long["panel"].astype(str).str.startswith("P10")],
            color="#2c7fb8", size=0.9)
        + p9.geom_point(
            data=long[long["panel"].astype(str).str.startswith("P10")],
            color="#2c7fb8", size=2)
        + p9.geom_hline(data=nominal,
                        mapping=p9.aes(yintercept="yintercept"),
                        color="#c0392b", linetype="dashed", size=0.6)
        + p9.facet_wrap("panel", ncol=1, scales="free")
        + p9.labs(
            title="Calibration report",
            x="Group / PIT decile",
            y="Coverage / proportion",
        )
        + _theme(p9, height=5.5)
    )


def plot_explanation(result):
    """Diverging bars of occlusion contributions for one row.

    ``result`` is the DataFrame from
    :func:`kogumo.explain_prediction`. Positive bars pull the
    predicted median up relative to the reference value,
    negative bars pull it down. Occlusion contributions need not
    sum to anything; this is not Shapley attribution.
    """
    p9 = _plotnine()
    frame = _require_columns(
        result, ["feature", "contribution"], "plot_explanation").copy()
    order = (
        frame.reindex(frame["contribution"].abs()
                      .sort_values(ascending=True).index)["feature"]
        .tolist()
    )
    frame["feature"] = pd.Categorical(
        frame["feature"], categories=order, ordered=True)
    frame["direction"] = np.where(
        frame["contribution"] >= 0, "pulls median up",
        "pulls median down")
    return (
        p9.ggplot(frame, p9.aes(x="feature", y="contribution",
                                fill="direction"))
        + p9.geom_col(width=0.7)
        + p9.geom_hline(yintercept=0, color="#666666", size=0.4)
        + p9.coord_flip()
        + p9.scale_fill_manual(
            values={"pulls median up": "#2c7fb8",
                    "pulls median down": "#c0392b"})
        + p9.labs(
            title="Occlusion explanation for one prediction",
            x="Feature",
            y="Contribution to predicted median",
            fill="",
        )
        + _theme(p9, height=max(3.5, 0.55 * len(order) + 1.5))
    )


def plot_context_influence(result):
    """Bars of leave-one-block-out context influence.

    ``result`` is the DataFrame from
    :func:`kogumo.context_influence`. Bars show the mean absolute
    median shift when a context block is removed, points the
    maximum shift across query rows. Influence is sensitivity,
    not causation.
    """
    p9 = _plotnine()
    frame = _require_columns(
        result, ["block", "mean_abs_shift", "max_abs_shift"],
        "plot_context_influence").copy()
    frame = frame.sort_values("mean_abs_shift", ascending=True)
    frame["block"] = pd.Categorical(
        frame["block"].astype(str),
        categories=frame["block"].astype(str).tolist(), ordered=True)
    return (
        p9.ggplot(frame, p9.aes(x="block", y="mean_abs_shift"))
        + p9.geom_col(fill="#2c7fb8", width=0.7)
        + p9.geom_point(p9.aes(y="max_abs_shift"), color="#c0392b",
                        size=2)
        + p9.coord_flip()
        + p9.labs(
            title="Context influence by block",
            subtitle="Bars: mean absolute median shift. "
                     "Points: maximum shift.",
            x="Context block (left out)",
            y="Absolute shift in predicted median",
        )
        + _theme(p9, height=max(3.5, 0.5 * len(frame) + 1.5))
    )


def plot_classification_calibration(reliability):
    """Reliability diagram from ``kogumo.reliability_table``.

    Observed frequency against mean predicted probability per bin,
    one line per class plus the top-label line, against the diagonal.
    Points below the diagonal are overconfident bins. The frame is
    the source of truth; this is a view of it.
    """
    p9 = _plotnine()
    frame = _require_columns(
        reliability,
        ["class", "mean_predicted", "observed_frequency", "count"],
        "plot_classification_calibration").copy()
    frame["class"] = frame["class"].astype(str)
    diagonal = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    return (
        p9.ggplot(frame, p9.aes(x="mean_predicted",
                                y="observed_frequency",
                                color="class", group="class"))
        + p9.geom_line(data=diagonal,
                       mapping=p9.aes(x="x", y="y"),
                       color="#666666", linetype="dashed", size=0.5,
                       inherit_aes=False)
        + p9.geom_line(size=0.8)
        + p9.geom_point(p9.aes(size="count"), alpha=0.7)
        + p9.coord_fixed(xlim=(0, 1), ylim=(0, 1))
        + p9.labs(
            title="Classification calibration (reliability)",
            x="Mean predicted probability",
            y="Observed frequency",
            color="Class",
            size="Rows in bin",
        )
        + _theme(p9)
    )
