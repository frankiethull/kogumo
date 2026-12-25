# SPDX-License-Identifier: Apache-2.0
# ggplot2 plots for kogumo explainability results.
#
# The explainability tools return tidy frames; these plot methods
# are the visualization layer on top. Every method returns a
# ggplot object the caller can theme, facet, or save. Nothing here
# recomputes anything: the frame stays the source of truth.
#
# ggplot2 is optional (Suggests only) and is called with ::
# qualified names behind a requireNamespace guard, so kogumo
# loads and every non-plot function works without it.
#
# Encodings mirror the Python package's plotnine functions, so the
# same result reads the same way in both languages.

.kogumo_require_ggplot2 <- function() {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("kogumo plots need the optional ggplot2 package. ",
         "Install it with install.packages(\"ggplot2\"). ",
         "The explainability result frames themselves need ",
         "no extra packages.")
  }
  invisible(TRUE)
}

.kogumo_plot_theme <- function() {
  ggplot2::theme_minimal() +
    ggplot2::theme(plot.title = ggplot2::element_text(face = "bold"))
}

#' Plot kogumo explainability results
#'
#' `plot()` methods for the explainability result classes, built
#' on ggplot2 (optional, in `Suggests`). Each returns a ggplot
#' object; the result frame remains the source of truth and the
#' plot is only a view of it. Encodings mirror the Python
#' package's plotnine functions.
#'
#' Importance, context influence, and occlusion contributions are
#' horizontal sorted bars (error bars show the standard deviation
#' across permutation repeats; query and context scopes sit side
#' by side per feature). Partial dependence shows the mean
#' predicted median and mean in one panel and the mean q090-q010
#' interval width in a second panel, rather than a ribbon,
#' because the result carries width, not bounds. ALE points are
#' sized by rows per bin. Calibration shows P10-P90 coverage by
#' predicted-median group against the nominal 0.8 line and PIT
#' decile proportions against the uniform 0.1 line. Occlusion
#' contributions are diverging bars and need not sum to anything;
#' context influence is sensitivity, not causation.
#'
#' @param x A kogumo explainability result: `kogumo_importance`,
#'   `kogumo_pdp`, `kogumo_ale`, `kogumo_context_influence`,
#'   `kogumo_explanation`, or `kogumo_calibration`.
#' @param ... Unused.
#' @return A ggplot object.
#' @name kogumo_plots
NULL

#' @rdname kogumo_plots
#' @export
plot.kogumo_importance <- function(x, ...) {
  .kogumo_require_ggplot2()
  frame <- as.data.frame(x)
  totals <- tapply(frame$rmse_increase, frame$feature, max)
  order <- names(sort(totals))
  frame$feature <- factor(frame$feature, levels = order)
  frame$ymin <- frame$rmse_increase - frame$rmse_increase_std
  frame$ymax <- frame$rmse_increase + frame$rmse_increase_std
  both <- length(unique(frame$scope)) > 1L
  plot <- ggplot2::ggplot(
    frame,
    ggplot2::aes(x = .data$feature, y = .data$rmse_increase,
                 fill = if (both) .data$scope else NULL)) +
    ggplot2::geom_col(
      position = if (both) "dodge" else "identity", width = 0.7) +
    ggplot2::geom_errorbar(
      ggplot2::aes(ymin = .data$ymin, ymax = .data$ymax,
                   group = if (both) .data$scope else NULL),
      position = if (both) {
        ggplot2::position_dodge(width = 0.7)
      } else {
        "identity"
      },
      width = 0.25) +
    ggplot2::geom_hline(yintercept = 0, color = "#666666",
                        linewidth = 0.4) +
    ggplot2::coord_flip() +
    ggplot2::labs(title = "Permutation importance",
                  x = "Feature",
                  y = "RMSE increase when permuted",
                  fill = "Scope") +
    .kogumo_plot_theme()
  plot
}

#' @rdname kogumo_plots
#' @export
plot.kogumo_pdp <- function(x, ...) {
  .kogumo_require_ggplot2()
  frame <- as.data.frame(x)
  feature <- attr(x, "feature")
  prediction <- rbind(
    data.frame(grid = frame$grid, series = "predicted median",
               value = frame$pred_median, panel = "Prediction"),
    data.frame(grid = frame$grid, series = "predicted mean",
               value = frame$pred_mean, panel = "Prediction"))
  width <- data.frame(
    grid = frame$grid, series = "interval width (q90 - q10)",
    value = frame$interval_width, panel = "Interval width")
  long <- rbind(prediction, width)
  long$panel <- factor(long$panel,
                       levels = c("Prediction", "Interval width"))
  ggplot2::ggplot(long, ggplot2::aes(x = .data$grid,
                                     y = .data$value,
                                     color = .data$series)) +
    ggplot2::geom_line(linewidth = 0.9) +
    ggplot2::geom_point(size = 1.6) +
    ggplot2::facet_wrap(~panel, ncol = 1, scales = "free_y") +
    ggplot2::labs(
      title = if (!is.null(feature)) {
        sprintf("Partial dependence of %s", feature)
      } else {
        "Partial dependence"
      },
      x = "Feature value (grid)",
      y = "Mean prediction / interval width",
      color = "") +
    .kogumo_plot_theme()
}

#' @rdname kogumo_plots
#' @export
plot.kogumo_ale <- function(x, ...) {
  .kogumo_require_ggplot2()
  frame <- as.data.frame(x)
  feature <- attr(x, "feature")
  ggplot2::ggplot(frame, ggplot2::aes(x = .data$bin_center,
                                      y = .data$effect)) +
    ggplot2::geom_hline(yintercept = 0, color = "#666666",
                        linewidth = 0.4) +
    ggplot2::geom_line(linewidth = 0.9, color = "#2c7fb8") +
    ggplot2::geom_point(ggplot2::aes(size = .data$n),
                        color = "#2c7fb8") +
    ggplot2::labs(
      title = if (!is.null(feature)) {
        sprintf("Accumulated local effects of %s", feature)
      } else {
        "Accumulated local effects"
      },
      x = "Feature value (bin center)",
      y = "Effect on predicted median",
      size = "Rows per bin") +
    .kogumo_plot_theme()
}

#' @rdname kogumo_plots
#' @export
plot.kogumo_context_influence <- function(x, ...) {
  .kogumo_require_ggplot2()
  frame <- as.data.frame(x)
  frame <- frame[order(frame$mean_abs_shift), ]
  frame$block <- factor(as.character(frame$block),
                        levels = as.character(frame$block))
  ggplot2::ggplot(frame, ggplot2::aes(x = .data$block,
                                      y = .data$mean_abs_shift)) +
    ggplot2::geom_col(fill = "#2c7fb8", width = 0.7) +
    ggplot2::geom_point(ggplot2::aes(y = .data$max_abs_shift),
                        color = "#c0392b", size = 2) +
    ggplot2::coord_flip() +
    ggplot2::labs(
      title = "Context influence by block",
      subtitle = paste("Bars: mean absolute median shift.",
                       "Points: maximum shift."),
      x = "Context block (left out)",
      y = "Absolute shift in predicted median") +
    .kogumo_plot_theme()
}

#' @rdname kogumo_plots
#' @export
plot.kogumo_explanation <- function(x, ...) {
  .kogumo_require_ggplot2()
  frame <- as.data.frame(x)
  order <- frame$feature[order(abs(frame$contribution))]
  frame$feature <- factor(frame$feature, levels = order)
  frame$direction <- ifelse(frame$contribution >= 0,
                            "pulls median up", "pulls median down")
  ggplot2::ggplot(frame, ggplot2::aes(x = .data$feature,
                                      y = .data$contribution,
                                      fill = .data$direction)) +
    ggplot2::geom_col(width = 0.7) +
    ggplot2::geom_hline(yintercept = 0, color = "#666666",
                        linewidth = 0.4) +
    ggplot2::coord_flip() +
    ggplot2::scale_fill_manual(
      values = c("pulls median up" = "#2c7fb8",
                 "pulls median down" = "#c0392b")) +
    ggplot2::labs(title = "Occlusion explanation for one prediction",
                  x = "Feature",
                  y = "Contribution to predicted median",
                  fill = "") +
    .kogumo_plot_theme()
}

#' @rdname kogumo_plots
#' @export
plot.kogumo_calibration <- function(x, ...) {
  .kogumo_require_ggplot2()
  coverage <- data.frame(
    x = as.numeric(x$by_group$group),
    value = x$by_group$coverage,
    panel = "P10-P90 coverage by predicted-median group")
  pit <- data.frame(
    x = as.numeric(x$pit_deciles$decile),
    value = x$pit_deciles$proportion,
    panel = "PIT deciles (uniform = calibrated)")
  long <- rbind(coverage, pit)
  panels <- c("P10-P90 coverage by predicted-median group",
              "PIT deciles (uniform = calibrated)")
  long$panel <- factor(long$panel, levels = panels)
  nominal <- data.frame(panel = factor(panels, levels = panels),
                        yintercept = c(0.8, 0.1))
  ggplot2::ggplot(long, ggplot2::aes(x = .data$x,
                                     y = .data$value)) +
    ggplot2::geom_col(
      data = long[long$panel == panels[2L], ],
      fill = "#2c7fb8", width = 0.7) +
    ggplot2::geom_line(
      data = long[long$panel == panels[1L], ],
      color = "#2c7fb8", linewidth = 0.9) +
    ggplot2::geom_point(
      data = long[long$panel == panels[1L], ],
      color = "#2c7fb8", size = 2) +
    ggplot2::geom_hline(
      data = nominal,
      mapping = ggplot2::aes(yintercept = .data$yintercept),
      color = "#c0392b", linetype = "dashed", linewidth = 0.6) +
    ggplot2::facet_wrap(~panel, ncol = 1, scales = "free") +
    ggplot2::labs(title = "Calibration report",
                  x = "Group / PIT decile",
                  y = "Coverage / proportion") +
    .kogumo_plot_theme()
}

# The .data pronoun in ggplot2 aesthetics above.
if (getRversion() >= "2.15.1") {
  utils::globalVariables(".data")
}
