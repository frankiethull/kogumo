# SPDX-License-Identifier: Apache-2.0
# ggplot2 plot methods on fake explainability result frames.

fake_importance <- function() {
  frame <- data.frame(
    feature = rep(c("driver", "weak", "noise"), 2),
    scope = rep(c("query", "context"), each = 3),
    rmse_increase = c(3.61, 0.20, 0.005, 0.90, 0.08, 0.002),
    rmse_increase_std = c(0.25, 0.05, 0.01, 0.12, 0.03, 0.008),
    pinball_increase = 0, pinball_increase_std = 0)
  class(frame) <- c("kogumo_importance", "data.frame")
  frame
}

test_that("plot methods build ggplots for every result class", {
  skip_if_not_installed("ggplot2")
  grid <- seq(-2, 2, length.out = 10)
  pdp <- data.frame(grid = grid, pred_median = 3 * grid,
                    pred_mean = 3 * grid + 0.1,
                    interval_width = 1.2 + 0.3 * abs(grid))
  class(pdp) <- c("kogumo_pdp", "data.frame")
  attr(pdp, "feature") <- "driver"
  ale <- data.frame(bin_center = grid, effect = 3 * grid,
                    n = c(20, 35, 50, 80, 100, 100, 80, 50, 35, 20))
  class(ale) <- c("kogumo_ale", "data.frame")
  attr(ale, "feature") <- "driver"
  cal <- structure(
    list(by_group = data.frame(
           group = 0:4, n = 30,
           coverage = c(0.83, 0.80, 0.77, 0.81, 0.79),
           median_bias = 0, mean_width = 1.5),
         pit_deciles = data.frame(
           decile = 1:10,
           n = c(14, 16, 15, 17, 14, 15, 16, 14, 15, 14),
           proportion = c(14, 16, 15, 17, 14, 15, 16, 14, 15, 14) / 150)),
    class = "kogumo_calibration")
  explanation <- data.frame(
    feature = c("driver", "weak", "noise"),
    value = c(2.1, 0.4, -0.3), reference = 0,
    contribution = c(6.2, 0.2, -0.01), interval_width_change = 0)
  class(explanation) <- c("kogumo_explanation", "data.frame")
  influence <- data.frame(
    block = 0:4, block_size = 60,
    mean_abs_shift = c(0.42, 0.18, 0.09, 0.05, 0.02),
    max_abs_shift = c(1.1, 0.5, 0.3, 0.15, 0.06))
  class(influence) <- c("kogumo_context_influence", "data.frame")

  plots <- list(plot(fake_importance()), plot(pdp), plot(ale),
                plot(cal), plot(explanation), plot(influence))
  for (p in plots) {
    expect_true(inherits(p, "ggplot"))
    expect_no_error(ggplot2::ggplot_build(p))
  }
  expect_length(plots[[1]]$layers, 3)
  expect_length(plots[[4]]$layers, 4)
})

test_that("importance plot renders to a non-empty PNG", {
  skip_if_not_installed("ggplot2")
  path <- tempfile(fileext = ".png")
  ggplot2::ggsave(path, plot(fake_importance()),
                  width = 7, height = 4.5, dpi = 100)
  expect_true(file.exists(path) && file.size(path) > 0)
})
