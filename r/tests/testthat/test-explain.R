# Explainability tools. Same weights skip pattern as the other
# model tests: model-backed tests need real checkpoints, pointed
# at by KOGUMO_WEIGHTS_DIR. Simulated data with a known strong
# driver (x1), a weak driver (x2), and pure noise (x3), n = 300
# context rows, 2 estimators, so the suite stays fast. Calibration
# and adapter error-path tests need no weights.

.explain_cache <- new.env(parent = emptyenv())

.explain_fixture <- function() {
  skip_if_not_installed("torch")
  skip_if_no_torch_backend()
  skip_if_not_installed("safetensors")
  weights_dir <- Sys.getenv("KOGUMO_WEIGHTS_DIR")
  skip_if(weights_dir == "", "KOGUMO_WEIGHTS_DIR not set")
  path <- file.path(weights_dir, "zepto.safetensors")
  skip_if_not(file.exists(path))
  if (is.null(.explain_cache$fit)) {
    set.seed(20261224)
    n <- 300
    train <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n))
    train$y <- 3 * train$x1 + 0.5 * train$x2 + rnorm(n, sd = 0.5)
    set.seed(20261225)
    query <- data.frame(x1 = rnorm(100), x2 = rnorm(100),
                        x3 = rnorm(100))
    query$y <- 3 * query$x1 + 0.5 * query$x2 + rnorm(100, sd = 0.5)
    .explain_cache$train <- train
    .explain_cache$query <- query
    .explain_cache$fit <- kogumo_use(
      y ~ ., data = train, tier = "zepto", num_estimators = 2L,
      weights_path = path, seed = 42L)
  }
  .explain_cache
}

test_that("importance ranks the strong driver first, both scopes", {
  fx <- .explain_fixture()
  imp <- kogumo_importance(fx$fit, data = fx$query, scope = "both",
                           n_repeats = 3, seed = 7L)
  expect_s3_class(imp, "kogumo_importance")
  expect_identical(
    names(imp),
    c("feature", "scope", "rmse_increase", "rmse_increase_std",
      "pinball_increase", "pinball_increase_std"))
  expect_equal(nrow(imp), 6L)
  query_rows <- imp[imp$scope == "query", ]
  expect_identical(query_rows$feature[1], "x1")
  expect_gt(query_rows$rmse_increase[1], 0)
  context_rows <- imp[imp$scope == "context", ]
  expect_true(all(is.finite(context_rows$rmse_increase)))
  expect_true(all(is.finite(context_rows$pinball_increase)))
  expect_output(print(imp), "permutation importance")
})

test_that("pdp sweeps the strong driver upward", {
  fx <- .explain_fixture()
  pdp <- kogumo_pdp(fx$fit, data = fx$query[1:60, ],
                    feature = "x1", grid_size = 10)
  expect_identical(names(pdp),
                   c("grid", "pred_median", "pred_mean",
                     "interval_width"))
  expect_equal(nrow(pdp), 10L)
  expect_true(all(diff(pdp$grid) > 0))
  expect_gt(pdp$pred_median[nrow(pdp)], pdp$pred_median[1])
  expect_true(all(pdp$interval_width > 0))
  by_index <- kogumo_pdp(fx$fit, data = fx$query[1:60, ],
                         feature = 1, grid_size = 10)
  expect_equal(by_index$pred_median, pdp$pred_median)
})

test_that("ale effect rises across bins for the strong driver", {
  fx <- .explain_fixture()
  ale <- kogumo_ale(fx$fit, data = fx$query, feature = "x1",
                    n_bins = 10)
  expect_identical(names(ale), c("bin_center", "effect", "n"))
  expect_equal(sum(ale$n), nrow(fx$query))
  expect_gt(ale$effect[nrow(ale)], ale$effect[1])
  weighted_mean <- sum(ale$effect * ale$n) / sum(ale$n)
  expect_equal(weighted_mean, 0, tolerance = 1e-8)
})

test_that("explain ranks the strong driver first for one row", {
  fx <- .explain_fixture()
  row <- data.frame(x1 = 2, x2 = 0, x3 = 0)
  explanation <- kogumo_explain(fx$fit, new_data = row)
  expect_s3_class(explanation, "kogumo_explanation")
  expect_identical(
    names(explanation),
    c("feature", "value", "reference", "contribution",
      "interval_width_change"))
  expect_equal(nrow(explanation), 3L)
  expect_identical(explanation$feature[1], "x1")
  expect_gt(explanation$contribution[1], 0)
  expect_true(is.finite(attr(explanation, "baseline_median")))
  expect_output(print(explanation), "predicted median")
  expect_warning(kogumo_explain(fx$fit, new_data = fx$query[1:2, ]),
                 "one row")
})

test_that("context influence shifts are finite", {
  fx <- .explain_fixture()
  influence <- kogumo_context_influence(
    fx$fit, new_data = fx$query[1:8, ], n_blocks = 5, seed = 7L)
  expect_s3_class(influence, "kogumo_context_influence")
  expect_identical(names(influence),
                   c("block", "block_size", "mean_abs_shift",
                     "max_abs_shift"))
  expect_equal(nrow(influence), 5L)
  expect_equal(sum(influence$block_size), 300L)
  expect_true(all(is.finite(influence$mean_abs_shift)))
  expect_true(all(is.finite(influence$max_abs_shift)))
  expect_output(print(influence), "context influence")
})

test_that("nearest context returns k ranked rows per query", {
  fx <- .explain_fixture()
  nearest <- kogumo_nearest_context(fx$fit,
                                    new_data = fx$query[1:3, ],
                                    k = 5)
  expect_identical(names(nearest),
                   c("query_row", "rank", "context_row",
                     "distance", "y_context"))
  expect_equal(nrow(nearest), 15L)
  for (i in 1:3) {
    rows <- nearest[nearest$query_row == i, ]
    expect_identical(rows$rank, 1:5)
    expect_true(all(diff(rows$distance) >= 0))
    expect_true(all(rows$context_row >= 1 &
                      rows$context_row <= 300))
  }
})

test_that("calibration recovers nominal coverage on synthetic data", {
  set.seed(20261224)
  n <- 2000
  mu <- rnorm(n, mean = 10, sd = 3)
  y <- mu + rnorm(n)
  quantiles <- mu + outer(rep(1, n), qnorm((1:99) / 100))
  colnames(quantiles) <- sprintf("q%03d", 1:99)
  cal <- kogumo_calibration(y, quantiles, n_groups = 10)
  expect_s3_class(cal, "kogumo_calibration")
  expect_equal(cal$coverage, 0.8, tolerance = 0.04)
  expect_equal(cal$median_bias, 0, tolerance = 0.1)
  expect_equal(cal$pit_mean, 0.5, tolerance = 0.03)
  expect_equal(sum(cal$pit_deciles$n), n)
  expect_equal(nrow(cal$pit_deciles), 10L)
  expect_equal(sum(cal$by_group$n), n)
  expect_identical(cal$pinball$level, c(0.1, 0.25, 0.5, 0.75, 0.9))
  expect_true(all(cal$pinball$pinball > 0))
  expect_output(print(cal), "coverage")
})

test_that("adapters error informatively when the package is absent", {
  fake <- structure(list(feature_names = c("x1", "x2")),
                    class = "kogumo_fit")
  data <- data.frame(x1 = 1, x2 = 2, y = 3)
  if (requireNamespace("DALEX", quietly = TRUE)) {
    skip("DALEX installed; error path not exercised")
  } else {
    expect_error(kogumo_dalex(fake, data), "DALEX")
    expect_error(kogumo_dalex(fake, data), "install.packages")
  }
  if (requireNamespace("iml", quietly = TRUE)) {
    skip("iml installed; error path not exercised")
  } else {
    expect_error(kogumo_iml(fake, data), "iml")
    expect_error(kogumo_iml(fake, data), "install.packages")
  }
})
