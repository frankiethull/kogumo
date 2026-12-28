# Vendored hgb.cpp core: unit tests, cross-language parity fixture,
# and kogumo_boost(residual = "hgb") integration. The unit and
# parity tests need no weights; the integration test follows the
# KOGUMO_WEIGHTS_DIR skip pattern of the other model tests.

.hgb_signal <- function(n = 2000, seed = 0) {
  set.seed(seed)
  x <- matrix(rnorm(n * 5), n, 5)
  y <- (x[, 1] > 0) * 3 + x[, 2] * 2 + rnorm(n, sd = 0.3)
  list(x = x, y = y)
}

test_that("kogumo_hgb learns signal with Python-matching defaults", {
  dat <- .hgb_signal()
  fit <- kogumo_hgb(dat$x, dat$y)
  expect_s3_class(fit, "kogumo_hgb")
  expect_identical(fit$n_trees, 200L)
  pred <- predict(fit, new_data = dat$x)
  expect_length(pred, length(dat$y))
  expect_true(sqrt(mean((pred - dat$y)^2)) < 0.35 * sd(dat$y))
  # Defaults mirror Python HGBRegressor: 200 / 0.06 / 31 / 20 / 255.
  expect_identical(
    fit$params, c(200, 0.06, 31, 20, 0, 255, 0, 0.1, 10, 7, 0))
  out <- capture.output(print(fit))
  expect_match(out, "200 trees")
})

test_that("kogumo_hgb handles constant, NA, Inf, and tiny data", {
  dat <- .hgb_signal(500)
  x <- dat$x
  x[, 3] <- 1.5
  x[, 4] <- NA_real_
  x[seq(1, 500, by = 17), 2] <- Inf
  fit <- kogumo_hgb(x, dat$y, max_iter = 50)
  expect_true(all(is.finite(predict(fit, new_data = x))))

  tiny <- kogumo_hgb(x[1:3, ], dat$y[1:3])
  expect_true(all(is.finite(predict(tiny, new_data = x[1:3, ]))))
  one <- kogumo_hgb(x[1, , drop = FALSE], dat$y[1])
  expect_equal(predict(one, new_data = x[1, , drop = FALSE]),
               dat$y[1])
})

test_that("kogumo_hgb is deterministic and saveRDS-safe", {
  dat <- .hgb_signal(800)
  first <- predict(kogumo_hgb(dat$x, dat$y, early_stopping = TRUE),
                   new_data = dat$x)
  second <- predict(kogumo_hgb(dat$x, dat$y, early_stopping = TRUE),
                    new_data = dat$x)
  expect_identical(first, second)

  fit <- kogumo_hgb(dat$x, dat$y, max_iter = 30)
  path <- tempfile(fileext = ".rds")
  saveRDS(fit, path)
  restored <- readRDS(path)
  expect_identical(predict(restored, new_data = dat$x),
                   predict(fit, new_data = dat$x))
})

test_that("kogumo_hgb rejects bad inputs", {
  dat <- .hgb_signal(100)
  bad_y <- dat$y
  bad_y[1] <- NA
  expect_error(kogumo_hgb(dat$x, bad_y), "finite")
  fit <- kogumo_hgb(dat$x, dat$y, max_iter = 5)
  expect_error(predict(fit, new_data = dat$x[, 1:3]), "features")
  expect_error(predict(fit), "new_data is required")
})

test_that("hgb predictions match the Python parity fixture", {
  # Shared fixture with the Python package: identical data and
  # defaults must give identical predictions from the one C++ core.
  read_fixture <- function(name) {
    as.matrix(utils::read.csv(
      testthat::test_path("fixtures", name), header = FALSE))
  }
  x <- read_fixture("hgb_fixture_x.csv")
  y <- as.numeric(read_fixture("hgb_fixture_y.csv"))
  expected <- as.numeric(read_fixture("hgb_fixture_pred.csv"))
  pred <- predict(kogumo_hgb(x, y), new_data = x)
  expect_lt(max(abs(pred - expected)), 1e-9)
})

test_that("kogumo_boost residual hgb integrates behind the gate", {
  skip_if_not_installed("torch")
  skip_if_no_torch_backend()
  skip_if_not_installed("safetensors")
  weights_dir <- Sys.getenv("KOGUMO_WEIGHTS_DIR")
  skip_if(weights_dir == "", "KOGUMO_WEIGHTS_DIR not set")
  zepto <- file.path(weights_dir, "zepto.safetensors")
  skip_if_not(file.exists(zepto))

  set.seed(11)
  n <- 300
  train <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n))
  train$y <- 2 * train$x1 + 2 * (train$x2 > 0) + rnorm(n, sd = 0.3)
  fit <- kogumo_use(y ~ ., data = train, tier = "zepto",
                    num_estimators = 1L, weights_path = zepto,
                    seed = 42L)
  boosted <- kogumo_boost(fit, folds = 3, seed = 7L,
                          residual = "hgb")
  expect_s3_class(boosted, "kogumo_boost")
  expect_identical(boosted$residual, "hgb")
  expect_true(is.finite(boosted$resid_corr))
  if (boosted$active) {
    expect_s3_class(boosted$residual_fit, "kogumo_hgb")
    expect_true(boosted$oof_rmse <= boosted$base_oof_rmse)
  }
  pred <- predict(boosted, new_data = train[1:10, ],
                  type = "median")
  expect_length(pred, 10L)
  expect_true(all(is.finite(pred)))

  # Fixed shrinkage mirrors Python and cannot override the gate.
  fixed <- kogumo_boost(fit, folds = 3, seed = 7L,
                        residual = "hgb", shrinkage = 0.5)
  expect_true(!fixed$active || fixed$shrinkage == 0.5)
  expect_error(
    kogumo_boost(fit, residual = "hgb", shrinkage = 2),
    "shrinkage")
})
