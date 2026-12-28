# Readable extension interfaces. Same weights skip pattern as the
# other model tests: everything here needs real checkpoints, pointed
# at by KOGUMO_WEIGHTS_DIR, and stays tiny (n = 120, 1 estimator,
# 2 to 3 folds) so the suite stays fast.

.tidy_cache <- new.env(parent = emptyenv())

.tidy_fixture <- function() {
  skip_if_not_installed("torch")
  skip_if_no_torch_backend()
  skip_if_not_installed("safetensors")
  weights_dir <- Sys.getenv("KOGUMO_WEIGHTS_DIR")
  skip_if(weights_dir == "", "KOGUMO_WEIGHTS_DIR not set")
  zepto <- file.path(weights_dir, "zepto.safetensors")
  femto <- file.path(weights_dir, "femto.safetensors")
  skip_if_not(file.exists(zepto))
  skip_if_not(file.exists(femto))
  if (is.null(.tidy_cache$data)) {
    set.seed(11)
    n <- 120
    train <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n))
    train$y <- 2 * train$x1 - train$x2 + 0.5 * train$x1 * train$x3 +
      rnorm(n, sd = 0.4)
    .tidy_cache$data <- train
    .tidy_cache$zepto_path <- zepto
    .tidy_cache$femto_path <- femto
    .tidy_cache$fit <- kogumo_use(
      y ~ ., data = train, tier = "zepto", num_estimators = 1L,
      weights_path = zepto, seed = 42L)
    .tidy_cache$fit_femto <- kogumo_use(
      y ~ ., data = train, tier = "femto", num_estimators = 1L,
      weights_path = femto, seed = 42L)
    set.seed(12)
    cal <- data.frame(x1 = rnorm(40), x2 = rnorm(40), x3 = rnorm(40))
    cal$y <- 2 * cal$x1 - cal$x2 + 0.5 * cal$x1 * cal$x3 +
      rnorm(40, sd = 0.4)
    .tidy_cache$calibration <- cal
    .tidy_cache$test <- data.frame(x1 = rnorm(10), x2 = rnorm(10),
                                   x3 = rnorm(10))
  }
  .tidy_cache
}

test_that("kogumo_oof returns the tidy frame in original order", {
  fx <- .tidy_fixture()
  oof <- kogumo_oof(y ~ ., data = fx$data, tier = "zepto",
                    folds = 3, num_estimators = 1L,
                    weights_path = fx$zepto_path, seed = 7L)
  expect_s3_class(oof, "kogumo_oof")
  expect_identical(
    names(oof),
    c(".row", "y", ".pred", ".pred_median", ".pred_lower",
      ".pred_upper", "fold"))
  expect_equal(nrow(oof), nrow(fx$data))
  expect_identical(oof$.row, seq_len(nrow(fx$data)))
  expect_equal(oof$y, fx$data$y)
  expect_true(all(oof$fold %in% 1:3))
  expect_true(all(is.finite(oof$.pred)))
  expect_true(all(is.finite(oof$.pred_median)))
  expect_true(all(oof$.pred_lower <= oof$.pred_upper))
  out <- capture.output(print(oof))
  expect_length(out, 1L)
  expect_match(out, "out-of-fold")
  expect_match(out, "RMSE")
  expect_match(out, "coverage")
})

test_that("blocked folds are contiguous and matrix input works", {
  fx <- .tidy_fixture()
  x <- as.matrix(fx$data[, c("x1", "x2", "x3")])
  oof <- kogumo_oof(x, fx$data$y, tier = "zepto", folds = 2,
                    blocked = TRUE, num_estimators = 1L,
                    weights_path = fx$zepto_path, seed = 7L)
  expect_s3_class(oof, "kogumo_oof")
  # Contiguous: fold ids never decrease down the rows, and each
  # fold is one unbroken block.
  expect_true(all(diff(oof$fold) >= 0))
  expect_identical(oof$fold, rep(1:2, each = 60L))
  expect_true(all(is.finite(oof$.pred_median)))
})

test_that("conformal intervals contain the median and print", {
  fx <- .tidy_fixture()
  cal <- kogumo_conformal(fx$fit, calibration = fx$calibration,
                          alpha = 0.2, method = "cqr")
  expect_s3_class(cal, "kogumo_conformal")
  expect_equal(cal$n_calibration, nrow(fx$calibration))
  expect_true(is.finite(cal$correction))
  expect_true(cal$raw_cal_coverage >= 0 &&
                cal$raw_cal_coverage <= 1)
  interval <- predict(cal, new_data = fx$test, type = "interval")
  expect_identical(names(interval),
                   c(".pred", ".pred_lower", ".pred_upper"))
  expect_equal(nrow(interval), nrow(fx$test))
  expect_true(all(is.finite(interval$.pred)))
  expect_true(all(interval$.pred_lower <= interval$.pred))
  expect_true(all(interval$.pred <= interval$.pred_upper))
  expect_equal(predict(cal, new_data = fx$test, type = "median"),
               predict(fx$fit, new_data = fx$test, type = "median"))
  q <- predict(cal, new_data = fx$test, type = "quantile")
  expect_equal(dim(q), c(nrow(fx$test), 99L))
  expect_true(all(is.finite(q)))
  out <- capture.output(print(cal))
  expect_match(out, "conformal")
  expect_match(out, "alpha 0.2")
  expect_match(out, "raw calibration coverage")

  mondrian <- kogumo_conformal(fx$fit,
                               calibration = fx$calibration,
                               alpha = 0.2, method = "mondrian",
                               n_groups = 4)
  expect_equal(length(mondrian$corrections), mondrian$n_groups)
  expect_equal(length(mondrian$edges), mondrian$n_groups + 1L)
  interval_m <- predict(mondrian, new_data = fx$test,
                        type = "interval")
  expect_true(all(is.finite(interval_m$.pred_lower)))
  expect_true(all(interval_m$.pred_lower <= interval_m$.pred))
  expect_true(all(interval_m$.pred <= interval_m$.pred_upper))
})

test_that("conformal with no calibration splits stored context", {
  fx <- .tidy_fixture()
  cal <- kogumo_conformal(fx$fit, alpha = 0.2,
                          calibration_frac = 0.25, seed = 3L)
  expect_s3_class(cal, "kogumo_conformal")
  expect_equal(cal$n_calibration, 30L)
  expect_equal(nrow(cal$fit$x_context), 90L)
  interval <- predict(cal, new_data = fx$test, type = "interval")
  expect_equal(nrow(interval), nrow(fx$test))
  expect_true(all(is.finite(interval$.pred_upper)))
})

test_that("ensemble weights sum to 1 and predict is finite", {
  fx <- .tidy_fixture()
  ens <- kogumo_ensemble(
    list(zepto = fx$fit, femto = fx$fit_femto),
    folds = 2, seed = 5L)
  expect_s3_class(ens, "kogumo_ensemble")
  weights <- kogumo_weights(ens)
  expect_identical(names(weights), c("candidate", "weight", "count"))
  expect_setequal(weights$candidate, c("zepto", "femto"))
  expect_equal(sum(weights$weight), 1)
  expect_true(all(weights$weight >= 0))
  expect_named(ens$single_rmse, c("zepto", "femto"))
  expect_true(is.finite(ens$oof_rmse))
  for (type in c("numeric", "median")) {
    pred <- predict(ens, new_data = fx$test, type = type)
    expect_length(pred, nrow(fx$test))
    expect_true(all(is.finite(pred)))
  }
  q <- predict(ens, new_data = fx$test, type = "quantile")
  expect_equal(dim(q), c(nrow(fx$test), 99L))
  expect_true(all(is.finite(q)))
  out <- capture.output(print(ens))
  expect_match(paste(out, collapse = "\n"), "zepto: weight")
  expect_error(kogumo_weights(fx$fit), "kogumo_ensemble")
})

test_that("boost returns a gated object and predicts either way", {
  fx <- .tidy_fixture()
  boosted <- kogumo_boost(fx$fit, folds = 2, seed = 5L)
  expect_s3_class(boosted, "kogumo_boost")
  expect_s3_class(boosted$base, "kogumo_fit")
  expect_true(is.logical(boosted$gate$boost))
  expect_true(is.finite(boosted$resid_corr))
  expect_true(boosted$shrinkage >= 0 && boosted$shrinkage <= 1)
  expect_identical(boosted$active,
                   isTRUE(boosted$gate$boost) &&
                     boosted$shrinkage > 0)
  if (boosted$active) {
    expect_s3_class(boosted$residual_fit, "kogumo_fit")
  } else {
    expect_null(boosted$residual_fit)
  }
  for (type in c("numeric", "median")) {
    pred <- predict(boosted, new_data = fx$test, type = type)
    expect_length(pred, nrow(fx$test))
    expect_true(all(is.finite(pred)))
  }
  out <- capture.output(print(boosted))
  expect_match(out, "kogumo boost:")
  expect_error(kogumo_weights(boosted), "kogumo_ensemble")
})

test_that("estimator defaults hold OOF count equal to predict count", {
  expect_identical(formals(kogumo_oof)$num_estimators, 8)
  expect_identical(formals(kogumo_fit.default)$num_estimators, 8L)
  expect_null(formals(kogumo_boost)$oof_num_estimators)
  expect_identical(.kogumo_context_cap("zepto"), 8192L)
  expect_identical(.kogumo_context_cap("atto"), 16384L)
  expect_identical(.kogumo_context_cap("micro"), 4096L)
  expect_identical(.kogumo_context_cap("atto", 100), 100L)
  expect_error(.kogumo_context_cap("atto", 0), "context_size")
  fake <- structure(list(num_estimators = 8L), class = "kogumo_fit")
  expect_error(kogumo_boost(fake, oof_num_estimators = 0),
               "oof_num_estimators")
  expect_error(kogumo_boost(fake, oof_num_estimators = 2.5),
               "oof_num_estimators")
})

test_that("boost records inherited and opt-in OOF estimator counts", {
  fx <- .tidy_fixture()
  default <- kogumo_boost(fx$fit, folds = 2, seed = 5L,
                          residual = "hgb")
  expect_identical(default$num_estimators, fx$fit$num_estimators)
  expect_identical(default$oof_num_estimators,
                   fx$fit$num_estimators)
  reduced <- kogumo_boost(fx$fit, folds = 2, seed = 5L,
                          residual = "hgb", oof_num_estimators = 1L)
  expect_identical(reduced$oof_num_estimators, 1L)
  expect_identical(reduced$base$num_estimators,
                   fx$fit$num_estimators)
})
