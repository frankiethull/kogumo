# Classification helpers: synthetic binary/multiclass, stub backend.
# Real nano and atto checkpoint tests run only when
# KOGUMO_CLS_NANO_WEIGHTS / KOGUMO_CLS_ATTO_WEIGHTS point at cached
# local model.safetensors files; CI never downloads.

.cls_make <- function(n = 900, k = 3, seed = 0, d = 5) {
  set.seed(seed)
  centers <- matrix(rnorm(k * d, sd = 2), k, d)
  y <- sample.int(k, n, replace = TRUE)
  X <- centers[y, ] + matrix(rnorm(n * d), n, d)
  list(X = X, y = y, centers = centers)
}

.cls_stub <- function() {
  function(x, y) {
    kogumo_classifier_fit(x, y, backend = kogumo_stub_backend())
  }
}

test_that("classifier shapes for binary, 3, and 10 classes", {
  for (k in c(2, 3, 10)) {
    dat <- .cls_make(k = k, seed = k)
    fit <- .cls_stub()(dat$X, dat$y)
    proba <- predict(fit, dat$X, type = "prob")
    expect_identical(dim(proba), c(900L, as.integer(k)))
    expect_true(all(abs(rowSums(proba) - 1) < 1e-9))
    topk <- kogumo_predict_topk(fit, dat$X, k = 2)
    expect_identical(dim(topk$labels), c(900L, 2L))
    expect_true(all(topk$probabilities[, 1] >=
                      topk$probabilities[, 2]))
  }
})

test_that("string labels, threshold, and class cap", {
  dat <- .cls_make(k = 2, seed = 2)
  labels <- ifelse(dat$y == 2, "yes", "no")
  fit <- kogumo_classifier_fit(dat$X, labels,
                               backend = kogumo_stub_backend(),
                               threshold = 0.9)
  expect_identical(fit$classes, c("no", "yes"))
  expect_true(all(predict(fit, dat$X, type = "class") %in%
                    c("no", "yes")))
  expect_error(
    kogumo_classifier_fit(matrix(rnorm(330), 110, 3),
                          rep(1:11, 10),
                          backend = kogumo_stub_backend()),
    "2 to 10")
  expect_error(kogumo_classifier_fit(dat$X, dat$y, tier = "micro"),
               "classification tiers are")
})

test_that("classification HF repos and published tiers", {
  expect_identical(
    kogumo_config("nano")$hf_classification_repo,
    "Nanite-Labs/nanites-kogumo-nano-tabular-classification")
  expect_identical(
    kogumo_config("atto")$hf_classification_repo,
    "Nanite-Labs/nanites-kogumo-atto-tabular-classification")
  expect_true(is.na(kogumo_config("micro")$hf_classification_repo))
  expect_true(kogumo_config("nano")$classification_published)
  expect_true(kogumo_config("atto")$classification_published)
  expect_identical(
    kogumo_config("nano")$hf_classification_revision,
    "f1d69d8a2162b9ded55a21c81706a005ace433a4")
  expect_identical(
    kogumo_config("atto")$hf_classification_revision,
    "fad75b175cde7a69b2775533055605abf9f3d50d")
  expect_error(kogumo_download_weights("micro",
                                       task = "classification"),
               "classification tiers are")
})

test_that("real nano checkpoint binary and multiclass", {
  skip_if_no_torch_backend()
  weights <- Sys.getenv("KOGUMO_CLS_NANO_WEIGHTS")
  skip_if(weights == "", "cached nano safetensors not set")
  set.seed(1)
  for (k in c(2, 5, 10)) {
    centers <- matrix(rnorm(k * 6, sd = 3), k, 6)
    y <- sample(rep(seq_len(k), 60))
    X <- centers[y, ] + matrix(rnorm(length(y) * 6, sd = 0.5),
                               ncol = 6)
    n <- k * 40
    fit <- kogumo_classifier_use(
      X[seq_len(n), , drop = FALSE], y[seq_len(n)], tier = "nano",
      weights_path = weights, num_estimators = 4, seed = 0)
    proba <- predict(fit, X[(n + 1):length(y), , drop = FALSE],
                     type = "prob")
    pred <- predict(fit, X[(n + 1):length(y), , drop = FALSE],
                    type = "class")
    expect_identical(dim(proba), c(as.integer(length(y) - n),
                                   as.integer(k)))
    expect_gt(mean(pred == y[(n + 1):length(y)]), 0.95)
    expect_lt(kogumo_classification_metrics(
      y[(n + 1):length(y)], proba)$log_loss, 0.05)
  }
})

test_that("real atto checkpoint binary and multiclass", {
  skip_if_no_torch_backend()
  weights <- Sys.getenv("KOGUMO_CLS_ATTO_WEIGHTS")
  skip_if(weights == "", "cached atto safetensors not set")
  set.seed(1)
  for (k in c(2, 5, 10)) {
    centers <- matrix(rnorm(k * 6, sd = 3), k, 6)
    y <- sample(rep(seq_len(k), 60))
    X <- centers[y, ] + matrix(rnorm(length(y) * 6, sd = 0.5),
                               ncol = 6)
    n <- k * 40
    fit <- kogumo_classifier_use(
      X[seq_len(n), , drop = FALSE], y[seq_len(n)], tier = "atto",
      weights_path = weights, num_estimators = 4, seed = 0)
    proba <- predict(fit, X[(n + 1):length(y), , drop = FALSE],
                     type = "prob")
    pred <- predict(fit, X[(n + 1):length(y), , drop = FALSE],
                    type = "class")
    expect_identical(dim(proba), c(as.integer(length(y) - n),
                                   as.integer(k)))
    expect_gt(mean(pred == y[(n + 1):length(y)]), 0.95)
    expect_lt(kogumo_classification_metrics(
      y[(n + 1):length(y)], proba)$log_loss, 0.05)
  }
})

test_that("real atto default load from seeded cache, no fetch", {
  skip_if_no_torch_backend()
  weights <- Sys.getenv("KOGUMO_CLS_ATTO_WEIGHTS")
  skip_if(weights == "", "cached atto safetensors not set")
  cache <- tempfile("kogumo-cache-")
  dir.create(file.path(cache, "kogumo"), recursive = TRUE)
  old <- Sys.getenv("R_USER_CACHE_DIR", unset = NA)
  Sys.setenv(R_USER_CACHE_DIR = cache)
  on.exit(if (is.na(old)) Sys.unsetenv("R_USER_CACHE_DIR") else
    Sys.setenv(R_USER_CACHE_DIR = old))
  dest <- file.path(tools::R_user_dir("kogumo", which = "cache"),
                    "kogumo-atto-classification.safetensors")
  dir.create(dirname(dest), recursive = TRUE, showWarnings = FALSE)
  expect_true(file.copy(weights, dest))
  # Cached file returns as-is; no download is attempted.
  expect_identical(
    as.character(kogumo_download_weights(
      "atto", task = "classification")), dest)
  expect_true(kogumo_weights_available("atto",
                                       task = "classification"))
  dat <- .cls_make(n = 200, k = 2, seed = 2)
  fit <- kogumo_classifier_use(dat$X, dat$y, tier = "atto",
                               num_estimators = 2, seed = 0)
  proba <- predict(fit, dat$X[1:20, ], type = "prob")
  expect_identical(dim(proba), c(20L, 2L))
})

test_that("real atto helpers calibration conformal boosting", {
  skip_if_no_torch_backend()
  weights <- Sys.getenv("KOGUMO_CLS_ATTO_WEIGHTS")
  skip_if(weights == "", "cached atto safetensors not set")
  dat <- .cls_make(n = 450, k = 3, seed = 1)
  fit <- kogumo_classifier_use(dat$X, dat$y, tier = "atto",
                               weights_path = weights,
                               num_estimators = 2, seed = 0)
  cal <- kogumo_calibrate_classifier(fit, dat$X, dat$y, cv = 3)
  proba <- predict(cal, dat$X[1:30, ], type = "prob")
  expect_identical(dim(proba), c(30L, 3L))
  expect_true(all(abs(rowSums(proba) - 1) < 1e-9))
  conf <- kogumo_conformal_classifier(fit, dat$X, dat$y,
                                      alpha = 0.1, cv = 3)
  sets <- kogumo_predict_sets(conf, dat$X[1:30, ])
  expect_identical(dim(sets), c(30L, 3L))
  expect_gte(min(rowSums(sets)), 1)
  boost <- kogumo_boost_classifier(fit, dat$X, dat$y, cv = 3,
                                   max_iter = 50)
  expect_true("boost" %in% names(boost$gate))
  proba <- predict(boost, dat$X[1:30, ], type = "prob")
  expect_identical(dim(proba), c(30L, 3L))
  expect_true(all(abs(rowSums(proba) - 1) < 1e-9))
})

test_that("metrics and reliability", {
  dat <- .cls_make(k = 3, seed = 1)
  fit <- .cls_stub()(dat$X, dat$y)
  proba <- predict(fit, dat$X, type = "prob")
  metrics <- kogumo_classification_metrics(dat$y, proba)
  expect_gt(metrics$log_loss, 0)
  expect_gte(metrics$ece, 0)
  expect_gt(metrics$auc_ovr, 0.9)
  table <- kogumo_reliability(dat$y, proba)
  expect_true("top" %in% table$class)
})

test_that("calibration methods binary and multiclass", {
  dat <- .cls_make(k = 3, seed = 1)
  proba <- predict(.cls_stub()(dat$X, dat$y), dat$X, type = "prob")
  for (method in c("temperature", "vector", "dirichlet", "auto")) {
    cal <- kogumo_fit_calibrator(dat$y, proba, method = method)
    calibrated <- kogumo_calibrate_proba(cal, proba)
    expect_identical(dim(calibrated), dim(proba))
    expect_true(all(abs(rowSums(calibrated) - 1) < 1e-9))
  }
  dat2 <- .cls_make(k = 2, seed = 2)
  proba2 <- predict(.cls_stub()(dat2$X, dat2$y), dat2$X,
                    type = "prob")
  for (method in c("platt", "isotonic", "auto")) {
    cal <- kogumo_fit_calibrator(dat2$y, proba2, method = method)
    expect_identical(dim(kogumo_calibrate_proba(cal, proba2)),
                     dim(proba2))
  }
})

test_that("calibrated classifier OOF improves log loss", {
  dat <- .cls_make(k = 3, seed = 1)
  fit <- .cls_stub()(dat$X, dat$y)
  cal <- kogumo_calibrate_classifier(fit, dat$X, dat$y)
  expect_lt(cal$oof_metrics$calibrated$log_loss,
            cal$oof_metrics$raw$log_loss)
  expect_identical(dim(predict(cal, dat$X, type = "prob")),
                   c(900L, 3L))
})

test_that("log-odds boosting gate passes and improves OOF", {
  for (k in c(2, 3, 10)) {
    dat <- .cls_make(k = k, seed = k)
    fit <- .cls_stub()(dat$X, dat$y)
    boost <- kogumo_boost_classifier(fit, dat$X, dat$y,
                                     max_iter = 100)
    expect_true(boost$gate$boost)
    expect_lt(boost$gate$boosted_oof_log_loss,
              boost$gate$base_oof_log_loss)
    proba <- predict(boost, dat$X, type = "prob")
    expect_identical(dim(proba), c(900L, as.integer(k)))
  }
  dat <- .cls_make(k = 2, seed = 2)
  self_boost <- kogumo_boost_classifier(
    .cls_stub()(dat$X, dat$y), dat$X, dat$y, residual = "self")
  expect_true("boost" %in% names(self_boost$gate))
  expect_identical(grepl("improves", self_boost$gate$reason),
                   self_boost$gate$boost)
})

test_that("hgb classifier binary, offset, parity fixture", {
  dat <- .cls_make(k = 2, seed = 2)
  fit <- kogumo_hgb_classifier(dat$X, dat$y, max_iter = 50)
  expect_gt(mean(predict(fit, dat$X, type = "class") == dat$y), 0.9)
  corrected <- kogumo_hgb_classifier(
    dat$X, dat$y, max_iter = 50, init_offset = rep(0, length(dat$y)))
  expect_identical(corrected$state$init, 0)
  expect_error(kogumo_hgb_classifier(dat$X, rep(1:3, length.out = 900)),
               "binary")

  read_fixture <- function(name) {
    as.matrix(utils::read.csv(
      testthat::test_path("fixtures", name), header = FALSE))
  }
  x <- read_fixture("hgb_clf_fixture_x.csv")
  y <- as.numeric(read_fixture("hgb_clf_fixture_y.csv"))
  expected <- as.numeric(read_fixture("hgb_clf_fixture_pred.csv"))
  pred <- predict(kogumo_hgb_classifier(x, y), new_data = x,
                  type = "score")
  expect_lt(max(abs(pred - expected)), 1e-9)
})

test_that("caruana ensemble classifier", {
  dat <- .cls_make(k = 3, seed = 1)
  ens <- kogumo_ensemble_classifier(
    list(stub = .cls_stub()(dat$X, dat$y),
         warm = kogumo_classifier_fit(
           dat$X, dat$y, backend = kogumo_stub_backend(2))),
    dat$X, dat$y)
  expect_equal(sum(ens$weights), 1)
  expect_identical(dim(predict(ens, dat$X, type = "prob")),
                   c(900L, 3L))
})

test_that("conformal sets cover and are nonempty", {
  dat <- .cls_make(n = 1500, k = 3, seed = 1)
  fit <- .cls_stub()(dat$X, dat$y)
  for (method in c("aps", "raps")) {
    conf <- kogumo_conformal_classifier(fit, dat$X, dat$y,
                                        alpha = 0.1, method = method)
    sets <- kogumo_predict_sets(conf, dat$X)
    coverage <- mean(sets[cbind(seq_along(dat$y), dat$y)])
    expect_gte(coverage, 0.85)
    expect_gte(min(rowSums(sets)), 1)
    labels <- kogumo_predict_sets(conf, dat$X[1:5, ], labels = TRUE)
    expect_true(all(lengths(labels) >= 1))
  }
})

test_that("threshold, cost, decision curve, imbalance", {
  dat <- .cls_make(k = 2, seed = 2)
  proba <- predict(.cls_stub()(dat$X, dat$y), dat$X, type = "prob")
  for (criterion in c("youden", "f1", "cost")) {
    result <- kogumo_threshold_tune(dat$y, proba,
                                    criterion = criterion,
                                    cost_fn = 5)
    expect_gte(result$threshold, 0)
    expect_lte(result$threshold, 1)
    expect_identical(result$tp + result$fn,
                     as.integer(sum(dat$y == 2)))
  }
  curve <- kogumo_decision_curve(dat$y, proba)
  expect_true(all(c("threshold", "net_benefit", "treat_all",
                    "treat_none") %in% names(curve)))
  decisions <- kogumo_expected_cost_predict(
    proba, matrix(c(0, 5, 1, 0), 2, 2))
  expect_true(all(decisions %in% 1:2))

  y <- c(rep(1, 90), rep(2, 10))
  weights <- kogumo_class_weights(y)
  expect_gt(weights[2], weights[1])
  corrected <- kogumo_prior_correction(
    matrix(rep(c(0.9, 0.1), 5), 5, 2, byrow = TRUE),
    c(0.9, 0.1), c(0.5, 0.5))
  expect_true(all(abs(corrected - 0.5) < 1e-9))
  idx <- kogumo_balanced_context(y)
  expect_identical(tabulate(y[idx]), c(10L, 10L))
})

test_that("explainability frames", {
  dat <- .cls_make(k = 3, seed = 1)
  fit <- .cls_stub()(dat$X, dat$y)
  importance <- kogumo_importance_classifier(fit, dat$X, dat$y,
                                             n_repeats = 2)
  expect_gt(max(importance$log_loss_increase), 0)
  pdp <- kogumo_pdp_classifier(fit, dat$X, 1, grid_size = 5)
  expect_identical(sort(unique(pdp$class)), 1:3)
})

test_that("finetune and diet classifier tiny torch paths", {
  skip_if_not_installed("torch")
  skip_if_no_torch_backend()
  dat <- .cls_make(n = 240, k = 3, seed = 3, d = 4)
  model <- kogumo_classifier_model("atto")
  out <- kogumo_finetune_classifier(
    model, dat$X, dat$y, epochs = 1, iters_per_epoch = 1,
    context_size = 96, query_size = 32, lr = 1e-4)
  expect_length(out$history$val_log_loss, 2)
  expect_identical(out$history$best_val_log_loss,
                   min(out$history$val_log_loss))

  set.seed(0)
  tables <- lapply(1:6, function(t) {
    yy <- sample.int(3, 160, replace = TRUE)
    XX <- dat$centers[yy, ] + matrix(rnorm(160 * 4), 160, 4) +
      t * 0.05
    frame <- as.data.frame(XX)
    names(frame) <- letters[1:4]
    frame$target <- yy
    frame
  })
  diet_model <- kogumo_classifier_model("atto")
  diet <- kogumo_diet_classifier(
    diet_model, tables, steps = 2, eval_every = 1,
    context_size = 96, query_size = 32, lr = 1e-4)
  expect_identical(diet$history$best_val_log_loss,
                   min(diet$history$val_log_loss))
  expect_identical(diet$history$config$n_validation_tables, 1L)
})
