# Fine-tuning, freeze modes, LoRA, distillation, and weight saving.
# Uses the same weights skip pattern as test-use.R: local checkpoints
# via KOGUMO_WEIGHTS_DIR, no absolute paths.

finetune_weights_path <- function(tier = "zepto") {
  skip_if_not_installed("torch")
  skip_if_no_torch_backend()
  skip_if_not_installed("safetensors")
  weights_dir <- Sys.getenv("KOGUMO_WEIGHTS_DIR")
  skip_if(weights_dir == "", "KOGUMO_WEIGHTS_DIR not set")
  path <- file.path(weights_dir, paste0(tier, ".safetensors"))
  skip_if_not(file.exists(path))
  path
}

finetune_data <- function(n = 300L, seed = 1L) {
  set.seed(seed)
  x <- matrix(rnorm(n * 4L), n, 4L)
  colnames(x) <- paste0("x", 1:4)
  y <- sin(x[, 1L]) + x[, 2L] - 0.5 * x[, 3L]^2 + rnorm(n, sd = 0.2)
  list(x = x, y = y)
}

finetune_snapshot <- function(object) {
  lapply(object$model$named_parameters(),
         function(p) p$detach()$clone()$cpu())
}

finetune_changed <- function(before, after) {
  stopifnot(identical(names(before), names(after)))
  diffs <- vapply(names(before), function(name) {
    as.numeric((before[[name]] - after[[name]])$abs()$max()$cpu())
  }, numeric(1L))
  names(diffs)[diffs > 1e-8]
}

head_pattern <-
  "^icl_block\\.(head\\.[0-9]+\\.(weight|bias)|norm\\.weight|y_lin\\.weight)$"

test_that("kogumo_finetune trains from stored context and records history", {
  path <- finetune_weights_path()
  dat <- finetune_data()
  frame <- data.frame(dat$x, y = dat$y)
  fit <- kogumo_use(y ~ ., data = frame, tier = "zepto",
                    num_estimators = 1L, weights_path = path,
                    seed = 42L)
  tuned <- kogumo_finetune(fit, epochs = 2L, iters_per_epoch = 2L,
                           lr = 1e-4, train_size = 100L,
                           val_estimators = 1L, seed = 7L)
  expect_s3_class(tuned, "kogumo_fit")
  history <- tuned$finetune_history
  # Initial validation RMSE plus one per epoch.
  expect_length(history$val_rmse, 3L)
  expect_true(all(is.finite(history$val_rmse)))
  expect_equal(history$best_val_rmse, min(history$val_rmse))
  expect_equal(history$config$freeze, "none")
  expect_equal(history$config$n, 300L)
  expect_equal(history$config$n_train + history$config$n_val, 300L)
  expect_equal(nrow(tuned$x_context), 300L)
  pred <- predict(tuned, new_data = frame[1:12, ])
  expect_length(pred, 12L)
  expect_true(all(is.finite(pred)))
  quantiles <- predict(tuned, new_data = frame[1:12, ],
                       type = "quantile")
  expect_true(all(is.finite(quantiles)))
})

test_that("freeze = head changes only head, norm, and y_lin; weights roundtrip", {
  path <- finetune_weights_path()
  dat <- finetune_data()
  fit <- kogumo_use(dat$x, dat$y, tier = "zepto",
                    num_estimators = 1L, weights_path = path,
                    seed = 42L)
  before <- finetune_snapshot(fit)
  # Enough steps at this lr for validation RMSE to beat the initial
  # weights, so best-val restore keeps the trained head.
  tuned <- kogumo_finetune(fit, dat$x, dat$y, epochs = 2L,
                           iters_per_epoch = 5L, lr = 1e-3,
                           val_estimators = 1L,
                           freeze = "head", seed = 7L)
  after <- finetune_snapshot(tuned)
  expect_identical(names(after), names(before))
  changed <- finetune_changed(before, after)
  expect_true(length(changed) > 0L)
  expect_true(all(grepl(head_pattern, changed)))

  saved <- tempfile(fileext = ".safetensors")
  on.exit(unlink(saved), add = TRUE)
  expect_identical(kogumo_save_weights(tuned, saved), saved)
  expect_true(file.exists(saved))
  # Same data, same seed: the recipe refit in kogumo_finetune matches
  # the recipe fit in kogumo_use, so predictions are identical.
  reloaded <- kogumo_use(dat$x, dat$y, tier = "zepto",
                         num_estimators = 1L, weights_path = saved,
                         seed = 7L)
  expect_equal(predict(reloaded, new_data = dat$x[1:12, ],
                       type = "quantile"),
               predict(tuned, new_data = dat$x[1:12, ],
                       type = "quantile"),
               tolerance = 1e-6)
})

test_that("freeze = lora merges deltas into a plain state dict", {
  path <- finetune_weights_path()
  dat <- finetune_data()
  fit <- kogumo_use(dat$x, dat$y, tier = "zepto",
                    num_estimators = 1L, weights_path = path,
                    seed = 42L)
  before <- finetune_snapshot(fit)
  tuned <- kogumo_finetune(fit, epochs = 2L, iters_per_epoch = 5L,
                           lr = 1e-3, val_estimators = 1L,
                           freeze = "lora",
                           lora_rank = 4L, lora_alpha = 8, seed = 7L)
  after <- finetune_snapshot(tuned)
  expect_identical(names(after), names(before))
  expect_false(any(grepl("lora_|\\.base\\.", names(after))))
  changed <- finetune_changed(before, after)
  mlp_pattern <- "^icl_block\\.layers\\.[0-9]+\\.mlp\\.(1|3)\\.weight$"
  expect_true(any(grepl(mlp_pattern, changed)))
  expect_true(all(grepl(mlp_pattern, changed) |
                    grepl(head_pattern, changed)))
  pred <- predict(tuned, new_data = dat$x[1:12, ])
  expect_true(all(is.finite(pred)))
})

test_that("teacher distillation with unlabeled rows runs and freezes teacher", {
  path <- finetune_weights_path()
  dat <- finetune_data()
  student <- kogumo_use(dat$x, dat$y, tier = "zepto",
                        num_estimators = 1L, weights_path = path,
                        seed = 42L)
  teacher <- kogumo_use(dat$x, dat$y, tier = "zepto",
                        num_estimators = 1L, weights_path = path,
                        seed = 43L)
  set.seed(2L)
  x_unlabeled <- matrix(rnorm(80L * 4L), 80L, 4L)
  colnames(x_unlabeled) <- colnames(dat$x)

  expect_error(
    kogumo_finetune(student, x_unlabeled = x_unlabeled),
    "requires a distillation teacher")

  teacher_before <- finetune_snapshot(teacher)
  tuned <- kogumo_finetune(student, epochs = 1L, iters_per_epoch = 2L,
                           lr = 1e-4, train_size = 100L,
                           val_estimators = 1L, teacher = teacher,
                           distill_alpha = 1,
                           x_unlabeled = x_unlabeled,
                           unlabeled_iters_per_epoch = 1L, seed = 7L)
  expect_length(tuned$finetune_history$val_rmse, 2L)
  expect_equal(tuned$finetune_history$config$teacher_tier, "zepto")
  expect_equal(tuned$finetune_history$config$n_unlabeled, 80L)
  expect_identical(finetune_changed(teacher_before,
                                    finetune_snapshot(teacher)),
                   character(0L))
  pred <- predict(tuned, new_data = dat$x[1:12, ])
  expect_true(all(is.finite(pred)))
})
