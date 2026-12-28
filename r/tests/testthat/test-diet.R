# Stage-3 diet training. Same weights skip pattern as test-finetune.R.

diet_weights_path <- function(tier = "zepto") {
  skip_if_not_installed("torch")
  skip_if_no_torch_backend()
  skip_if_not_installed("safetensors")
  weights_dir <- Sys.getenv("KOGUMO_WEIGHTS_DIR")
  skip_if(weights_dir == "", "KOGUMO_WEIGHTS_DIR not set")
  path <- file.path(weights_dir, paste0(tier, ".safetensors"))
  skip_if_not(file.exists(path))
  path
}

diet_family <- function(n_tables = 8L, n_rows = 240L, seed = 0L) {
  set.seed(seed)
  lapply(seq_len(n_tables), function(t) {
    level <- rnorm(1L, sd = 2)
    x1 <- rnorm(n_rows)
    x2 <- rnorm(n_rows)
    data.frame(
      x1 = x1, x2 = x2, spec = as.numeric(t),
      target = level + 0.3 * t + 2 * x1 - x2 + rnorm(n_rows, sd = 0.3)
    )
  })
}

test_that("kogumo_diet defaults match the documented recipe", {
  # Mirrored in Python DIET_DEFAULTS; change both together.
  defaults <- formals(kogumo_diet)
  expect_equal(defaults$lr, 1e-4)
  expect_equal(defaults$steps, 450)
  expect_equal(defaults$context_size, 1024)
  expect_equal(defaults$query_size, 256)
  expect_equal(defaults$donor_frac, 0.5)
  expect_equal(defaults$val_table_frac, 0.2)
  expect_equal(defaults$eval_every, 50)
  expect_equal(defaults$seed, 0)
  expect_equal(defaults$n_seeds, 1)
  expect_equal(defaults$temporal, FALSE)
  expect_equal(defaults$weight_decay, 0)
  # Single-table finetune default raised from 1e-6, pinball selection.
  finetune_defaults <- formals(kogumo_finetune)
  expect_equal(finetune_defaults$lr, 1e-5)
  expect_equal(eval(finetune_defaults$val_metric)[1L], "pinball")
})

test_that("mixed context makes static specs vary", {
  skip_if_not_installed("torch")
  normalized <- kogumo:::.kogumo_diet_normalize_tables(diet_family(),
                                                      "target")
  set.seed(0L)
  episode <- kogumo:::.kogumo_diet_episode(
    normalized$tables, normalized$tables[[1L]], 128L, 32L, 0.5, FALSE)
  expect_equal(nrow(episode$x_context), 128L)
  expect_gt(length(unique(episode$x_context[, "spec"])), 1L)
  expect_equal(length(unique(episode$x_query[, "spec"])), 1L)
})

test_that("kogumo_diet trains, selects on held tables, saves weights", {
  path <- diet_weights_path()
  tables <- diet_family()
  fit <- kogumo_use(tables[[1L]][, c("x1", "x2", "spec")],
                    tables[[1L]]$target, tier = "zepto",
                    num_estimators = 1L, weights_path = path, seed = 42L)
  tuned <- kogumo_diet(fit, tables, static_cols = "spec", steps = 6L,
                       eval_every = 3L, context_size = 128L,
                       query_size = 32L, lr = 1e-4, seed = 0L)
  expect_s3_class(tuned, "kogumo_fit")
  history <- tuned$diet_history
  expect_equal(history$val_steps, c(0L, 3L, 6L))
  expect_true(all(is.finite(history$val_pinball)))
  expect_equal(history$best_val_pinball, min(history$val_pinball))
  expect_lte(history$best_val_pinball, history$initial_val_pinball)
  expect_equal(history$config$n_train_tables +
                 history$config$n_validation_tables, 8L)
  pred <- predict(tuned, new_data = tables[[1L]][1:5, c("x1", "x2", "spec")])
  expect_length(pred, 5L)
  expect_true(all(is.finite(pred)))
  saved <- tempfile(fileext = ".safetensors")
  on.exit(unlink(saved), add = TRUE)
  expect_identical(kogumo_save_weights(tuned, saved), saved)
  expect_true(file.exists(saved))
})

test_that("kogumo_diet soup and temporal episodes run", {
  path <- diet_weights_path()
  tables <- diet_family(n_tables = 6L, n_rows = 300L)
  fit <- kogumo_use(tables[[1L]][, c("x1", "x2", "spec")],
                    tables[[1L]]$target, tier = "zepto",
                    num_estimators = 1L, weights_path = path, seed = 42L)
  tuned <- kogumo_diet(fit, tables, steps = 4L, eval_every = 2L,
                       context_size = 96L, query_size = 24L,
                       n_seeds = 2L, temporal = TRUE, seed = 1L)
  expect_length(tuned$diet_history$seed_histories, 2L)
  expect_true(is.finite(tuned$diet_history$soup_val_pinball))
})

test_that("kogumo_diet validation errors are informative", {
  skip_if_not_installed("torch")
  tables <- diet_family()
  fit <- structure(list(model = list()), class = "kogumo_fit")
  expect_error(
    kogumo_diet(fit, tables, static_cols = "spec", donor_frac = 0,
                steps = 1L),
    "donor_frac")
  bad <- diet_family(n_tables = 3L)
  names(bad[[2L]])[1L] <- "other"
  expect_error(kogumo_diet(fit, bad, steps = 1L), "schema")
  expect_error(kogumo_diet(fit, diet_family(n_tables = 2L), steps = 1L),
               ">= 3 tables")
})
