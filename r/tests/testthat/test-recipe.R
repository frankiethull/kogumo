test_that("standardize uses population variance and constant scale 1", {
  x <- matrix(c(1, 2, 3, 4, 5, 5, 5, 5), ncol = 2)
  fit <- kogumo:::.standardize_fit(x, eps = 0)
  expect_equal(fit$mean, c(2.5, 5))
  expect_equal(fit$scale, c(sqrt(1.25), 1))
})

test_that("rank gaussian maps median near zero and preserves NA", {
  x <- matrix(c(1:101, NA), ncol = 1)
  knots <- kogumo:::.rank_gaussian_fit(x[1:101, , drop = FALSE])
  out <- kogumo:::.rank_gaussian_apply(x, knots)
  expect_lt(abs(out[51]), 0.05)
  expect_true(is.na(out[102]))
  expect_true(all(diff(out[1:101]) >= 0))
})

test_that("combine estimators sorts, inverts, trims", {
  recipe <- list(
    target_mean = 10, target_scale = 2,
    estimators = lapply(1:5, function(i) list(target_sign = 1))
  )
  preds <- lapply(1:5, function(i) {
    matrix(rep(i, 99), nrow = 1)
  })
  out <- kogumo:::.kogumo_combine_estimators(recipe, preds)
  # Sorted values 1..5, trim 1 each tail, mean 3, inverse 3*2+10.
  expect_equal(as.numeric(out[1, 1]), 16)
})

test_that("combine estimators restores order after target sign flip", {
  pred <- matrix(seq_len(99), nrow = 1)
  flipped <- list(
    target_mean = 10, target_scale = 2,
    estimators = list(list(target_sign = -1))
  )
  out <- kogumo:::.kogumo_combine_estimators(flipped, list(pred))
  # Inverse transform is 10 - 2 * q, then re-sorted ascending.
  expect_true(all(diff(out[1, ]) >= 0))
  expect_equal(as.numeric(out[1, c(1, 50, 99)]), c(-188, -90, 8))

  mixed <- list(
    target_mean = 10, target_scale = 2,
    estimators = list(list(target_sign = -1), list(target_sign = 1))
  )
  out <- kogumo:::.kogumo_combine_estimators(mixed, list(pred, pred))
  # Per-column mean of the re-sorted flipped and unflipped inverses.
  expect_true(all(diff(out[1, ]) >= 0))
  expect_equal(as.numeric(out[1, c(1, 50, 99)]), c(-88, 10, 108))
})

test_that("recipe transform bounds columns at 100", {
  set.seed(1)
  x <- matrix(rnorm(200 * 120), 200, 120)
  y <- rnorm(200)
  recipe <- kogumo:::.kogumo_recipe_fit(x, y, 4L)
  out <- kogumo:::.kogumo_recipe_transform(recipe, x, 1L)
  expect_equal(ncol(out), 100L)
  expect_true(all(is.finite(out)))
})
