test_that("gate accepts predictable residuals, refuses anti-correlated", {
  set.seed(5)
  y <- rnorm(500)
  base <- y * 0.5
  resid <- y - base
  good <- kogumo_boost_gate(base, resid + rnorm(500, sd = 0.1), y)
  expect_true(good$boost)
  expect_gt(good$resid_corr, 0.5)
  bad <- kogumo_boost_gate(base, -resid + rnorm(500, sd = 0.1), y)
  expect_false(bad$boost)
  expect_lt(bad$resid_corr, 0)
})

test_that("shrinkage selection improves OOF or returns zero", {
  set.seed(6)
  y <- rnorm(500)
  base <- y * 0.5
  resid_pred <- (y - base) + rnorm(500, sd = 0.2)
  fit <- kogumo_boost_shrinkage(base, resid_pred, y)
  expect_gt(fit$lr, 0)
  expect_lt(fit$oof_rmse, fit$base_rmse)
  noise <- kogumo_boost_shrinkage(y, rnorm(500), y)
  expect_equal(noise$lr, 0)
})
