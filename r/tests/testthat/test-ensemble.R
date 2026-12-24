test_that("Caruana picks the good candidate and weights sum to 1", {
  set.seed(3)
  y <- rnorm(500)
  oof <- cbind(good = y + rnorm(500, sd = 0.1),
               bad = rnorm(500),
               mediocre = y + rnorm(500, sd = 0.5))
  fit <- kogumo_caruana(oof, y)
  expect_equal(sum(fit$weights), 1)
  expect_gt(fit$weights[["good"]], 0.5)
  expect_lt(fit$oof_rmse, fit$single_rmse[["mediocre"]])
  expect_equal(fit$picks[1], "good")
})

test_that("Caruana ensemble beats best single when errors decorrelate", {
  set.seed(4)
  y <- rnorm(1000)
  oof <- cbind(a = y + rnorm(1000, sd = 0.4),
               b = y + rnorm(1000, sd = 0.4))
  fit <- kogumo_caruana(oof, y)
  expect_lt(fit$oof_rmse, min(fit$single_rmse))
})
