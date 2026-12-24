test_that("CQR achieves nominal coverage on synthetic quantiles", {
  set.seed(1)
  n_cal <- 2000; n_test <- 2000
  mk <- function(n) {
    y <- rnorm(n)
    # deliberately narrow intervals: raw coverage about 50%
    q <- matrix(0, n, 99)
    q[, 10] <- -0.3 + rnorm(n, sd = 0.1)
    q[, 90] <- 0.3 + rnorm(n, sd = 0.1)
    list(q = q, y = y)
  }
  cal <- mk(n_cal); tst <- mk(n_test)
  fit <- kogumo_conformal_cqr(cal$q, cal$y, tst$q, alpha = 0.2)
  cov <- mean(tst$y >= fit$lower & tst$y <= fit$upper)
  expect_gt(cov, 0.76)
  expect_lt(cov, 0.84)
  expect_gt(fit$correction, 0)
  expect_lt(fit$raw_cal_coverage, 0.7)
})

test_that("Mondrian fixes group-wise undercoverage", {
  set.seed(2)
  n <- 4000
  group <- rep(1:2, each = n / 2)
  spread <- ifelse(group == 1, 0.2, 2.0)
  y <- rnorm(n, sd = spread)
  q <- matrix(0, n, 99)
  q[, 10] <- -0.5; q[, 90] <- 0.5  # same narrow band for both groups
  cal <- seq_len(n / 2); tst <- (n / 2 + 1):n
  # interleave so both groups appear in cal and test
  cal <- seq(1, n, by = 2); tst <- seq(2, n, by = 2)
  fit <- kogumo_conformal_mondrian(
    q[cal, ], y[cal], q[tst, ], group[cal], group[tst],
    alpha = 0.2, n_groups = 2)
  cov_by_group <- tapply(seq_along(tst), group[tst], function(i) {
    mean(y[tst][i] >= fit$lower[i] & y[tst][i] <= fit$upper[i])
  })
  expect_true(all(cov_by_group > 0.72))
  expect_true(all(cov_by_group < 0.88))
})
