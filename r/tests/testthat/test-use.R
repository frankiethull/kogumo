test_that("kogumo_use is an exact alias of kogumo_fit", {
  skip_if_not_installed("torch")
  skip_if_no_torch_backend()
  skip_if_not_installed("safetensors")
  weights_dir <- Sys.getenv("KOGUMO_WEIGHTS_DIR")
  skip_if(weights_dir == "", "KOGUMO_WEIGHTS_DIR not set")
  path <- file.path(weights_dir, "zepto.safetensors")
  skip_if_not(file.exists(path))

  set.seed(1)
  train <- data.frame(x1 = rnorm(64), x2 = rnorm(64))
  train$y <- train$x1 - 2 * train$x2 + rnorm(64, sd = 0.1)
  test <- data.frame(x1 = rnorm(8), x2 = rnorm(8))

  used <- kogumo_use(y ~ ., data = train, tier = "zepto",
                     num_estimators = 2L, weights_path = path,
                     seed = 42L)
  fitted <- kogumo_fit(y ~ ., data = train, tier = "zepto",
                       num_estimators = 2L, weights_path = path,
                       seed = 42L)
  expect_s3_class(used, "kogumo_fit")
  expect_equal(predict(used, new_data = test, type = "quantile"),
               predict(fitted, new_data = test, type = "quantile"),
               tolerance = 1e-6)
  expect_equal(predict(used, new_data = test, type = "median"),
               predict(fitted, new_data = test, type = "median"),
               tolerance = 1e-6)

  x_train <- as.matrix(train[, c("x1", "x2")])
  x_test <- as.matrix(test)
  used_matrix <- kogumo_use(x_train, train$y, tier = "zepto",
                            num_estimators = 2L, weights_path = path,
                            seed = 42L)
  fitted_matrix <- kogumo_fit(x_train, train$y, tier = "zepto",
                              num_estimators = 2L, weights_path = path,
                              seed = 42L)
  expect_s3_class(used_matrix, "kogumo_fit")
  expect_equal(predict(used_matrix, new_data = x_test,
                       type = "quantile"),
               predict(fitted_matrix, new_data = x_test,
                       type = "quantile"),
               tolerance = 1e-6)
})
