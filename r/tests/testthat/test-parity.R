test_that("backbone matches Python fixture for every tier", {
  skip_if_not_installed("torch")
  skip_if_no_torch_backend()
  skip_if_not_installed("safetensors")
  weights_dir <- Sys.getenv("KOGUMO_WEIGHTS_DIR")
  skip_if(weights_dir == "", "KOGUMO_WEIGHTS_DIR not set")
  td <- system.file("testdata", package = "kogumo")
  skip_if(td == "", "testdata not installed")
  x <- as.matrix(read.csv(file.path(td, "fixture_x.csv"),
                          header = FALSE))
  y <- scan(file.path(td, "fixture_y.csv"), sep = ",", quiet = TRUE)
  tiers <- Filter(
    function(tier) file.exists(file.path(
      weights_dir, paste0(tier, ".safetensors"))),
    kogumo_tiers())
  skip_if(length(tiers) == 0L, "no tier weights in KOGUMO_WEIGHTS_DIR")
  for (tier in tiers) {
    path <- file.path(weights_dir, paste0(tier, ".safetensors"))
    model <- kogumo_model(tier)
    state <- safetensors::safe_load_file(path, framework = "torch")
    kogumo:::.kogumo_load_state(model, state)
    torch::with_no_grad({
      out <- model(
        torch::torch_tensor(x, dtype = torch::torch_float())$unsqueeze(1L),
        torch::torch_tensor(y, dtype = torch::torch_float())$unsqueeze(1L)
      )
    })
    pred <- as.matrix(out[1L, , ]$cpu())
    ref <- as.matrix(read.csv(
      file.path(td, sprintf("fixture_pred_%s.csv", tier)),
      header = FALSE))
    expect_lt(max(abs(pred - ref)), 1e-4, label = tier)
  }
})
