# The torch R package can be installed without its libtorch backend
# (R-universe and other check environments do exactly that), in
# which case instantiating a model errors with "Lantern is not
# loaded" instead of skipping. Tests that build torch modules must
# skip on the backend, not just the package.
skip_if_no_torch_backend <- function() {
  testthat::skip_if_not_installed("torch")
  testthat::skip_if_not(
    torch::torch_is_installed(),
    "torch backend (libtorch) not installed")
}
