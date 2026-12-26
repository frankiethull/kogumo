# SPDX-License-Identifier: Apache-2.0
# Gated residual boosting, native R. Measured behavior (Dec 2026):
# boosting a tiny TFM with itself works on iid tables (residual
# correlation +0.10 to +0.34) and fails on temporal regime data
# (correlation -0.34 measured). The OOF residual correlation is the
# gate: positive means boost, negative means refuse.

#' Residual boosting gate from out-of-fold predictions
#'
#' @param base_oof Base model out-of-fold predictions.
#' @param resid_oof Second-pass predictions of the base residuals,
#'   also out-of-fold. Never in-context residuals; those leak.
#' @param y Observed outcomes.
#' @param min_corr Minimum residual correlation required to boost.
#' @return List with `boost` (logical), `resid_corr`, and `reason`.
#' @export
kogumo_boost_gate <- function(base_oof, resid_oof, y, min_corr = 0) {
  stopifnot(length(base_oof) == length(y),
            length(resid_oof) == length(y))
  resid <- y - base_oof
  corr <- suppressWarnings(stats::cor(resid_oof, resid))
  if (!is.finite(corr)) {
    return(list(boost = FALSE, resid_corr = corr,
                reason = "residual correlation undefined"))
  }
  list(boost = corr > min_corr, resid_corr = corr,
       reason = if (corr > min_corr) {
         "residuals carry predictable structure"
       } else {
         "residuals anti-correlate or carry no structure; refusing"
       })
}

#' Choose boosting shrinkage on out-of-fold RMSE
#'
#' @inheritParams kogumo_boost_gate
#' @param grid Candidate shrinkage values.
#' @return List with best `lr`, `oof_rmse` at that shrinkage,
#'   `base_rmse`, and the full `scores` over the grid. If no shrinkage
#'   beats the base, `lr` is 0.
#' @export
kogumo_boost_shrinkage <- function(base_oof, resid_oof, y,
                                   grid = seq(0.05, 1, by = 0.05)) {
  rmse <- function(p) sqrt(mean((p - y)^2))
  base_rmse <- rmse(base_oof)
  scores <- vapply(grid, function(lr) rmse(base_oof + lr * resid_oof),
                   numeric(1))
  names(scores) <- grid
  best <- which.min(scores)
  if (scores[best] >= base_rmse) {
    return(list(lr = 0, oof_rmse = base_rmse, base_rmse = base_rmse,
                scores = scores))
  }
  list(lr = grid[best], oof_rmse = scores[best],
       base_rmse = base_rmse, scores = scores)
}
