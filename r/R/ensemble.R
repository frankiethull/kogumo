# SPDX-License-Identifier: Apache-2.0
# Caruana greedy ensemble selection with replacement, native R.
# Candidates are typically tier x context-length combinations.
# Split honesty warning: selection is only as honest as the folds that
# produced the OOF matrix. Stratified folds for iid tables, blocked
# folds for temporal data. Stratified folds leak regime neighbors on
# time series and selection will chase the leak.

#' Caruana greedy ensemble selection on out-of-fold predictions
#'
#' @param oof Numeric matrix, rows are observations, columns are
#'   candidate models, entries are out-of-fold predictions.
#' @param y Observed outcomes, length `nrow(oof)`.
#' @param max_picks Maximum greedy picks, with replacement.
#' @param tol Stop when OOF RMSE improvement falls below this.
#' @return List with `weights` (named, sums to 1), `counts` per
#'   candidate, `picks` in order, `oof_rmse` of the ensemble, and
#'   `single_rmse` per candidate.
#' @export
kogumo_caruana <- function(oof, y, max_picks = 30L, tol = 1e-4) {
  stopifnot(is.matrix(oof), length(y) == nrow(oof), ncol(oof) >= 1L)
  cand <- colnames(oof)
  if (is.null(cand)) cand <- paste0("cand_", seq_len(ncol(oof)))
  rmse <- function(p) sqrt(mean((p - y)^2))
  single_rmse <- apply(oof, 2, rmse); names(single_rmse) <- cand
  counts <- integer(ncol(oof)); names(counts) <- cand
  picks <- character(0)
  current <- numeric(nrow(oof)); current_rmse <- Inf
  for (step in seq_len(max_picks)) {
    scores <- vapply(seq_len(ncol(oof)), function(i) {
      rmse((current * (step - 1) + oof[, i]) / step)
    }, numeric(1))
    best <- which.min(scores)
    if (step > 1L && scores[best] >= current_rmse - tol) break
    counts[best] <- counts[best] + 1L
    picks <- c(picks, cand[best])
    current <- (current * (step - 1) + oof[, best]) / step
    current_rmse <- scores[best]
  }
  list(weights = counts / sum(counts), counts = counts, picks = picks,
       oof_rmse = current_rmse, single_rmse = single_rmse)
}
